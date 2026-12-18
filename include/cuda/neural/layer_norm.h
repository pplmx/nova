#pragma once

#include <cuda_runtime.h>

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/neural/optimizers/optimizers.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace cuda::neural {

    struct LayerNormResult {
        float* output;
        float* mean;
        float* variance;
        float* d_output;
        float* d_mean;
        float* d_variance;
        int size;

        LayerNormResult()
            : output(nullptr),
              mean(nullptr),
              variance(nullptr),
              d_output(nullptr),
              d_mean(nullptr),
              d_variance(nullptr),
              size(0) {}
        explicit LayerNormResult(int size);
        ~LayerNormResult();

        /// Exclusive ownership: six buffers released by the destructor via clear().
        /// Copy is deleted; moves transfer ownership and leave the source empty.
        LayerNormResult(const LayerNormResult&) = delete;
        LayerNormResult& operator=(const LayerNormResult&) = delete;
        LayerNormResult(LayerNormResult&& other) noexcept;
        LayerNormResult& operator=(LayerNormResult&& other) noexcept;

        void upload();
        void download();
        void clear();
    };

    struct LayerNormParams {
        int normalized_shape;
        float eps = 1e-5f;
        bool elementwise_affine = true;
    };

    /**
     * @brief Layer normalisation over the last normalized_shape elements of each row
     *
     * @param input             device pointer, batch_size * normalized_shape elements
     * @param gamma             optional device pointer, normalized_shape elements. May be null;
     *                          affine is skipped unless both gamma and beta are non-null.
     * @param beta              optional device pointer, normalized_shape elements; see gamma
     * @param output            device pointer, batch_size * normalized_shape elements
     * @param mean              REQUIRED device pointer, batch_size elements; null faults
     * @param variance          REQUIRED device pointer, batch_size elements; null faults
     * @param batch_size        number of rows
     * @param normalized_shape  elements per row
     * @param eps               variance floor
     * @param stream            CUDA stream
     */
    void layer_norm(const float* input,
                    const float* gamma,
                    const float* beta,
                    float* output,
                    float* mean,
                    float* variance,
                    int batch_size,
                    int normalized_shape,
                    float eps = 1e-5f,
                    cudaStream_t stream = nullptr);

    void layer_norm_inference(
        const float* input, const float* gamma, const float* beta, float* output, int batch_size, int normalized_shape, float eps = 1e-5f, cudaStream_t stream = nullptr);

    /**
     * @brief LayerNorm backward: analytic dL/dx, dL/dgamma, dL/dbeta
     *
     * Forward is y = gamma * xhat + beta, xhat = (x - mean) / sqrt(var + eps).
     * Each row normalizes independently over the replicated hidden dim, so this is
     * collective-free on the TP stack.
     */
    void layer_norm_backward(const float* input,
                             const float* gamma,
                             const float* grad_output,
                             float* grad_input,
                             float* grad_gamma,
                             float* grad_beta,
                             int batch_size,
                             int normalized_shape,
                             float eps = 1e-5f,
                             cudaStream_t stream = nullptr);

    /**
     * @class LayerNorm
     * @brief Trainable, replicated LayerNorm on the parallel stack
     *
     * Owns device gamma/beta and provides device forward/backward.
     * Inputs/outputs are replicated [m x hidden] on every rank, so normalization
     * needs no AllReduce. The caller owns one AdamW per gamma/beta tensor.
     */
    class LayerNorm {
    public:
        /**
         * @brief Construct a trainable, replicated LayerNorm
         * @param hidden Normalized (hidden) dimension; must be > 0
         * @param eps Stability epsilon added under the variance
         * @throws std::invalid_argument on non-positive hidden
         */
        explicit LayerNorm(int hidden, float eps = 1e-5f);

        // Non-copyable/non-movable (owns device gamma/beta + scratch buffers).
        LayerNorm(const LayerNorm&) = delete;
        LayerNorm& operator=(const LayerNorm&) = delete;
        LayerNorm(LayerNorm&&) = delete;
        LayerNorm& operator=(LayerNorm&&) = delete;

        ~LayerNorm();

        /**
         * @brief Upload the full affine weight vectors (replicated on every rank)
         * @param gamma [hidden] scale
         * @param beta [hidden] shift
         */
        void set_weight(const float* gamma, const float* beta);

        /**
         * @brief Forward: y = gamma * (x - mean)/sqrt(var + eps) + beta per row
         * @param input Device input [m x hidden] (replicated)
         * @param output Device output [m x hidden] (replicated)
         * @param batch Rows
         * @param stream CUDA stream
         */
        void forward(const float* input, float* output, int batch, cudaStream_t stream = nullptr);

        /**
         * @brief Backward: analytic dL/dx + per-hidden dgamma/dbeta
         * @param input Forward input [m x hidden] (replicated)
         * @param grad_output Upstream gradient [m x hidden] (replicated)
         * @param grad_input dL/dx [m x hidden] (replicated)
         * @param grad_gamma dL/dgamma [hidden] (sum over rows)
         * @param grad_beta dL/dbeta [hidden] (sum over rows)
         * @param batch Rows
         * @param stream CUDA stream
         */
        void backward(const float* input, const float* grad_output, float* grad_input, float* grad_gamma, float* grad_beta, int batch, cudaStream_t stream = nullptr);

        /**
         * @brief Copy this LayerNorm's gamma/beta to host memory
         */
        void copy_weights(float* gamma, float* beta) const;

        /**
         * @brief Apply one AdamW step to the private gamma/beta
         *
         * gamma/beta and their grads are full replicated [hidden] vectors, so each
         * rank runs the identical update with no AllReduce.
         *
         * @param opt_gamma AdamW for gamma
         * @param opt_beta AdamW for beta
         * @param grad_gamma Full dL/dgamma [hidden]
         * @param grad_beta Full dL/dbeta [hidden]
         * @param step_no Optimizer step counter
         * @param stream CUDA stream
         */
        void step(optimizers::AdamWOptimizer& opt_gamma,
                  optimizers::AdamWOptimizer& opt_beta,
                  const float* grad_gamma,
                  const float* grad_beta,
                  int step_no,
                  cudaStream_t stream = nullptr);

        /**
         * @brief Normalized (hidden) dimension
         */
        [[nodiscard]] int hidden() const;

        /**
         * @brief Stability epsilon
         */
        [[nodiscard]] float eps() const;

    private:
        void ensure_stats(int batch);

        int hidden_ = 0;
        float eps_ = 1e-5f;
        std::unique_ptr<cuda::memory::Buffer<float>> d_gamma_;
        std::unique_ptr<cuda::memory::Buffer<float>> d_beta_;
        // Backward per-row stats scratch: [mean, inv, sum_dxhat, sum_dxhat*xhat]
        // per row (4 * batch floats), sized on demand.
        std::unique_ptr<cuda::memory::Buffer<float>> d_stats_;
        int stats_batch_ = 0;
    };

    namespace detail {
        // Trainable LayerNorm kernels: same semantics as LayerNorm::forward/backward.
        // x/y/dy/dx are [m x h] device buffers, gamma/beta/dgamma/dbeta are [h], h > 0.
        void layer_norm_forward_trainable(const float* x, const float* gamma, const float* beta, float* y, int m, int h, float eps, cudaStream_t stream = nullptr);

        void layer_norm_backward_trainable(
            const float* x, const float* gamma, const float* dy, float* dx, float* dgamma, float* dbeta, int m, int h, float eps, cudaStream_t stream = nullptr);
    }  // namespace detail

}  // namespace cuda::neural
