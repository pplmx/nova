#include "cuda/neural/fusion/kernel_fusion.h"

#include "cuda/device/error.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace cuda::neural::fusion {

    namespace {

        /// Element count shared by the three fused_matmul_bias* entry points, checked for overflow.
        ///
        /// Each of them computed `int n = batch_size * num_features` and sized its grid from it,
        /// and each validated only that both dimensions were positive. The product was not bounded,
        /// so it wrapped. What that does to the launch depends on where the wrapped value lands:
        ///
        ///     batch 50000 x features 50000 = 2.5e9  -> n = -1794967296, grid negative
        ///     batch 65536 x features 65536 = 4.29e9 -> n = 0, grid 0
        ///     batch 100000 x features 50000 = 5e9   -> n = 705032704, grid 2754034
        ///
        /// The first two are rejected by the driver as "invalid configuration argument", naming
        /// neither argument. The third is the dangerous one: the wrapped value is still positive,
        /// so the launch SUCCEEDS and writes 705032704 of the 5e9 elements, leaving the rest of the
        /// caller's output untouched with no error anywhere. Every kernel here bounds itself with
        /// the same wrapped `n`, so the threads that do run agree they are in range.
        ///
        /// cross_entropy_logits_backward (loss/loss_functions.cu) and FusedLayerNormSoftmax::forward
        /// just below both carry this guard already; these three were the ones left out.
        inline int checked_element_count(const char* entry_point, int batch_size, int num_features) {
            const auto total = static_cast<long long>(batch_size) * static_cast<long long>(num_features);
            if (total > static_cast<long long>(::std::numeric_limits<int>::max())) {
                throw ::std::invalid_argument(::std::string(entry_point) + ": batch_size * num_features = " + ::std::to_string(total)
                                              + " does not fit the int element count the launch and the kernel use");
            }
            return static_cast<int>(total);
        }

        template <typename T>
        __global__ void matmul_bias_kernel(const T* matmul_out, const T* bias, T* output, int batch_size, int num_features) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int n = batch_size * num_features;
            if (idx >= n) {
                return;
            }

            output[idx] = matmul_out[idx] + bias[idx % num_features];
        }

        template <typename T>
        __global__ void matmul_bias_relu_kernel(const T* matmul_out, const T* bias, T* output, int batch_size, int num_features) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int n = batch_size * num_features;
            if (idx >= n) {
                return;
            }

            T val = matmul_out[idx] + bias[idx % num_features];
            output[idx] = val > 0 ? val : 0;
        }

        template <typename T>
        __global__ void matmul_bias_sigmoid_kernel(const T* matmul_out, const T* bias, T* output, int batch_size, int num_features) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int n = batch_size * num_features;
            if (idx >= n) {
                return;
            }

            T val = matmul_out[idx] + bias[idx % num_features];
            output[idx] = 1.0f / (1.0f + expf(-val));
        }

        template <typename T>
        __global__ void compute_row_sum_kernel(const T* input, const T* gamma, const T* beta, T* sum, int batch_size, int seq_len, int hidden_size, T eps) {
            int b = blockIdx.x;
            int i = blockIdx.y;

            if (b >= batch_size || i >= seq_len) {
                return;
            }

            int idx = b * seq_len + i;
            int offset = idx * hidden_size;

            // The denominator has to be the sum of the SAME quantity the numerator uses:
            // exp(layernormed). The previous version summed exp(raw input), so the two
            // kernels divided by different quantities and the row did not sum to one —
            // measured at 0.588 for a row that must sum to 1.
            T mean = 0;
            for (int j = 0; j < hidden_size; ++j) {
                mean += input[offset + j];
            }
            mean /= hidden_size;

            T variance = 0;
            for (int j = 0; j < hidden_size; ++j) {
                const T diff = input[offset + j] - mean;
                variance += diff * diff;
            }
            variance /= hidden_size;
            const T std_dev = sqrtf(variance + eps);

            T local_sum = 0;
            for (int j = 0; j < hidden_size; ++j) {
                const T normalized = (input[offset + j] - mean) / std_dev;
                local_sum += expf(gamma[j] * normalized + beta[j]);
            }

            if (threadIdx.x == 0) {
                sum[idx] = local_sum;
            }
        }

        template <typename T>
        __global__ void fused_layernorm_softmax_kernel(
            const T* input, const T* gamma, const T* beta, T* output, const T* row_sum, int batch_size, int seq_len, int hidden_size, T eps) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int n = batch_size * seq_len * hidden_size;
            if (idx >= n) {
                return;
            }

            int b = idx / (seq_len * hidden_size);
            int i = (idx / hidden_size) % seq_len;
            int j = idx % hidden_size;

            T mean = 0;
            for (int k = 0; k < hidden_size; ++k) {
                mean += input[(b * seq_len + i) * hidden_size + k];
            }
            mean /= hidden_size;

            T variance = 0;
            for (int k = 0; k < hidden_size; ++k) {
                T diff = input[(b * seq_len + i) * hidden_size + k] - mean;
                variance += diff * diff;
            }
            variance /= hidden_size;

            T std = sqrtf(variance + eps);
            T normalized = (input[idx] - mean) / std;
            T layernormed = gamma[j] * normalized + beta[j];

            output[idx] = expf(layernormed) / row_sum[b * seq_len + i];
        }

    }  // anonymous namespace

    FusionKernelRegistry& FusionKernelRegistry::instance() {
        static FusionKernelRegistry registry;
        return registry;
    }

    void FusionKernelRegistry::register_fusion(const std::string& name, bool enabled) {
        // Keep config_ in step with the per-fusion flags: is_fusion_enabled reads the
        // flags while get_config returns config_, so updating only one of them made
        // the two views disagree.
        if (name == "matmul_bias") {
            matmul_bias_enabled_ = enabled;
            config_.fuse_matmul_bias = enabled;
        } else if (name == "matmul_bias_activation") {
            matmul_bias_activation_enabled_ = enabled;
            config_.fuse_matmul_bias_activation = enabled;
        } else if (name == "layernorm_softmax") {
            layernorm_softmax_enabled_ = enabled;
            config_.fuse_layernorm_softmax = enabled;
        }
    }

    void FusionKernelRegistry::enable_fusion(const std::string& name) {
        register_fusion(name, true);
    }

    void FusionKernelRegistry::disable_fusion(const std::string& name) {
        register_fusion(name, false);
    }

    bool FusionKernelRegistry::is_fusion_enabled(const std::string& name) const {
        if (name == "matmul_bias") {
            return matmul_bias_enabled_;
        } else if (name == "matmul_bias_activation") {
            return matmul_bias_activation_enabled_;
        } else if (name == "layernorm_softmax") {
            return layernorm_softmax_enabled_;
        }
        return false;
    }

    void FusionKernelRegistry::set_config(const FusionConfig& config) {
        // Storing config_ alone left the per-fusion flags untouched, so
        // set_config(FusionConfig{}) — the obvious way to restore defaults — then
        // is_fusion_enabled(...) reported the OLD values. Both views are updated.
        config_ = config;
        matmul_bias_enabled_ = config.fuse_matmul_bias;
        matmul_bias_activation_enabled_ = config.fuse_matmul_bias_activation;
        layernorm_softmax_enabled_ = config.fuse_layernorm_softmax;
    }

    FusionConfig FusionKernelRegistry::get_config() const {
        return config_;
    }

    void fused_matmul_bias(const float* matmul_out, const float* bias, float* output, int batch_size, int num_features, cudaStream_t stream) {
        // An empty batch has nothing to fuse. Without this the grid is zero-sized and the
        // launch fails with "invalid configuration argument"; the file's other kernels
        // already check their launch, these three did not.
        if (batch_size <= 0 || num_features <= 0) {
            return;
        }
        const int n = checked_element_count("fused_matmul_bias", batch_size, num_features);
        int block_size = 256;
        int grid_size = (n + block_size - 1) / block_size;

        matmul_bias_kernel<float><<<grid_size, block_size, 0, stream>>>(matmul_out, bias, output, batch_size, num_features);
        CUDA_CHECK(cudaGetLastError());
    }

    void fused_matmul_bias_relu(const float* matmul_out, const float* bias, float* output, int batch_size, int num_features, cudaStream_t stream) {
        // An empty batch has nothing to fuse. Without this the grid is zero-sized and the
        // launch fails with "invalid configuration argument"; the file's other kernels
        // already check their launch, these three did not.
        if (batch_size <= 0 || num_features <= 0) {
            return;
        }
        const int n = checked_element_count("fused_matmul_bias_relu", batch_size, num_features);
        int block_size = 256;
        int grid_size = (n + block_size - 1) / block_size;

        matmul_bias_relu_kernel<float><<<grid_size, block_size, 0, stream>>>(matmul_out, bias, output, batch_size, num_features);
        CUDA_CHECK(cudaGetLastError());
    }

    void fused_matmul_bias_sigmoid(const float* matmul_out, const float* bias, float* output, int batch_size, int num_features, cudaStream_t stream) {
        // An empty batch has nothing to fuse. Without this the grid is zero-sized and the
        // launch fails with "invalid configuration argument"; the file's other kernels
        // already check their launch, these three did not.
        if (batch_size <= 0 || num_features <= 0) {
            return;
        }
        const int n = checked_element_count("fused_matmul_bias_sigmoid", batch_size, num_features);
        int block_size = 256;
        int grid_size = (n + block_size - 1) / block_size;

        matmul_bias_sigmoid_kernel<float><<<grid_size, block_size, 0, stream>>>(matmul_out, bias, output, batch_size, num_features);
        CUDA_CHECK(cudaGetLastError());
    }

    FusedLayerNormSoftmax::FusedLayerNormSoftmax(int hidden_size, float eps)
        : hidden_size_(hidden_size),
          eps_(eps) {}

    FusedLayerNormSoftmax::~FusedLayerNormSoftmax() {}

    void FusedLayerNormSoftmax::forward(const float* input, float* output, const float* gamma, const float* beta, int batch_size, int seq_len, cudaStream_t stream) {
        // The scratch buffer is taken before anything is validated and freed only at the end, so a
        // zero extent -- which gives a zero-sized grid, a rejected launch, and a thrown CUDA_CHECK
        // before the free -- used to leak it outright. The fused_matmul_bias entry points in this
        // file return early for a non-positive extent; this method now rejects it the same way, and
        // the buffer is held by an owner so the release does not depend on reaching the last line.
        if (batch_size <= 0 || seq_len <= 0) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax::forward: batch_size and seq_len must be positive, got batch_size=" + ::std::to_string(batch_size)
                                          + " seq_len=" + ::std::to_string(seq_len));
        }

        // The row product and the element product both feed the launch, and neither was bounded:
        //
        //     dim3 grid(batch_size, seq_len);                       // gridDim.y caps at 65535
        //     const int n = batch_size * seq_len * hidden_size_;    // int product, can wrap
        //
        // Measured: seq_len = 65536 and the pair 65537 x 65537 both surfaced as "invalid
        // configuration argument" from the launch line, naming neither argument.
        const auto rows = static_cast<long long>(batch_size) * static_cast<long long>(seq_len);
        if (rows > 65535) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax::forward: batch_size * seq_len = " + ::std::to_string(rows)
                                          + " exceeds the 65535 rows a gridDim.y dimension can address");
        }
        const auto elements = rows * static_cast<long long>(hidden_size_);
        if (elements > static_cast<long long>(::std::numeric_limits<int>::max())) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax::forward: batch_size * seq_len * hidden_size = " + ::std::to_string(elements)
                                          + " does not fit the int element count the second launch is sized with");
        }

        memory::Buffer<float> row_sum(static_cast<size_t>(batch_size) * static_cast<size_t>(seq_len));

        dim3 block(256);
        dim3 grid(batch_size, seq_len);
        compute_row_sum_kernel<float><<<grid, block, 0, stream>>>(input, gamma, beta, row_sum.data(), batch_size, seq_len, hidden_size_, eps_);
        CUDA_CHECK(cudaGetLastError());

        const int n = static_cast<int>(elements);
        const int block_size = 256;
        const int grid_size = (n + block_size - 1) / block_size;

        fused_layernorm_softmax_kernel<float><<<grid_size, block_size, 0, stream>>>(input, gamma, beta, output, row_sum.data(), batch_size, seq_len, hidden_size_, eps_);
        CUDA_CHECK(cudaGetLastError());
    }

    bool should_use_fused_kernel(const std::string& op, int batch_size, int num_features) {
        auto& registry = FusionKernelRegistry::instance();
        auto config = registry.get_config();

        int total_elements = batch_size * num_features;
        if (total_elements < config.min_elements_for_fusion) {
            return false;
        }

        if (op == "matmul_bias" && config.fuse_matmul_bias) {
            return registry.is_fusion_enabled("matmul_bias");
        } else if (op == "matmul_bias_activation" && config.fuse_matmul_bias_activation) {
            return registry.is_fusion_enabled("matmul_bias_activation");
        } else if (op == "layernorm_softmax" && config.fuse_layernorm_softmax) {
            return registry.is_fusion_enabled("layernorm_softmax");
        }

        return false;
    }

}  // namespace cuda::neural::fusion
