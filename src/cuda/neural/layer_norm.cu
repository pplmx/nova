#include "cuda/neural/layer_norm.h"

#include "cuda/device/error.h"
#include "cuda/memory/stream_buffer.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cuda::neural {

    LayerNormResult::LayerNormResult(int size)
        : output(nullptr),
          mean(nullptr),
          variance(nullptr),
          d_output(nullptr),
          d_mean(nullptr),
          d_variance(nullptr),
          size(size) {
        if (size < 0) {
            throw std::invalid_argument("LayerNormResult: size must be non-negative, got " + std::to_string(size));
        }
        // Release partial allocations if a later allocation throws, since a
        // throwing constructor does not run the destructor. clear() is safe on a
        // partly-built object.
        try {
            output = new float[size];
            mean = new float[size];
            variance = new float[size];

            CUDA_CHECK(cudaMalloc(&d_output, size * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mean, size * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_variance, size * sizeof(float)));
        } catch (...) {
            clear();
            throw;
        }
    }

    LayerNormResult::~LayerNormResult() {
        clear();
    }

    LayerNormResult::LayerNormResult(LayerNormResult&& other) noexcept
        : output(other.output),
          mean(other.mean),
          variance(other.variance),
          d_output(other.d_output),
          d_mean(other.d_mean),
          d_variance(other.d_variance),
          size(other.size) {
        other.output = nullptr;
        other.mean = nullptr;
        other.variance = nullptr;
        other.d_output = nullptr;
        other.d_mean = nullptr;
        other.d_variance = nullptr;
        other.size = 0;
    }

    LayerNormResult& LayerNormResult::operator=(LayerNormResult&& other) noexcept {
        if (this != &other) {
            // Release current buffers before taking ownership.
            clear();

            output = other.output;
            mean = other.mean;
            variance = other.variance;
            d_output = other.d_output;
            d_mean = other.d_mean;
            d_variance = other.d_variance;
            size = other.size;

            other.output = nullptr;
            other.mean = nullptr;
            other.variance = nullptr;
            other.d_output = nullptr;
            other.d_mean = nullptr;
            other.d_variance = nullptr;
            other.size = 0;
        }
        return *this;
    }

    void LayerNormResult::upload() {
        if (size <= 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(d_output, output, size * sizeof(float), cudaMemcpyHostToDevice));
    }

    void LayerNormResult::download() {
        if (size <= 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(output, d_output, size * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void LayerNormResult::clear() {
        delete[] output;
        delete[] mean;
        delete[] variance;

        if (d_output) {
            cudaFree(d_output);
        }
        if (d_mean) {
            cudaFree(d_mean);
        }
        if (d_variance) {
            cudaFree(d_variance);
        }

        output = nullptr;
        mean = nullptr;
        variance = nullptr;
        d_output = nullptr;
        d_mean = nullptr;
        d_variance = nullptr;
        size = 0;
    }

    namespace {

        constexpr int kLnBlock = 256;

        // Block-wide sum over kLnBlock active lanes; `red` needs kLnBlock/32 floats
        // and the result is broadcast to all threads. The entry barrier prevents a
        // later call's first write from racing the previous call's final read.
        __device__ float ln_block_reduce_sum(float v, float* red) {
            __syncthreads();
            constexpr unsigned kFull = 0xffffffffu;
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_down_sync(kFull, v, o);
            }
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) {
                red[wid] = v;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float acc = (threadIdx.x < kLnBlock / 32) ? red[threadIdx.x] : 0.0f;
                for (int o = 16; o > 0; o >>= 1) {
                    acc += __shfl_down_sync(kFull, acc, o);
                }
                if (lane == 0) {
                    red[0] = acc;
                }
            }
            __syncthreads();
            return red[0];
        }

        // One block per row with block-reduced mean/variance.
        // kWriteStats=false is the inference path, skipping stats stores.
        template <bool kWriteStats>
        __global__ void layer_norm_row_kernel(
            const float* input, const float* gamma, const float* beta, float* output, float* mean, float* variance, int batch_size, int normalized_shape, float eps) {
            const int row = blockIdx.x;
            if (row >= batch_size) {
                return;
            }

            const float* x = input + static_cast<size_t>(row) * normalized_shape;
            __shared__ float red[kLnBlock / 32];

            float sum = 0.0f;
            for (int i = threadIdx.x; i < normalized_shape; i += kLnBlock) {
                sum += x[i];
            }
            const float mean_val = ln_block_reduce_sum(sum, red) / normalized_shape;
            if constexpr (kWriteStats) {
                if (threadIdx.x == 0) {
                    mean[row] = mean_val;
                }
            }

            float var_sum = 0.0f;
            for (int i = threadIdx.x; i < normalized_shape; i += kLnBlock) {
                const float diff = x[i] - mean_val;
                var_sum += diff * diff;
            }
            const float var_val = ln_block_reduce_sum(var_sum, red) / normalized_shape;
            if constexpr (kWriteStats) {
                if (threadIdx.x == 0) {
                    variance[row] = var_val;
                }
            }

            const float inv_std = rsqrtf(var_val + eps);
            const bool affine = (gamma != nullptr && beta != nullptr);

            float* y = output + static_cast<size_t>(row) * normalized_shape;
            for (int i = threadIdx.x; i < normalized_shape; i += kLnBlock) {
                const float normalized = (x[i] - mean_val) * inv_std;
                y[i] = affine ? (gamma[i] * normalized + beta[i]) : normalized;
            }
        }

    }  // anonymous namespace

    void layer_norm(const float* input,
                    const float* gamma,
                    const float* beta,
                    float* output,
                    float* mean,
                    float* variance,
                    int batch_size,
                    int normalized_shape,
                    float eps,
                    cudaStream_t stream) {
        // Reject non-positive extents; zero would launch an invalid grid.
        if (batch_size <= 0) {
            throw std::invalid_argument("layer_norm: batch_size must be positive, got " + std::to_string(batch_size));
        }
        if (normalized_shape <= 0) {
            throw std::invalid_argument("layer_norm: normalized_shape must be positive, got " + std::to_string(normalized_shape));
        }

        layer_norm_row_kernel<true><<<batch_size, kLnBlock, 0, stream>>>(input, gamma, beta, output, mean, variance, batch_size, normalized_shape, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    void layer_norm_inference(const float* input, const float* gamma, const float* beta, float* output, int batch_size, int normalized_shape, float eps, cudaStream_t stream) {
        // Reject non-positive extents before any size_t scratch sizing.
        if (batch_size <= 0) {
            throw std::invalid_argument("layer_norm_inference: batch_size must be positive, got " + std::to_string(batch_size));
        }
        if (normalized_shape <= 0) {
            throw std::invalid_argument("layer_norm_inference: normalized_shape must be positive, got " + std::to_string(normalized_shape));
        }

        // Inference has no mean/variance outputs; the kernel skips stats stores.
        layer_norm_row_kernel<false><<<batch_size, kLnBlock, 0, stream>>>(input, gamma, beta, output, nullptr, nullptr, batch_size, normalized_shape, eps);
        CUDA_CHECK(cudaGetLastError());
    }

    // Trainable LayerNorm: device forward + analytic backward with affine
    // gamma/beta; each row normalizes independently over the replicated hidden dim.

    namespace {

        // Forward: y = gamma * xhat + beta per row, one block per row with
        // block-reduced mean/variance.
        __global__ void ln_forward_trainable_kernel(const float* x, const float* gamma, const float* beta, float* y, int m, int h, float eps) {
            const int row = blockIdx.x;
            if (row >= m) {
                return;
            }
            const float* xr = x + static_cast<size_t>(row) * h;
            float* yr = y + static_cast<size_t>(row) * h;
            __shared__ float red[kLnBlock / 32];
            float sum = 0.0f;
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                sum += xr[j];
            }
            const float mean = ln_block_reduce_sum(sum, red) / h;
            float var = 0.0f;
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                const float d = xr[j] - mean;
                var += d * d;
            }
            var = ln_block_reduce_sum(var, red);
            const float inv = rsqrtf(var / h + eps);
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                const float xhat = (xr[j] - mean) * inv;
                yr[j] = gamma[j] * xhat + beta[j];
            }
        }

        // Backward pass 1 (one block per row): write per-row stats and accumulate
        // dgamma/dbeta with atomics (reduction order differs only at ~ulp level).
        __global__ void ln_backward_stats_kernel(const float* x, const float* gamma, const float* dy, float* dgamma, float* dbeta, float* stats, int m, int h, float eps) {
            const int row = blockIdx.x;
            if (row >= m) {
                return;
            }
            const float* xr = x + static_cast<size_t>(row) * h;
            const float* dyr = dy + static_cast<size_t>(row) * h;
            __shared__ float red[kLnBlock / 32];
            float sum = 0.0f;
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                sum += xr[j];
            }
            const float mean = ln_block_reduce_sum(sum, red) / h;
            float var = 0.0f;
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                const float d = xr[j] - mean;
                var += d * d;
            }
            var = ln_block_reduce_sum(var, red);
            const float inv = rsqrtf(var / h + eps);
            float sdx = 0.0f, sdxh = 0.0f;
            for (int j = threadIdx.x; j < h; j += kLnBlock) {
                const float xhat = (xr[j] - mean) * inv;
                const float dxhat = dyr[j] * gamma[j];
                sdx += dxhat;
                sdxh += dxhat * xhat;
                atomicAdd(&dgamma[j], dyr[j] * xhat);
                atomicAdd(&dbeta[j], dyr[j]);
            }
            sdx = ln_block_reduce_sum(sdx, red);
            sdxh = ln_block_reduce_sum(sdxh, red);
            if (threadIdx.x == 0) {
                float* s = stats + static_cast<size_t>(row) * 4;
                s[0] = mean;
                s[1] = inv;
                s[2] = sdx;
                s[3] = sdxh;
            }
        }

        // Backward pass 2 (element-wise): dL/dx = inv*(dxhat - mean(dxhat) -
        // xhat*mean(dxhat*xhat)).
        __global__ void ln_backward_input_kernel(const float* x, const float* gamma, const float* dy, const float* stats, float* dx, int m, int h) {
            const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(h);
            const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) {
                return;
            }
            const int64_t row = idx / h;
            const int j = static_cast<int>(idx % h);
            const float* s = stats + row * 4;
            const float mean = s[0];
            const float inv = s[1];
            const float sdx = s[2];
            const float sdxh = s[3];
            const float xhat = (x[idx] - mean) * inv;
            const float dxhat = dy[idx] * gamma[j];
            dx[idx] = inv * (dxhat - sdx / h - xhat * (sdxh / h));
        }

        // Grid count computed in 64-bit to avoid overflow.
        int layer_norm_bwd_grid(int m, int h) {
            const int64_t total = static_cast<int64_t>(m) * h;
            const int64_t grid = (total + 255) / 256;
            if (grid > static_cast<int64_t>(2147483647)) {
                throw std::invalid_argument("layer_norm_backward: batch * hidden exceeds the gridDim.x max");
            }
            return static_cast<int>(grid);
        }

    }  // namespace

    void layer_norm_backward(const float* input,
                             const float* gamma,
                             const float* grad_output,
                             float* grad_input,
                             float* grad_gamma,
                             float* grad_beta,
                             int batch_size,
                             int normalized_shape,
                             float eps,
                             cudaStream_t stream) {
        // Allocates per-call stats scratch in the detail entry.
        detail::layer_norm_backward_trainable(input, gamma, grad_output, grad_input, grad_gamma, grad_beta, batch_size, normalized_shape, eps, stream);
    }

    LayerNorm::LayerNorm(int hidden, float eps)
        : hidden_(hidden),
          eps_(eps) {
        if (hidden_ <= 0) {
            throw std::invalid_argument("LayerNorm: hidden must be positive");
        }
        d_gamma_ = std::make_unique<cuda::memory::Buffer<float>>(hidden_);
        d_beta_ = std::make_unique<cuda::memory::Buffer<float>>(hidden_);
    }

    LayerNorm::~LayerNorm() = default;

    void LayerNorm::ensure_stats(int batch) {
        if (d_stats_ && stats_batch_ >= batch) {
            return;
        }
        d_stats_ = std::make_unique<cuda::memory::Buffer<float>>(static_cast<size_t>(batch) * 4);
        stats_batch_ = batch;
    }

    void LayerNorm::set_weight(const float* gamma, const float* beta) {
        d_gamma_->copy_from(gamma, hidden_);
        d_beta_->copy_from(beta, hidden_);
    }

    void LayerNorm::forward(const float* input, float* output, int batch, cudaStream_t stream) {
        detail::layer_norm_forward_trainable(input, d_gamma_->data(), d_beta_->data(), output, batch, hidden_, eps_, stream);
    }

    void LayerNorm::backward(const float* input, const float* grad_output, float* grad_input, float* grad_gamma, float* grad_beta, int batch, cudaStream_t stream) {
        // Reject non-positive batch before sizing stats or launching.
        if (batch <= 0) {
            throw std::invalid_argument("LayerNorm::backward: batch must be positive, got " + std::to_string(batch));
        }
        const int grid = layer_norm_bwd_grid(batch, hidden_);
        ensure_stats(batch);
        CUDA_CHECK(cudaMemsetAsync(grad_gamma, 0, sizeof(float) * hidden_, stream));
        CUDA_CHECK(cudaMemsetAsync(grad_beta, 0, sizeof(float) * hidden_, stream));
        ln_backward_stats_kernel<<<batch, kLnBlock, 0, stream>>>(input, d_gamma_->data(), grad_output, grad_gamma, grad_beta, d_stats_->data(), batch, hidden_, eps_);
        ln_backward_input_kernel<<<grid, 256, 0, stream>>>(input, d_gamma_->data(), grad_output, d_stats_->data(), grad_input, batch, hidden_);
        CUDA_CHECK(cudaGetLastError());
    }

    void LayerNorm::copy_weights(float* gamma, float* beta) const {
        d_gamma_->copy_to(gamma, hidden_);
        d_beta_->copy_to(beta, hidden_);
    }

    void LayerNorm::step(
        optimizers::AdamWOptimizer& opt_gamma, optimizers::AdamWOptimizer& opt_beta, const float* grad_gamma, const float* grad_beta, int step_no, cudaStream_t stream) {
        opt_gamma.step(d_gamma_->data(), grad_gamma, hidden_, step_no, stream);
        opt_beta.step(d_beta_->data(), grad_beta, hidden_, step_no, stream);
    }

    int LayerNorm::hidden() const {
        return hidden_;
    }
    float LayerNorm::eps() const {
        return eps_;
    }

    namespace detail {

        void layer_norm_forward_trainable(const float* x, const float* gamma, const float* beta, float* y, int m, int h, float eps, cudaStream_t stream) {
            if (m <= 0 || h <= 0) {
                throw std::invalid_argument("layer_norm_forward_trainable requires positive m and h");
            }
            ln_forward_trainable_kernel<<<m, kLnBlock, 0, stream>>>(x, gamma, beta, y, m, h, eps);
            CUDA_CHECK(cudaGetLastError());
        }

        void layer_norm_backward_trainable(
            const float* x, const float* gamma, const float* dy, float* dx, float* dgamma, float* dbeta, int m, int h, float eps, cudaStream_t stream) {
            if (m <= 0 || h <= 0) {
                throw std::invalid_argument("layer_norm_backward_trainable requires positive m and h");
            }
            const int grid = layer_norm_bwd_grid(m, h);
            // Per-call row stats must stay alive until the kernels submitted to the caller's
            // stream finish; cudaFreeAsync keeps the call asynchronous.
            cuda::memory::StreamBuffer<float> stats(static_cast<size_t>(m) * 4, stream);
            CUDA_CHECK(cudaMemsetAsync(dgamma, 0, sizeof(float) * h, stream));
            CUDA_CHECK(cudaMemsetAsync(dbeta, 0, sizeof(float) * h, stream));
            ln_backward_stats_kernel<<<m, kLnBlock, 0, stream>>>(x, gamma, dy, dgamma, dbeta, stats.data(), m, h, eps);
            ln_backward_input_kernel<<<grid, 256, 0, stream>>>(x, gamma, dy, stats.data(), dx, m, h);
            CUDA_CHECK(cudaGetLastError());
        }

    }  // namespace detail

}  // namespace cuda::neural
