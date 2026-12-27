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

        /// Element count for fused_matmul_bias*, rejecting products that overflow int.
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

            if (hidden_size <= 0) {
                return;
            }
            int idx = b * seq_len + i;
            int offset = idx * hidden_size;

            // Denominator sums the same exp(layernormed) quantity as the numerator.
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

            T row_max = gamma[0] * ((input[offset] - mean) / std_dev) + beta[0];
            for (int j = 1; j < hidden_size; ++j) {
                const T normalized = (input[offset + j] - mean) / std_dev;
                const T affine = gamma[j] * normalized + beta[j];
                row_max = affine > row_max ? affine : row_max;
            }

            T local_sum = 0;
            for (int j = 0; j < hidden_size; ++j) {
                const T normalized = (input[offset + j] - mean) / std_dev;
                local_sum += expf(gamma[j] * normalized + beta[j] - row_max);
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

            if (hidden_size <= 0) {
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
            T row_max = gamma[0] * ((input[(b * seq_len + i) * hidden_size] - mean) / std) + beta[0];
            for (int k = 1; k < hidden_size; ++k) {
                const T k_normalized = (input[(b * seq_len + i) * hidden_size + k] - mean) / std;
                const T affine = gamma[k] * k_normalized + beta[k];
                row_max = affine > row_max ? affine : row_max;
            }
            T layernormed = gamma[j] * normalized + beta[j];

            output[idx] = expf(layernormed - row_max) / row_sum[b * seq_len + i];
        }

    }  // anonymous namespace

    FusionKernelRegistry& FusionKernelRegistry::instance() {
        static FusionKernelRegistry registry;
        return registry;
    }

    void FusionKernelRegistry::register_fusion(const std::string& name, bool enabled) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Keep per-fusion flags and config_ in sync.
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
        std::lock_guard<std::mutex> lock(mutex_);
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
        std::lock_guard<std::mutex> lock(mutex_);
        // Update both config_ and the per-fusion flags.
        config_ = config;
        matmul_bias_enabled_ = config.fuse_matmul_bias;
        matmul_bias_activation_enabled_ = config.fuse_matmul_bias_activation;
        layernorm_softmax_enabled_ = config.fuse_layernorm_softmax;
    }

    FusionConfig FusionKernelRegistry::get_config() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_;
    }

    bool FusionKernelRegistry::should_use_fusion(const std::string& op, long long total_elements) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (total_elements < config_.min_elements_for_fusion) {
            return false;
        }
        if (op == "matmul_bias") {
            return config_.fuse_matmul_bias && matmul_bias_enabled_;
        }
        if (op == "matmul_bias_activation") {
            return config_.fuse_matmul_bias_activation && matmul_bias_activation_enabled_;
        }
        if (op == "layernorm_softmax") {
            return config_.fuse_layernorm_softmax && layernorm_softmax_enabled_;
        }
        return false;
    }

    void fused_matmul_bias(const float* matmul_out, const float* bias, float* output, int batch_size, int num_features, cudaStream_t stream) {
        // Empty batch: nothing to fuse.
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
        // Empty batch: nothing to fuse.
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
        // Empty batch: nothing to fuse.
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
          eps_(eps) {
        if (hidden_size_ <= 0) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax: hidden_size must be positive, got " + ::std::to_string(hidden_size_));
        }
        if (!(eps_ > 0.0f) || !std::isfinite(eps_)) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax: eps must be finite and positive, got " + ::std::to_string(eps_));
        }
    }

    FusedLayerNormSoftmax::~FusedLayerNormSoftmax() {}

    void FusedLayerNormSoftmax::forward(const float* input, float* output, const float* gamma, const float* beta, int batch_size, int seq_len, cudaStream_t stream) {
        // Reject non-positive extents before allocating scratch.
        if (batch_size <= 0 || seq_len <= 0) {
            throw ::std::invalid_argument("FusedLayerNormSoftmax::forward: batch_size and seq_len must be positive, got batch_size=" + ::std::to_string(batch_size)
                                          + " seq_len=" + ::std::to_string(seq_len));
        }

        // Bound rows by gridDim.y's 65535 limit and elements by int range.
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
        // The kernels are asynchronous; keep row_sum alive until the caller's
        // stream has finished reading it.
        struct StreamDrain {
            cudaStream_t stream;
            ~StreamDrain() {
                if (stream == nullptr) {
                    (void)cudaDeviceSynchronize();
                } else {
                    (void)cudaStreamSynchronize(stream);
                }
            }
        } drain {stream};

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
        if (batch_size <= 0 || num_features <= 0) {
            return false;
        }
        const long long total_elements = static_cast<long long>(batch_size) * static_cast<long long>(num_features);
        return FusionKernelRegistry::instance().should_use_fusion(op, total_elements);
    }

}  // namespace cuda::neural::fusion
