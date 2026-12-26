#include "cuda/neural/fusion/fused_matmul_bias_act.h"
#include "cuda/neural/fusion/kernel_fusion.h"
#include "cuda/neural/matmul.h"

#include "cuda/device/error.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::neural::fusion {

    namespace {

        template <typename T>
        __global__ void apply_bias_kernel_row(T* data, const T* bias, int rows, int cols) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < rows * cols) {
                int col = idx % cols;
                data[idx] += bias[col];
            }
        }

        /// Element count m * n, rejecting products that overflow int.
        long long checked_element_count(const char* entry_point, int m, int n) {
            const auto total = static_cast<long long>(m) * static_cast<long long>(n);
            if (total > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument(std::string(entry_point) + ": m * n = " + std::to_string(total) + " does not fit the int element count the launch and the kernel use");
            }
            return total;
        }

    }  // namespace

    FusedMatmulBiasAct::FusedMatmulBiasAct(const MatmulBiasActConfig& config)
        : config_(config) {
        // Own a private handle unless the caller injected one.
        if (!config_.handle) {
            CUBLAS_CHECK(cublasCreate(&owned_handle_));
        }
    }

    FusedMatmulBiasAct::~FusedMatmulBiasAct() {
        if (owned_handle_) {
            cublasDestroy(owned_handle_);
        }
    }

    void FusedMatmulBiasAct::forward(const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t stream) {
        forward_impl(A, B, bias, C, m, n, k, stream);
    }

    void FusedMatmulBiasAct::forward_impl(const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        cublasHandle_t handle = config_.handle ? config_.handle : owned_handle_;

        // Validate the element count before issuing work. Non-positive
        // dimensions are still passed to cuBLAS so its error contract is preserved.
        const long long element_count = checked_element_count("FusedMatmulBiasAct::forward", m, n);
        const int num_elements = (m > 0 && n > 0) ? static_cast<int>(element_count) : 0;

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // Always bind the requested stream (including nullptr) and restore the
        // handle's previous stream on every exit path.
        cudaStream_t previous_stream = nullptr;
        CUBLAS_CHECK(cublasGetStream(handle, &previous_stream));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        struct StreamRestore {
            cublasHandle_t handle;
            cudaStream_t previous;
            ~StreamRestore() { (void)cublasSetStream(handle, previous); }
        } restore {handle, previous_stream};

        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, n, A, k, &beta, C, n));

        // Empty or non-positive tensor: skip the rejected launch.
        if (m <= 0 || n <= 0) {
            return;
        }
        const int block_size = 256;
        const int grid_size = static_cast<int>((static_cast<long long>(num_elements) + block_size - 1) / block_size);

        apply_bias_kernel_row<float><<<grid_size, block_size, 0, stream>>>(C, bias, m, n);
        CUDA_CHECK(cudaGetLastError());

        if (config_.activation != ActivationType::None) {
            apply_activation<float>(C, num_elements, config_.activation, config_.relu_threshold, stream);
        }
    }

    void FusedMatmulBiasAct::set_activation(ActivationType activation) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_.activation = activation;
    }

    ActivationType FusedMatmulBiasAct::get_activation() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return config_.activation;
    }

    FusionPolicyManager& FusionPolicyManager::instance() {
        static FusionPolicyManager instance;
        return instance;
    }

    void FusionPolicyManager::set_policy(const FusionPolicy& policy) {
        std::lock_guard<std::mutex> lock(mutex_);
        policy_ = policy;
    }

    FusionPolicy FusionPolicyManager::get_policy() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return policy_;
    }

    bool FusionPolicyManager::should_fuse(const std::string& op_name, int element_count) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (element_count < policy_.min_elements_for_fusion) {
            return false;
        }

        if (op_name == "matmul_bias" && policy_.fuse_matmul_bias) {
            return true;
        }
        if (op_name == "matmul_bias_activation" && policy_.fuse_matmul_bias_activation) {
            return true;
        }
        if (op_name == "layernorm_softmax" && policy_.fuse_layernorm_softmax) {
            return true;
        }

        return false;
    }

    void FusionPolicyManager::enable_op(const std::string& op_name) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (op_name == "matmul_bias") {
            policy_.fuse_matmul_bias = true;
        } else if (op_name == "matmul_bias_activation") {
            policy_.fuse_matmul_bias_activation = true;
        } else if (op_name == "layernorm_softmax") {
            policy_.fuse_layernorm_softmax = true;
        }
    }

    void FusionPolicyManager::disable_op(const std::string& op_name) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (op_name == "matmul_bias") {
            policy_.fuse_matmul_bias = false;
        } else if (op_name == "matmul_bias_activation") {
            policy_.fuse_matmul_bias_activation = false;
        } else if (op_name == "layernorm_softmax") {
            policy_.fuse_layernorm_softmax = false;
        }
    }

    std::string FusionPolicyManager::get_policy_summary() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return "FusionPolicy{matmul_bias=" + std::to_string(policy_.fuse_matmul_bias) + ", matmul_bias_activation=" + std::to_string(policy_.fuse_matmul_bias_activation)
               + ", layernorm_softmax=" + std::to_string(policy_.fuse_layernorm_softmax) + "}";
    }

    template <typename T>
    __global__ void relu_kernel(T* data, size_t num_elements, T threshold) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < num_elements) {
            data[idx] = max(data[idx], threshold);
        }
    }

    template <typename T>
    __global__ void sigmoid_kernel(T* data, size_t num_elements) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < num_elements) {
            data[idx] = static_cast<T>(1.0f) / (static_cast<T>(1.0f) + exp(-data[idx]));
        }
    }

    template <typename T>
    __global__ void tanh_kernel(T* data, size_t num_elements) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < num_elements) {
            data[idx] = tanh(data[idx]);
        }
    }

    template <typename T>
    __global__ void gelu_kernel(T* data, size_t num_elements) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < num_elements) {
            T x = data[idx];
            T cdf = 0.5f * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
            data[idx] = x * cdf;
        }
    }

    template <typename T>
    void apply_activation(T* data, size_t num_elements, ActivationType activation, float threshold, cudaStream_t stream) {
        if (num_elements > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("apply_activation: num_elements does not fit the int element count the kernels use");
        }
        if (num_elements == 0) {
            return;
        }
        int block_size = 256;
        int grid_size = static_cast<int>((num_elements + static_cast<size_t>(block_size) - 1) / static_cast<size_t>(block_size));

        if (stream) {
            switch (activation) {
                case ActivationType::ReLU:
                    relu_kernel<T><<<grid_size, block_size, 0, stream>>>(data, num_elements, static_cast<T>(threshold));
                    break;
                case ActivationType::Sigmoid:
                    sigmoid_kernel<T><<<grid_size, block_size, 0, stream>>>(data, num_elements);
                    break;
                case ActivationType::Tanh:
                    tanh_kernel<T><<<grid_size, block_size, 0, stream>>>(data, num_elements);
                    break;
                case ActivationType::GELU:
                    gelu_kernel<T><<<grid_size, block_size, 0, stream>>>(data, num_elements);
                    break;
                case ActivationType::None:
                    break;
            }
        } else {
            switch (activation) {
                case ActivationType::ReLU:
                    relu_kernel<T><<<grid_size, block_size>>>(data, num_elements, static_cast<T>(threshold));
                    break;
                case ActivationType::Sigmoid:
                    sigmoid_kernel<T><<<grid_size, block_size>>>(data, num_elements);
                    break;
                case ActivationType::Tanh:
                    tanh_kernel<T><<<grid_size, block_size>>>(data, num_elements);
                    break;
                case ActivationType::GELU:
                    gelu_kernel<T><<<grid_size, block_size>>>(data, num_elements);
                    break;
                case ActivationType::None:
                    break;
            }
        }

        CUDA_CHECK(cudaGetLastError());
    }

    template void apply_activation<float>(float*, size_t, ActivationType, float, cudaStream_t);

}  // namespace cuda::neural::fusion
