#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mutex>
#include <string>

namespace cuda::neural::fusion {

    enum class ActivationType { None, ReLU, Sigmoid, Tanh, GELU };

    struct MatmulBiasActConfig {
        cublasHandle_t handle = nullptr;
        ActivationType activation = ActivationType::ReLU;
        float relu_threshold = 0.0f;
    };

    class FusedMatmulBiasAct {
    public:
        explicit FusedMatmulBiasAct(const MatmulBiasActConfig& config);
        ~FusedMatmulBiasAct();

        // Non-copyable/non-movable: the destructor destroys the cuBLAS handle it owns.
        FusedMatmulBiasAct(const FusedMatmulBiasAct&) = delete;
        FusedMatmulBiasAct& operator=(const FusedMatmulBiasAct&) = delete;
        FusedMatmulBiasAct(FusedMatmulBiasAct&&) = delete;
        FusedMatmulBiasAct& operator=(FusedMatmulBiasAct&&) = delete;

        void forward(const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t stream = nullptr);

        void set_activation(ActivationType activation);
        ActivationType get_activation() const;

    private:
        void forward_impl(const float* A, const float* B, const float* bias, float* C, int m, int n, int k, cudaStream_t stream);

        MatmulBiasActConfig config_;
        mutable std::mutex mutex_;
        // Private cuBLAS handle used when config_.handle is null. Never use the
        // global handle: binding a caller's stream to it outlives that stream and
        // breaks later cuda::neural::matmul calls.
        cublasHandle_t owned_handle_ = nullptr;
    };

    struct FusionPolicy {
        bool fuse_matmul_bias = true;
        bool fuse_matmul_bias_activation = true;
        bool fuse_layernorm_softmax = true;
        int min_elements_for_fusion = 64;
        int max_fusion_depth = 4;
    };

    class FusionPolicyManager {
    public:
        static FusionPolicyManager& instance();

        void set_policy(const FusionPolicy& policy);
        FusionPolicy get_policy() const;

        bool should_fuse(const std::string& op_name, int element_count) const;
        void enable_op(const std::string& op_name);
        void disable_op(const std::string& op_name);

        std::string get_policy_summary() const;

    private:
        FusionPolicyManager() = default;
        mutable std::mutex mutex_;
        FusionPolicy policy_;
    };

    template <typename T>
    void apply_activation(T* data, size_t num_elements, ActivationType activation, float threshold = 0.0f, cudaStream_t stream = nullptr);

    template <typename T>
    __global__ void relu_kernel(T* data, size_t num_elements, T threshold);

    template <typename T>
    __global__ void sigmoid_kernel(T* data, size_t num_elements);

    template <typename T>
    __global__ void tanh_kernel(T* data, size_t num_elements);

    template <typename T>
    __global__ void gelu_kernel(T* data, size_t num_elements);

}  // namespace cuda::neural::fusion
