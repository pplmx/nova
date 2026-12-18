#include <gtest/gtest.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda/neural/fusion/fused_matmul_bias_act.h>
#include <cuda/neural/fusion/kernel_fusion.h>
#include <cuda/memory/buffer.h>
#include <cuda/device/error.h>
#include <cmath>
#include <stdexcept>

namespace cuda::neural::fusion::test {

    class FusedMatmulBiasActTest : public ::testing::Test {
    protected:
        void SetUp() override {
            cudaGetDevice(&device_);
            cudaStreamCreate(&stream_);
        }

        void TearDown() override { cudaStreamDestroy(stream_); }

        int device_ = 0;
        cudaStream_t stream_ = nullptr;
    };

    TEST_F(FusedMatmulBiasActTest, BasicMatmulBiasRelu) {
        constexpr int m = 128;
        constexpr int n = 256;
        constexpr int k = 64;

        cuda::memory::Buffer<float> A(m * k);
        cuda::memory::Buffer<float> B(k * n);
        cuda::memory::Buffer<float> bias(n);
        cuda::memory::Buffer<float> C(m * n);

        A.fill(1.0f);
        B.fill(2.0f);
        bias.fill(0.5f);
        C.fill(0.0f);

        MatmulBiasActConfig config;
        config.activation = ActivationType::ReLU;
        FusedMatmulBiasAct fused(config);

        fused.forward(A.data(), B.data(), bias.data(), C.data(), m, n, k, stream_);

        cudaStreamSynchronize(stream_);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(FusedMatmulBiasActTest, MatmulBiasSigmoid) {
        constexpr int m = 64;
        constexpr int n = 128;
        constexpr int k = 32;

        cuda::memory::Buffer<float> A(m * k);
        cuda::memory::Buffer<float> B(k * n);
        cuda::memory::Buffer<float> bias(n);
        cuda::memory::Buffer<float> C(m * n);

        A.fill(0.5f);
        B.fill(0.5f);
        bias.fill(0.0f);
        C.fill(0.0f);

        MatmulBiasActConfig config;
        config.activation = ActivationType::Sigmoid;
        FusedMatmulBiasAct fused(config);

        fused.forward(A.data(), B.data(), bias.data(), C.data(), m, n, k, stream_);

        cudaStreamSynchronize(stream_);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(FusedMatmulBiasActTest, MatmulBiasGELU) {
        constexpr int m = 32;
        constexpr int n = 64;
        constexpr int k = 16;

        cuda::memory::Buffer<float> A(m * k);
        cuda::memory::Buffer<float> B(k * n);
        cuda::memory::Buffer<float> bias(n);
        cuda::memory::Buffer<float> C(m * n);

        A.fill(0.1f);
        B.fill(0.2f);
        bias.fill(0.0f);
        C.fill(0.0f);

        MatmulBiasActConfig config;
        config.activation = ActivationType::GELU;
        FusedMatmulBiasAct fused(config);

        fused.forward(A.data(), B.data(), bias.data(), C.data(), m, n, k, stream_);

        cudaStreamSynchronize(stream_);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(FusedMatmulBiasActTest, FusionPolicyManager) {
        auto& manager = FusionPolicyManager::instance();

        FusionPolicy policy;
        policy.fuse_matmul_bias = true;
        policy.fuse_matmul_bias_activation = true;
        policy.fuse_layernorm_softmax = false;
        manager.set_policy(policy);

        auto retrieved_policy = manager.get_policy();
        EXPECT_TRUE(retrieved_policy.fuse_matmul_bias);
        EXPECT_TRUE(retrieved_policy.fuse_matmul_bias_activation);
        EXPECT_FALSE(retrieved_policy.fuse_layernorm_softmax);

        EXPECT_TRUE(manager.should_fuse("matmul_bias", 1024));
        EXPECT_TRUE(manager.should_fuse("matmul_bias_activation", 1024));
        EXPECT_FALSE(manager.should_fuse("layernorm_softmax", 1024));

        EXPECT_FALSE(manager.should_fuse("matmul_bias", 32));
    }

    TEST_F(FusedMatmulBiasActTest, ActivationTypes) {
        MatmulBiasActConfig config;

        config.activation = ActivationType::None;
        EXPECT_EQ(config.activation, ActivationType::None);

        config.activation = ActivationType::ReLU;
        EXPECT_EQ(config.activation, ActivationType::ReLU);

        config.activation = ActivationType::Sigmoid;
        EXPECT_EQ(config.activation, ActivationType::Sigmoid);

        config.activation = ActivationType::Tanh;
        EXPECT_EQ(config.activation, ActivationType::Tanh);

        config.activation = ActivationType::GELU;
        EXPECT_EQ(config.activation, ActivationType::GELU);
    }

    TEST_F(FusedMatmulBiasActTest, RejectsOverflowingElementCount) {
        MatmulBiasActConfig config;
        config.activation = ActivationType::None;
        FusedMatmulBiasAct fused(config);

        EXPECT_THROW(fused.forward(nullptr, nullptr, nullptr, nullptr, 65536, 65536, 1, stream_), std::invalid_argument);
        EXPECT_THROW(fused.forward(nullptr, nullptr, nullptr, nullptr, 46341, 46341, 1, stream_), std::invalid_argument);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(FusedMatmulBiasActTest, RestoresHandleStreamOnEveryCall) {
        cublasHandle_t handle = nullptr;
        ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
        cudaStream_t stream_a = nullptr;
        cudaStream_t stream_b = nullptr;
        ASSERT_EQ(cudaStreamCreate(&stream_a), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&stream_b), cudaSuccess);
        ASSERT_EQ(cublasSetStream(handle, stream_a), CUBLAS_STATUS_SUCCESS);

        MatmulBiasActConfig config;
        config.handle = handle;
        config.activation = ActivationType::None;
        FusedMatmulBiasAct fused(config);

        cuda::memory::Buffer<float> A(4), B(4), bias(2), C(4);
        A.fill(1.0f);
        B.fill(1.0f);
        bias.fill(0.0f);
        C.fill(0.0f);

        fused.forward(A.data(), B.data(), bias.data(), C.data(), 2, 2, 2, stream_b);
        cudaStream_t after = nullptr;
        ASSERT_EQ(cublasGetStream(handle, &after), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(after, stream_a) << "the injected handle's previous stream must be restored";
        ASSERT_EQ(cudaStreamSynchronize(stream_b), cudaSuccess);

        fused.forward(A.data(), B.data(), bias.data(), C.data(), 2, 2, 2, nullptr);
        ASSERT_EQ(cublasGetStream(handle, &after), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(after, stream_a) << "a null-stream call must also restore the previous binding";

        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cublasDestroy(handle), CUBLAS_STATUS_SUCCESS);
        ASSERT_EQ(cudaStreamDestroy(stream_a), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream_b), cudaSuccess);
    }

}  // namespace cuda::neural::fusion::test

// FusedMatmulBiasAct owns a cuBLAS handle; copy and move are deleted so the
// handle is destroyed once.
TEST(FusedMatmulBiasActOwnershipTest, CopyAndMoveAreDeleted) {
    EXPECT_FALSE(std::is_copy_constructible_v<cuda::neural::fusion::FusedMatmulBiasAct>);
    EXPECT_FALSE(std::is_copy_assignable_v<cuda::neural::fusion::FusedMatmulBiasAct>);
    EXPECT_FALSE(std::is_move_constructible_v<cuda::neural::fusion::FusedMatmulBiasAct>);
}
