#include <gtest/gtest.h>
#include <stdexcept>
#include <cuda_runtime.h>
#include "cuda_alloc_injection.h"
#include "cuda/neural/sync_batch_norm.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/device/error.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/nccl/nccl_context.h"
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "distributed_test_common.h"

namespace cuda::neural {

    namespace {

        // Thread-per-rank harness (RankBarrier + run_per_rank) lives in
        // distributed_test_common.h; the bounded barrier reports a dead rank rather than hanging.
        using cuda::distributed::test::run_per_rank;

        // Genuine multi-GPU run is possible when >= 2 GPUs, NCCL_TESTS_AVAILABLE="1",
        // and the shared NcclContext initializes (idempotent). GTEST_SKIP is a
        // void-return macro, so callers issue the skip.
        bool multigpu_nccl_ready() {
            auto& mesh_ref = mesh::DeviceMesh::instance();
            mesh_ref.initialize();  // device_count() is 0 until the mesh is initialized
            if (mesh_ref.device_count() < 2) {
                return false;
            }
            const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
            if (nccl_env == nullptr || std::string(nccl_env) != "1") {
                return false;
            }
            auto& ctx = cuda::nccl::NcclContext::instance();
            try {
                ctx.initialize();
            } catch (const std::exception&) {
                return false;
            }
            // Self-heal a broken singleton so a one-off genuine abort does not sink
            // the rest of the suite into silent skips.
            return cuda::distributed::test::heal_and_ready(ctx);
        }

    }  // namespace

    class SyncBatchNormTest : public ::testing::Test {
    protected:
        void SetUp() override { cudaGetDevice(&original_device_); }

        void TearDown() override { cudaSetDevice(original_device_); }

        int original_device_ = 0;
    };

    // forward_training/backward rely on DeviceMesh::device_count(), which is 0 until
    // initialize(). initialize() must be idempotent and leave a usable count.
    TEST(SyncBatchNormMeshTest, InitializingTheMeshIsIdempotent) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        const int first = mesh.device_count();
        EXPECT_GE(first, 1) << "an initialized mesh reports the devices it found";

        mesh.initialize();
        EXPECT_EQ(mesh.device_count(), first) << "a second initialize must not change the count";
    }

    TEST_F(SyncBatchNormTest, Constructor) {
        SyncBatchNorm bn(128, 1e-5f, 0.1f);
        EXPECT_EQ(bn.num_features(), 128);
        EXPECT_EQ(bn.eps(), 1e-5f);
        EXPECT_EQ(bn.momentum(), 0.1f);
        EXPECT_TRUE(bn.is_training());
    }

    TEST_F(SyncBatchNormTest, ModeSwitching) {
        SyncBatchNorm bn(64);

        bn.set_training(true);
        EXPECT_TRUE(bn.is_training());

        bn.set_training(false);
        EXPECT_FALSE(bn.is_training());
    }

    TEST_F(SyncBatchNormTest, SingleGPU_ForwardTraining) {
        auto& mesh = mesh::DeviceMesh::instance();
        // Initialize the mesh so tests do not skip on a real GPU.
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "Requires single GPU (multi-GPU covered by MultiGpu_MatchesGlobalBatchReference)";
        }

        const int batch_size = 4;
        const int num_features = 32;
        const int spatial_size = 8;
        const int n = batch_size * num_features * spatial_size;

        std::vector<float> input(n);
        std::vector<float> output(n);
        for (int i = 0; i < n; ++i) {
            input[i] = static_cast<float>(i % 256) / 128.0f - 1.0f;
        }

        float *d_input, *d_output;
        cudaMalloc(&d_input, n * sizeof(float));
        cudaMalloc(&d_output, n * sizeof(float));
        cudaMemcpy(d_input, input.data(), n * sizeof(float), cudaMemcpyHostToDevice);

        SyncBatchNorm bn(num_features);
        cudaStream_t stream;
        cudaStreamCreate(&stream);

        bn.forward_training(d_input, d_output, batch_size, spatial_size, stream);
        cudaStreamSynchronize(stream);

        std::vector<float> result(n);
        cudaMemcpy(result.data(), d_output, n * sizeof(float), cudaMemcpyDeviceToHost);

        for (int i = 0; i < n; ++i) {
            EXPECT_FALSE(std::isnan(result[i])) << "Output is NaN at index " << i;
            EXPECT_FALSE(std::isinf(result[i])) << "Output is Inf at index " << i;
        }

        cudaStreamDestroy(stream);
        cudaFree(d_input);
        cudaFree(d_output);
    }

    // The free forward_training entry point takes device pointers, must update the
    // caller's running statistics in place, and must write saved stats back.
    TEST_F(SyncBatchNormTest, FreeForwardTrainingUsesDeviceStateAndWritesOutputs) {
        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "Requires single GPU (multi-GPU covered by MultiGpu_MatchesGlobalBatchReference)";
        }

        const int batch_size = 2;
        const int num_features = 3;
        const int spatial_size = 4;
        const int n = batch_size * num_features * spatial_size;
        const int per_feature = batch_size * spatial_size;
        const float eps = 1e-5f;
        const float momentum = 0.25f;

        std::vector<float> input(n);
        for (int i = 0; i < n; ++i) {
            input[i] = static_cast<float>(i % 7) * 0.5f - 1.0f;
        }
        const std::vector<float> gamma = {2.0f, 0.5f, -1.5f};
        const std::vector<float> beta = {0.25f, -0.5f, 1.0f};
        const std::vector<float> initial_mean = {1.5f, -2.0f, 0.75f};
        const std::vector<float> initial_var = {3.0f, 0.25f, 4.5f};

        cuda::memory::Buffer<float> d_in(n), d_out(n);
        cuda::memory::Buffer<float> d_saved_mean(num_features), d_saved_var(num_features);
        cuda::memory::Buffer<float> d_gamma(num_features), d_beta(num_features);
        cuda::memory::Buffer<float> d_running_mean(num_features), d_running_var(num_features);
        d_in.copy_from(input.data(), n);
        d_gamma.copy_from(gamma.data(), num_features);
        d_beta.copy_from(beta.data(), num_features);
        d_running_mean.copy_from(initial_mean.data(), num_features);
        d_running_var.copy_from(initial_var.data(), num_features);
        const std::vector<float> sentinel(num_features, -999.0f);
        d_saved_mean.copy_from(sentinel.data(), num_features);
        d_saved_var.copy_from(sentinel.data(), num_features);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
        ASSERT_NO_THROW(sync_batch_norm_forward_training(d_in.data(),
                                                         d_out.data(),
                                                         d_saved_mean.data(),
                                                         d_saved_var.data(),
                                                         d_gamma.data(),
                                                         d_beta.data(),
                                                         d_running_mean.data(),
                                                         d_running_var.data(),
                                                         batch_size,
                                                         num_features,
                                                         spatial_size,
                                                         eps,
                                                         momentum,
                                                         stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);

        std::vector<float> out(n), saved_mean(num_features), saved_var(num_features), running_mean(num_features), running_var(num_features);
        d_out.copy_to(out.data(), n);
        d_saved_mean.copy_to(saved_mean.data(), num_features);
        d_saved_var.copy_to(saved_var.data(), num_features);
        d_running_mean.copy_to(running_mean.data(), num_features);
        d_running_var.copy_to(running_var.data(), num_features);

        for (int f = 0; f < num_features; ++f) {
            float mean = 0.0f;
            for (int b = 0; b < batch_size; ++b) {
                for (int s = 0; s < spatial_size; ++s) {
                    mean += input[(b * num_features + f) * spatial_size + s];
                }
            }
            mean /= static_cast<float>(per_feature);
            float var = 0.0f;
            for (int b = 0; b < batch_size; ++b) {
                for (int s = 0; s < spatial_size; ++s) {
                    const float diff = input[(b * num_features + f) * spatial_size + s] - mean;
                    var += diff * diff;
                }
            }
            var /= static_cast<float>(per_feature);
            const float inv_std = 1.0f / std::sqrt(var + eps);
            const float expected_running_mean = (1.0f - momentum) * initial_mean[f] + momentum * mean;
            const float expected_running_var = (1.0f - momentum) * initial_var[f] + momentum * var;

            EXPECT_NEAR(saved_mean[f], mean, 1e-4f) << "feature " << f;
            EXPECT_NEAR(saved_var[f], var, 1e-4f) << "feature " << f;
            EXPECT_NEAR(running_mean[f], expected_running_mean, 1e-4f) << "feature " << f;
            EXPECT_NEAR(running_var[f], expected_running_var, 1e-4f) << "feature " << f;
            for (int b = 0; b < batch_size; ++b) {
                for (int s = 0; s < spatial_size; ++s) {
                    const int idx = (b * num_features + f) * spatial_size + s;
                    const float expected = (input[idx] - mean) * inv_std * gamma[f] + beta[f];
                    EXPECT_NEAR(out[idx], expected, 1e-4f) << "element " << idx;
                }
            }
        }
    }

    TEST_F(SyncBatchNormTest, SingleGPU_ForwardInference) {
        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "Requires single GPU (multi-GPU covered by MultiGpu_MatchesGlobalBatchReference)";
        }

        const int batch_size = 4;
        const int num_features = 32;
        const int spatial_size = 8;
        const int n = batch_size * num_features * spatial_size;

        std::vector<float> input(n);
        for (int i = 0; i < n; ++i) {
            input[i] = static_cast<float>(i % 256) / 128.0f - 1.0f;
        }

        float *d_input, *d_output;
        cudaMalloc(&d_input, n * sizeof(float));
        cudaMalloc(&d_output, n * sizeof(float));
        cudaMemcpy(d_input, input.data(), n * sizeof(float), cudaMemcpyHostToDevice);

        SyncBatchNorm bn(num_features);
        cudaStream_t stream;
        cudaStreamCreate(&stream);

        bn.forward_training(d_input, d_output, batch_size, spatial_size, stream);
        cudaStreamSynchronize(stream);

        bn.set_training(false);
        bn.forward_inference(d_input, d_output, batch_size, spatial_size, stream);
        cudaStreamSynchronize(stream);

        std::vector<float> result(n);
        cudaMemcpy(result.data(), d_output, n * sizeof(float), cudaMemcpyDeviceToHost);

        for (int i = 0; i < n; ++i) {
            EXPECT_FALSE(std::isnan(result[i])) << "Output is NaN at index " << i;
        }

        cudaStreamDestroy(stream);
        cudaFree(d_input);
        cudaFree(d_output);
    }

    TEST_F(SyncBatchNormTest, RunningStatsInitialized) {
        SyncBatchNorm bn(64);

        std::vector<float> mean(64);
        std::vector<float> var(64);
        cudaMemcpy(mean.data(), bn.running_mean(), 64 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(var.data(), bn.running_var(), 64 * sizeof(float), cudaMemcpyDeviceToHost);

        for (int i = 0; i < 64; ++i) {
            EXPECT_EQ(mean[i], 0.0f) << "Running mean should be initialized to 0";
            EXPECT_EQ(var[i], 0.0f) << "Running var should be initialized to 0";
        }
    }

    TEST_F(SyncBatchNormTest, GammaBetaInitialization) {
        SyncBatchNorm bn(64);

        std::vector<float> gamma(64);
        std::vector<float> beta(64);
        cudaMemcpy(gamma.data(), bn.gamma(), 64 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(beta.data(), bn.beta(), 64 * sizeof(float), cudaMemcpyDeviceToHost);

        for (int i = 0; i < 64; ++i) {
            EXPECT_EQ(gamma[i], 1.0f) << "Gamma should be initialized to 1";
            EXPECT_EQ(beta[i], 0.0f) << "Beta should be initialized to 0";
        }
    }

    TEST_F(SyncBatchNormTest, SingleGPU_Backward) {
        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "Requires single GPU (multi-GPU covered by MultiGpu_MatchesGlobalBatchReference)";
        }

        const int batch_size = 4;
        const int num_features = 32;
        const int spatial_size = 8;
        const int n = batch_size * num_features * spatial_size;

        std::vector<float> input(n);
        std::vector<float> d_output(n);
        for (int i = 0; i < n; ++i) {
            input[i] = static_cast<float>(i % 256) / 128.0f - 1.0f;
            d_output[i] = static_cast<float>((i % 7) - 3) * 0.1f;
        }

        float *d_input, *d_output_dev, *d_result, *d_d_input, *d_d_gamma, *d_d_beta;
        CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_dev, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_result, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_input, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_gamma, num_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_beta, num_features * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_input, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_output_dev, d_output.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        SyncBatchNorm bn(num_features);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        bn.forward_training(d_input, d_result, batch_size, spatial_size, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bn.backward(d_input, d_output_dev, d_d_input, d_d_gamma, d_d_beta, batch_size, spatial_size, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> d_input_result(n);
        std::vector<float> d_gamma_result(num_features);
        std::vector<float> d_beta_result(num_features);
        CUDA_CHECK(cudaMemcpy(d_input_result.data(), d_d_input, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(d_gamma_result.data(), d_d_gamma, num_features * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(d_beta_result.data(), d_d_beta, num_features * sizeof(float), cudaMemcpyDeviceToHost));

        for (int i = 0; i < n; ++i) {
            EXPECT_FALSE(std::isnan(d_input_result[i])) << "d_input is NaN at index " << i;
            EXPECT_FALSE(std::isinf(d_input_result[i])) << "d_input is Inf at index " << i;
        }
        for (int i = 0; i < num_features; ++i) {
            EXPECT_FALSE(std::isnan(d_gamma_result[i])) << "d_gamma is NaN at index " << i;
            EXPECT_FALSE(std::isinf(d_gamma_result[i])) << "d_gamma is Inf at index " << i;
            EXPECT_FALSE(std::isnan(d_beta_result[i])) << "d_beta is NaN at index " << i;
            EXPECT_FALSE(std::isinf(d_beta_result[i])) << "d_beta is Inf at index " << i;
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output_dev));
        CUDA_CHECK(cudaFree(d_result));
        CUDA_CHECK(cudaFree(d_d_input));
        CUDA_CHECK(cudaFree(d_d_gamma));
        CUDA_CHECK(cudaFree(d_d_beta));
    }

    // backward() gradients must match an independent CPU reference.
    TEST_F(SyncBatchNormTest, BackwardMatchesCPUReference) {
        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "Requires single GPU (multi-GPU covered by MultiGpu_MatchesGlobalBatchReference)";
        }

        const int batch_size = 3;
        const int num_features = 8;
        const int spatial_size = 5;
        const int n = batch_size * num_features * spatial_size;
        const float eps = 1e-5f;
        const int count_per_feature = batch_size * spatial_size;
        const float inv_n = 1.0f / static_cast<float>(count_per_feature);

        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> input(n);
        std::vector<float> d_output(n);
        std::vector<float> gamma(num_features);
        for (int i = 0; i < n; ++i) {
            input[i] = dist(rng);
            d_output[i] = dist(rng) * 0.1f;
        }
        for (int c = 0; c < num_features; ++c) {
            gamma[c] = 0.5f + 0.1f * static_cast<float>(c);
        }

        // ---- CPU reference ----
        auto idx_of = [&](int b, int c, int s) { return (b * num_features + c) * spatial_size + s; };
        std::vector<float> ref_mean(num_features), ref_var(num_features);
        for (int c = 0; c < num_features; ++c) {
            float s = 0.0f;
            for (int b = 0; b < batch_size; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp) {
                    s += input[idx_of(b, c, sp)];
                }
            }
            ref_mean[c] = s * inv_n;
            float v = 0.0f;
            for (int b = 0; b < batch_size; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp) {
                    float d = input[idx_of(b, c, sp)] - ref_mean[c];
                    v += d * d;
                }
            }
            ref_var[c] = v * inv_n;
        }

        std::vector<float> ref_d_input(n, 0.0f);
        std::vector<float> ref_d_gamma(num_features, 0.0f);
        std::vector<float> ref_d_beta(num_features, 0.0f);

        for (int c = 0; c < num_features; ++c) {
            float inv_sigma = 1.0f / std::sqrt(ref_var[c] + eps);
            float sigma3 = inv_sigma * inv_sigma * inv_sigma;

            float dvar = 0.0f, sum_dxhat = 0.0f, sum_dy = 0.0f, sum_dy_xhat = 0.0f, sum_centered = 0.0f;
            std::vector<float> dxhat(count_per_feature), centered(count_per_feature);
            int k = 0;
            for (int b = 0; b < batch_size; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp, ++k) {
                    int idx = idx_of(b, c, sp);
                    centered[k] = input[idx] - ref_mean[c];
                    dxhat[k] = d_output[idx] * gamma[c];
                    sum_dxhat += dxhat[k];
                    sum_dy += d_output[idx];
                    sum_dy_xhat += d_output[idx] * centered[k] * inv_sigma;
                    sum_centered += centered[k];
                    dvar += dxhat[k] * centered[k];
                }
            }
            dvar *= -0.5f * sigma3;
            float dmean = sum_dxhat * (-inv_sigma) + dvar * (-2.0f * inv_n) * sum_centered;

            ref_d_gamma[c] = sum_dy_xhat;
            ref_d_beta[c] = sum_dy;
            for (int k = 0; k < count_per_feature; ++k) {
                int b = k / spatial_size, sp = k % spatial_size;
                ref_d_input[idx_of(b, c, sp)] = dxhat[k] * inv_sigma + dvar * (2.0f * centered[k] * inv_n) + dmean * inv_n;
            }
        }

        // ---- GPU ----
        float *d_input, *d_output_dev, *d_result, *d_d_input, *d_d_gamma, *d_d_beta, *d_gamma;
        CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output_dev, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_result, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_input, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_gamma, num_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_d_beta, num_features * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gamma, num_features * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_output_dev, d_output.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gamma, gamma.data(), num_features * sizeof(float), cudaMemcpyHostToDevice));

        SyncBatchNorm bn(num_features, eps);
        CUDA_CHECK(cudaMemcpy(bn.mutable_gamma(), d_gamma, num_features * sizeof(float), cudaMemcpyDeviceToDevice));
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        bn.forward_training(d_input, d_result, batch_size, spatial_size, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        bn.backward(d_input, d_output_dev, d_d_input, d_d_gamma, d_d_beta, batch_size, spatial_size, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> gpu_d_input(n), gpu_d_gamma(num_features), gpu_d_beta(num_features);
        CUDA_CHECK(cudaMemcpy(gpu_d_input.data(), d_d_input, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_d_gamma.data(), d_d_gamma, num_features * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_d_beta.data(), d_d_beta, num_features * sizeof(float), cudaMemcpyDeviceToHost));

        for (int c = 0; c < num_features; ++c) {
            EXPECT_NEAR(gpu_d_gamma[c], ref_d_gamma[c], 1e-3f) << "d_gamma[" << c << "]";
            EXPECT_NEAR(gpu_d_beta[c], ref_d_beta[c], 1e-3f) << "d_beta[" << c << "]";
        }
        for (int i = 0; i < n; ++i) {
            EXPECT_NEAR(gpu_d_input[i], ref_d_input[i], 1e-3f) << "d_input[" << i << "]";
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output_dev));
        CUDA_CHECK(cudaFree(d_result));
        CUDA_CHECK(cudaFree(d_d_input));
        CUDA_CHECK(cudaFree(d_d_gamma));
        CUDA_CHECK(cudaFree(d_d_beta));
        CUDA_CHECK(cudaFree(d_gamma));
    }

    // The multi-GPU path must match a host reference over the global batch (all
    // ranks' shards concatenated).
    TEST_F(SyncBatchNormTest, MultiGpu_MatchesGlobalBatchReference) {
        if (!multigpu_nccl_ready()) {
            GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
        }

        const int ranks = mesh::DeviceMesh::instance().device_count();
        const int per_rank_batch = 3;
        const int num_features = 8;
        const int spatial_size = 5;
        const int global_batch = per_rank_batch * ranks;
        const int n_per_rank = per_rank_batch * num_features * spatial_size;
        const int n_global = global_batch * num_features * spatial_size;
        const float eps = 1e-5f;
        const float inv_n_global = 1.0f / static_cast<float>(global_batch * spatial_size);

        std::mt19937 rng(424242);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        // Global host data: shard r occupies batch rows [r*per_rank_batch, (r+1)*...).
        std::vector<float> h_input(n_global), h_dout(n_global);
        std::vector<float> gamma(num_features), beta(num_features);
        for (int i = 0; i < n_global; ++i) {
            h_input[i] = dist(rng);
            h_dout[i] = dist(rng) * 0.1f;
        }
        for (int c = 0; c < num_features; ++c) {
            gamma[c] = 0.5f + 0.1f * static_cast<float>(c);
            beta[c] = -0.25f + 0.05f * static_cast<float>(c);
        }

        // ---- Host reference over the GLOBAL batch (single logical rank) ----
        auto idx_of = [&](int b, int c, int s) { return (b * num_features + c) * spatial_size + s; };
        std::vector<float> ref_mean(num_features), ref_var(num_features);
        for (int c = 0; c < num_features; ++c) {
            float s = 0.0f;
            for (int b = 0; b < global_batch; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp) {
                    s += h_input[idx_of(b, c, sp)];
                }
            }
            ref_mean[c] = s * inv_n_global;
            float v = 0.0f;
            for (int b = 0; b < global_batch; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp) {
                    float d = h_input[idx_of(b, c, sp)] - ref_mean[c];
                    v += d * d;
                }
            }
            ref_var[c] = v * inv_n_global;
        }

        // Forward output: (x - mean)/sqrt(var+eps) * gamma + beta.
        std::vector<float> ref_out(n_global);
        for (int i = 0; i < n_global; ++i) {
            int c = (i / spatial_size) % num_features;
            ref_out[i] = (h_input[i] - ref_mean[c]) / std::sqrt(ref_var[c] + eps) * gamma[c] + beta[c];
        }

        // Backward gradients: the standard BN formulas over the global batch. The
        // d_mean calculation keeps the sum(x - mean) term the kernel omits (it is
        // ~0 over the full batch by definition of the mean); the residual is far
        // below the 1e-3 tolerance.
        std::vector<float> ref_d_input(n_global, 0.0f);
        std::vector<float> ref_d_gamma(num_features, 0.0f);
        std::vector<float> ref_d_beta(num_features, 0.0f);
        for (int c = 0; c < num_features; ++c) {
            float inv_sigma = 1.0f / std::sqrt(ref_var[c] + eps);
            float sigma3 = inv_sigma * inv_sigma * inv_sigma;
            float dvar = 0.0f, sum_dxhat = 0.0f, sum_dy = 0.0f, sum_dy_xhat = 0.0f, sum_centered = 0.0f;
            std::vector<float> centered(global_batch * spatial_size);
            std::vector<float> dxhat(global_batch * spatial_size);
            int k = 0;
            for (int b = 0; b < global_batch; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp, ++k) {
                    int idx = idx_of(b, c, sp);
                    centered[k] = h_input[idx] - ref_mean[c];
                    dxhat[k] = h_dout[idx] * gamma[c];
                    sum_dxhat += dxhat[k];
                    sum_dy += h_dout[idx];
                    sum_dy_xhat += h_dout[idx] * centered[k] * inv_sigma;
                    sum_centered += centered[k];
                    dvar += dxhat[k] * centered[k];
                }
            }
            dvar *= -0.5f * sigma3;
            float dmean = sum_dxhat * (-inv_sigma) + dvar * (-2.0f * inv_n_global) * sum_centered;
            ref_d_gamma[c] = sum_dy_xhat;
            ref_d_beta[c] = sum_dy;
            k = 0;
            for (int b = 0; b < global_batch; ++b) {
                for (int sp = 0; sp < spatial_size; ++sp, ++k) {
                    int idx = idx_of(b, c, sp);
                    ref_d_input[idx] = dxhat[k] * inv_sigma + dvar * (2.0f * centered[k] * inv_n_global) + dmean * inv_n_global;
                }
            }
        }

        // ---- Multi-GPU: one thread per rank, each over its own shard ----
        std::vector<std::vector<float>> out_shards(ranks, std::vector<float>(n_per_rank));
        std::vector<std::vector<float>> din_shards(ranks, std::vector<float>(n_per_rank));
        std::vector<std::vector<float>> dgamma_shards(ranks, std::vector<float>(num_features));
        std::vector<std::vector<float>> dbeta_shards(ranks, std::vector<float>(num_features));

        run_per_rank(ranks, [&](int r) {
            const int n_local = per_rank_batch * num_features * spatial_size;
            cuda::memory::Buffer<float> d_in(n_local);
            cuda::memory::Buffer<float> d_dout(n_local);
            cuda::memory::Buffer<float> d_out(n_local);
            cuda::memory::Buffer<float> d_din(n_local);
            cuda::memory::Buffer<float> d_dgamma(num_features);
            cuda::memory::Buffer<float> d_dbeta(num_features);

            // This rank's shard = global rows [r*per_rank_batch, (r+1)*per_rank_batch).
            const int base = r * n_local;
            std::vector<float> shard_in(n_local), shard_dout(n_local);
            for (int i = 0; i < n_local; ++i) {
                shard_in[i] = h_input[base + i];
                shard_dout[i] = h_dout[base + i];
            }
            d_in.copy_from(shard_in.data(), n_local);
            d_dout.copy_from(shard_dout.data(), n_local);

            SyncBatchNorm bn(num_features, eps);
            CUDA_CHECK(cudaMemcpy(bn.mutable_gamma(), gamma.data(), num_features * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(bn.mutable_beta(), beta.data(), num_features * sizeof(float), cudaMemcpyHostToDevice));

            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));
            bn.forward_training(d_in.data(), d_out.data(), per_rank_batch, spatial_size, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            bn.backward(d_in.data(), d_dout.data(), d_din.data(), d_dgamma.data(), d_dbeta.data(), per_rank_batch, spatial_size, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            d_out.copy_to(out_shards[r].data(), n_local);
            d_din.copy_to(din_shards[r].data(), n_local);
            d_dgamma.copy_to(dgamma_shards[r].data(), num_features);
            d_dbeta.copy_to(dbeta_shards[r].data(), num_features);
            CUDA_CHECK(cudaStreamDestroy(stream));
        });

        // ---- Assert: multi-GPU path == single-rank global-batch reference ----
        for (int r = 0; r < ranks; ++r) {
            SCOPED_TRACE("rank " + std::to_string(r));
            int base = r * n_per_rank;
            for (int i = 0; i < n_per_rank; ++i) {
                EXPECT_NEAR(out_shards[r][i], ref_out[base + i], 1e-3f) << "forward output elem " << i;
                EXPECT_NEAR(din_shards[r][i], ref_d_input[base + i], 1e-3f) << "d_input elem " << i;
            }
            for (int c = 0; c < num_features; ++c) {
                EXPECT_NEAR(dgamma_shards[r][c], ref_d_gamma[c], 1e-3f) << "d_gamma[" << c << "]";
                EXPECT_NEAR(dbeta_shards[r][c], ref_d_beta[c], 1e-3f) << "d_beta[" << c << "]";
            }
        }
    }

    // forward_training must reject zero batch/spatial/features instead of producing
    // NaN or zero-grid launches.
    TEST(SyncBatchNormBoundsTest, AZeroExtentIsRejectedByForwardTraining) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        SyncBatchNorm bn(4, 1e-5f, 0.1f);
        std::vector<float> in(4 * 8 * 8, 1.0f);
        std::vector<float> out(4 * 8 * 8, 0.0f);

        EXPECT_THROW(bn.forward_training(in.data(), out.data(), 0, 8, nullptr), std::invalid_argument) << "batch_size 0 divides by zero in inv_n";
        EXPECT_THROW(bn.forward_training(in.data(), out.data(), 4, 0, nullptr), std::invalid_argument) << "spatial_size 0 divides by zero in inv_n";
    }

    // The free entry point must reject bad extents before treating caller pointers as device state.
    TEST(SyncBatchNormBoundsTest, FreeForwardTrainingRejectsBadExtentsBeforeCopies) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        float placeholder = 0.0f;
        EXPECT_THROW(sync_batch_norm_forward_training(
                         &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, 0, 4, 8, 1e-5f, 0.1f, nullptr),
                     std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_forward_training(
                         &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, &placeholder, 2, 2, 1073741824, 1e-5f, 0.1f, nullptr),
                     std::invalid_argument);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    // forward_inference must reject non-positive extents before launching.
    TEST(SyncBatchNormExtentValidationTest, ForwardInferenceRejectsANonPositiveExtent) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        SyncBatchNorm bn(4);
        cuda::memory::Buffer<float> in(64), out(64);

        EXPECT_THROW(bn.forward_inference(in.data(), out.data(), 0, 8, nullptr), std::invalid_argument) << "a zero batch must be reported, not launched as a null grid";
        EXPECT_THROW(bn.forward_inference(in.data(), out.data(), 4, 0, nullptr), std::invalid_argument) << "a zero spatial extent must be reported";
        EXPECT_THROW(bn.forward_inference(in.data(), out.data(), -1, 8, nullptr), std::invalid_argument);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a refused call must not leave a pending launch error behind";
    }

    // The constructor allocates nine device buffers; a throw must release those already taken.
    TEST(SyncBatchNormConstructorExceptionSafetyTest, AFailedAllocationReleasesTheBuffersAlreadyTaken) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        cuda_test::reset_allocation_count();

        // Let two buffers through, fail the third.
        cuda_test::fail_allocation_after(2);
        EXPECT_THROW((void)SyncBatchNorm(8, 1e-5f, 0.1f), std::exception);
        cuda_test::stop_failing_allocations();

        EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "buffers taken before the failure must be released, not left with no owner";
    }

    TEST(SyncBatchNormFreeWrapperTest, BackwardRejectsInvalidArgumentsBeforeDeviceCopies) {
        float placeholder = 0.0f;
        float* ptr = &placeholder;

        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 0, 4, 8, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 2, 4, 0, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 2, 0, 8, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 2, 4, 8, 0.0f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(nullptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 2, 4, 8, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, nullptr, ptr, ptr, 2, 4, 8, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_THROW(sync_batch_norm_backward(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, 2, 2, 1073741824, 1e-5f, nullptr), std::invalid_argument);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "refused calls must not issue device copies";
    }

    namespace {

        __global__ void delayed_bn_state_kernel(float* mean, float* var, float* gamma, int n) {
            const long long start = clock64();
            while (clock64() - start < 4000000LL) {}
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) {
                mean[i] = 0.0f;
                var[i] = 1.0f;
                gamma[i] = 1.0f;
            }
        }

    }  // namespace

    TEST_F(SyncBatchNormTest, FreeBackwardOrdersStateCopiesOnCallerStream) {
        auto& mesh = mesh::DeviceMesh::instance();
        mesh.initialize();
        if (mesh.device_count() != 1) {
            GTEST_SKIP() << "single-rank stream ordering case";
        }

        const int batch_size = 1;
        const int num_features = 2;
        const int spatial_size = 4;
        const int n = batch_size * num_features * spatial_size;

        std::vector<float> input(n, 1.0f);
        std::vector<float> d_output(n, 1.0f);
        std::vector<float> sentinel_mean(num_features, 100.0f);
        std::vector<float> sentinel_var(num_features, 0.0001f);
        std::vector<float> sentinel_gamma(num_features, 0.0f);

        cuda::memory::Buffer<float> d_input(n), d_output_dev(n), d_input_grad(n), d_gamma(num_features), d_beta(num_features);
        cuda::memory::Buffer<float> d_saved_mean(num_features), d_saved_var(num_features), d_gamma_state(num_features);
        d_input.copy_from(input.data(), n);
        d_output_dev.copy_from(d_output.data(), n);
        d_saved_mean.copy_from(sentinel_mean.data(), num_features);
        d_saved_var.copy_from(sentinel_var.data(), num_features);
        d_gamma_state.copy_from(sentinel_gamma.data(), num_features);

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        delayed_bn_state_kernel<<<1, 32, 0, stream>>>(d_saved_mean.data(), d_saved_var.data(), d_gamma_state.data(), num_features);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);

        ASSERT_NO_THROW(sync_batch_norm_backward(d_input.data(),
                                                 d_output_dev.data(),
                                                 d_input_grad.data(),
                                                 d_gamma.data(),
                                                 d_beta.data(),
                                                 d_saved_mean.data(),
                                                 d_saved_var.data(),
                                                 d_gamma_state.data(),
                                                 batch_size,
                                                 num_features,
                                                 spatial_size,
                                                 1e-5f,
                                                 stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> d_gamma_out(num_features), d_beta_out(num_features), d_input_out(n);
        d_gamma.copy_to(d_gamma_out.data(), num_features);
        d_beta.copy_to(d_beta_out.data(), num_features);
        d_input_grad.copy_to(d_input_out.data(), n);

        const float expected_gamma = 4.0f / std::sqrt(1.0f + 1e-5f);
        for (int f = 0; f < num_features; ++f) {
            EXPECT_NEAR(d_gamma_out[f], expected_gamma, 2e-3f) << "state copies were not ordered after the stream's kernel";
            EXPECT_NEAR(d_beta_out[f], 4.0f, 2e-3f);
        }
        for (float value : d_input_out) {
            EXPECT_TRUE(std::isfinite(value));
        }
        ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }

    // Host allocation or copy failures in the constructor must also release the nine device
    // buffers.
    TEST(SyncBatchNormAllocationFailureTest, HostScratchFailureReleasesTheDeviceBuffers) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        cuda_test::reset_allocation_count();
        cuda_test::reset_allocation_count();

        // Index 0 is the new float[], the first allocation inside the constructor.
        cuda_test::fail_host_allocation_after(0);
        EXPECT_THROW((void)SyncBatchNorm(8, 1e-5f, 0.1f), std::bad_alloc) << "the host scratch allocation was expected to fail";
        cuda_test::stop_failing_host_allocations();

        EXPECT_EQ(cuda_test::live_allocation_count(), 0) << "the nine device buffers taken before the host allocation must be released when it throws";
    }

}  // namespace cuda::neural
