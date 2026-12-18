#include <gtest/gtest.h>
#include "cuda/neural/matmul.h"

#include <cuda_runtime.h>

#include <cublas_v2.h>

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

using namespace cuda::neural;

class MatmulTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(MatmulTest, MatmulBatchMatchesPerSliceMatmul) {
    // matmul_batch must equal applying the single-GEMM matmul to each batch
    // slice independently. A/B/C are contiguous row-major stacked matrices
    // (stride = one full matrix), which is the layout the benchmark and
    // callers pass.
    const int batch = 3, m = 4, n = 5, k = 6;
    const size_t a_count = static_cast<size_t>(batch) * m * k;
    const size_t b_count = static_cast<size_t>(batch) * k * n;
    const size_t c_count = static_cast<size_t>(batch) * m * n;

    std::vector<float> h_a(a_count), h_b(b_count), h_c(c_count);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : h_a) {
        v = dist(rng);
    }
    for (float& v : h_b) {
        v = dist(rng);
    }
    for (float& v : h_c) {
        v = dist(rng);
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    float* d_ref = nullptr;
    ASSERT_EQ(cudaMalloc(&d_a, a_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b, b_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_c, c_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ref, c_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, h_a.data(), a_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_b, h_b.data(), b_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_c, h_c.data(), c_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

    // Use a private handle so any context churn in the fixture cannot leave a
    // stale global handle behind.
    cublasHandle_t h;
    ASSERT_EQ(cublasCreate(&h), CUBLAS_STATUS_SUCCESS);
    MatmulOptions opts;
    opts.handle = h;

    matmul_batch(d_a, d_b, d_c, batch, m, n, k, opts);

    for (int b = 0; b < batch; ++b) {
        matmul(d_a + b * m * k, d_b + b * k * n, d_ref + b * m * n, m, n, k, opts);
    }
    cublasDestroy(h);

    std::vector<float> got(c_count), expected(c_count);
    ASSERT_EQ(cudaMemcpy(got.data(), d_c, c_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(expected.data(), d_ref, c_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

    for (size_t i = 0; i < c_count; ++i) {
        EXPECT_NEAR(got[i], expected[i], 1e-4f) << "index " << i;
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFree(d_ref);
}

TEST_F(MatmulTest, MatmulBatchIsCapturedOnTheCallersStream) {
    // matmul_batch must launch on options.stream so graph capture records the GEMM.
    const int batch = 2, m = 2, n = 3, k = 4;
    const size_t a_count = static_cast<size_t>(batch) * m * k;
    const size_t b_count = static_cast<size_t>(batch) * k * n;
    const size_t c_count = static_cast<size_t>(batch) * m * n;
    std::vector<float> h_a(a_count, 1.0f);
    std::vector<float> h_b(b_count, 1.0f);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    ASSERT_EQ(cudaMalloc(&d_a, a_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b, b_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_c, c_count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, h_a.data(), a_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_b, h_b.data(), b_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_c, 0, c_count * sizeof(float)), cudaSuccess);

    cublasHandle_t handle = nullptr;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);

    MatmulOptions opts;
    opts.handle = handle;
    opts.stream = stream;

    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    matmul_batch(d_a, d_b, d_c, batch, m, n, k, opts);
    cudaGraph_t graph = nullptr;
    const cudaError_t capture_status = cudaStreamEndCapture(stream, &graph);
    ASSERT_EQ(capture_status, cudaSuccess) << cudaGetErrorString(capture_status);
    ASSERT_NE(graph, nullptr);

    // Zero C outside the graph so only a captured GEMM can fill it.
    ASSERT_EQ(cudaMemsetAsync(d_c, 0, c_count * sizeof(float), stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    cudaGraphExec_t executable = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    std::vector<float> got(c_count, -999.0f);
    ASSERT_EQ(cudaMemcpy(got.data(), d_c, c_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < c_count; ++i) {
        EXPECT_NEAR(got[i], static_cast<float>(k), 1e-4f) << "index " << i;
    }

    (void)cudaGraphExecDestroy(executable);
    (void)cudaGraphDestroy(graph);
    (void)cudaStreamDestroy(stream);
    (void)cublasDestroy(handle);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}

TEST_F(MatmulTest, GetCublasHandleReturnsValidHandle) {
    cublasHandle_t handle = get_cublas_handle();
    EXPECT_NE(handle, nullptr);
}

TEST_F(MatmulTest, MatmulOptionsHaveDefaults) {
    MatmulOptions options;
    EXPECT_EQ(options.alpha, 1.0f);
    EXPECT_EQ(options.beta, 0.0f);
    EXPECT_EQ(options.trans_a, CUBLAS_OP_N);
    EXPECT_EQ(options.trans_b, CUBLAS_OP_N);
}

TEST_F(MatmulTest, MatmulOptionsCanBeCustomized) {
    MatmulOptions options;
    options.alpha = 2.0f;
    options.beta = 1.0f;
    options.trans_a = CUBLAS_OP_T;

    EXPECT_EQ(options.alpha, 2.0f);
    EXPECT_EQ(options.beta, 1.0f);
    EXPECT_EQ(options.trans_a, CUBLAS_OP_T);
}

TEST_F(MatmulTest, MatmulOptionsWithCublasHandle) {
    cublasHandle_t handle = get_cublas_handle();
    MatmulOptions options;
    options.handle = handle;

    EXPECT_EQ(options.handle, handle);
}

TEST_F(MatmulTest, RestoresPreviousHandleStreamForBothEntryPoints) {
    cublasHandle_t handle = nullptr;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    cudaStream_t stream_a = nullptr;
    cudaStream_t stream_b = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream_a), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&stream_b), cudaSuccess);
    ASSERT_EQ(cublasSetStream(handle, stream_a), CUBLAS_STATUS_SUCCESS);

    const int m = 2, n = 2, k = 2;
    const size_t count = 4;
    std::vector<float> h(count, 1.0f);
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    ASSERT_EQ(cudaMalloc(&d_a, count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b, count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_c, count * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_a, h.data(), count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_b, h.data(), count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

    MatmulOptions opts;
    opts.handle = handle;
    opts.stream = stream_b;

    matmul(d_a, d_b, d_c, m, n, k, opts);
    cudaStream_t after = nullptr;
    ASSERT_EQ(cublasGetStream(handle, &after), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after, stream_a) << "matmul must restore the handle's previous stream";

    matmul_batch(d_a, d_b, d_c, 1, m, n, k, opts);
    ASSERT_EQ(cublasGetStream(handle, &after), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after, stream_a) << "matmul_batch must restore the handle's previous stream";

    opts.stream = nullptr;
    matmul(d_a, d_b, d_c, m, n, k, opts);
    ASSERT_EQ(cublasGetStream(handle, &after), CUBLAS_STATUS_SUCCESS);
    EXPECT_EQ(after, stream_a) << "a null-stream call must restore the previous bind rather than clearing it";

    ASSERT_EQ(cudaStreamSynchronize(stream_b), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    (void)cublasDestroy(handle);
    (void)cudaStreamDestroy(stream_a);
    (void)cudaStreamDestroy(stream_b);
}

TEST_F(MatmulTest, TransposeMappingMatchesRowMajorReference) {
    const int batch = 2, m = 2, n = 3, k = 4;
    cublasHandle_t handle = nullptr;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);

    for (int ta = 0; ta < 2; ++ta) {
        for (int tb = 0; tb < 2; ++tb) {
            std::vector<float> h_a(static_cast<size_t>(m) * k);
            std::vector<float> h_b(static_cast<size_t>(k) * n);
            for (size_t i = 0; i < h_a.size(); ++i) {
                h_a[i] = 0.1f * static_cast<float>(static_cast<int>(i) + 1);
            }
            for (size_t i = 0; i < h_b.size(); ++i) {
                h_b[i] = 0.05f * static_cast<float>(static_cast<int>(i) + 2);
            }

            std::vector<float> ref(static_cast<size_t>(m) * n, 0.0f);
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    for (int p = 0; p < k; ++p) {
                        const float a = ta ? h_a[static_cast<size_t>(p) * m + i] : h_a[static_cast<size_t>(i) * k + p];
                        const float b = tb ? h_b[static_cast<size_t>(j) * k + p] : h_b[static_cast<size_t>(p) * n + j];
                        ref[static_cast<size_t>(i) * n + j] += a * b;
                    }
                }
            }

            const size_t a_count = static_cast<size_t>(batch) * m * k;
            const size_t b_count = static_cast<size_t>(batch) * k * n;
            const size_t c_count = static_cast<size_t>(batch) * m * n;
            std::vector<float> stacked_a(a_count), stacked_b(b_count);
            for (int s = 0; s < batch; ++s) {
                std::copy(h_a.begin(), h_a.end(), stacked_a.begin() + static_cast<std::ptrdiff_t>(s * h_a.size()));
                std::copy(h_b.begin(), h_b.end(), stacked_b.begin() + static_cast<std::ptrdiff_t>(s * h_b.size()));
            }

            float* d_a = nullptr;
            float* d_b = nullptr;
            float* d_c = nullptr;
            ASSERT_EQ(cudaMalloc(&d_a, a_count * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_b, b_count * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_c, c_count * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_a, stacked_a.data(), a_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_b, stacked_b.data(), b_count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

            MatmulOptions opts;
            opts.handle = handle;
            opts.trans_a = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
            opts.trans_b = tb ? CUBLAS_OP_T : CUBLAS_OP_N;

            matmul_batch(d_a, d_b, d_c, batch, m, n, k, opts);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> got_batch(c_count);
            ASSERT_EQ(cudaMemcpy(got_batch.data(), d_c, c_count * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            for (int s = 0; s < batch; ++s) {
                for (int idx = 0; idx < m * n; ++idx) {
                    EXPECT_NEAR(got_batch[static_cast<size_t>(s) * m * n + idx], ref[static_cast<size_t>(idx)], 1e-4f)
                        << "matmul_batch ta=" << ta << " tb=" << tb << " slice=" << s << " idx=" << idx;
                }
            }

            matmul(d_a, d_b, d_c, m, n, k, opts);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> got_single(static_cast<size_t>(m) * n);
            ASSERT_EQ(cudaMemcpy(got_single.data(), d_c, got_single.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            for (int idx = 0; idx < m * n; ++idx) {
                EXPECT_NEAR(got_single[static_cast<size_t>(idx)], ref[static_cast<size_t>(idx)], 1e-4f) << "matmul ta=" << ta << " tb=" << tb << " idx=" << idx;
            }

            cudaFree(d_a);
            cudaFree(d_b);
            cudaFree(d_c);
        }
    }
    (void)cublasDestroy(handle);
}
