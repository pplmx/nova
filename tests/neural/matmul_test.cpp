#include <gtest/gtest.h>
#include "cuda/neural/matmul.h"

#include <cuda_runtime.h>

#include <cublas_v2.h>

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
    // matmul_batch ignored options.stream until this fix. Capturing on a private
    // stream makes the bug observable: the old code launched the GEMM on the null
    // stream during capture, so the graph held no GEMM; zeroing C after capture
    // and launching the graph then left C at zero instead of the product.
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
