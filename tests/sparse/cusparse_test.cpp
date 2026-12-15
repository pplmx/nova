#include <gtest/gtest.h>
#include <cuda/sparse/matrix.hpp>
#include <cuda/sparse/cusparse_context.hpp>
#include <cuda/memory/buffer.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace nova::sparse::test {

    using cuda::memory::Buffer;

    template <typename T>
    bool approx_equal(T a, T b, T tol = T {1e-4}) {
        return std::abs(a - b) < tol;
    }

    TEST(SparseOpsGPUTest, SpmvSimple) {
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        Buffer<float> d_x(3);
        Buffer<float> d_y(3);
        std::vector<float> h_y(3);

        d_x.copy_from(x.data(), 3);

        spmv(*matrix, d_x.data(), d_y.data());

        h_y.assign(3, 0.0f);
        d_y.copy_to(h_y.data(), 3);

        EXPECT_TRUE(approx_equal(h_y[0], 6.0f));
        EXPECT_TRUE(approx_equal(h_y[1], 10.0f));
        EXPECT_TRUE(approx_equal(h_y[2], 8.0f));
    }

    TEST(SparseOpsGPUTest, SpmvLarger) {
        const int n = 100;
        std::vector<float> dense(n * n, 0.0f);

        for (int i = 0; i < n; ++i) {
            dense[i * n + i] = 4.0f;
            if (i > 0) {
                dense[i * n + i - 1] = -1.0f;
            }
            if (i < n - 1) {
                dense[i * n + i + 1] = -1.0f;
            }
        }

        auto matrix = SparseMatrix<float>::FromDense(dense.data(), n, n);
        ASSERT_TRUE(matrix.has_value());

        std::vector<float> x(n, 1.0f);
        Buffer<float> d_x(n);
        Buffer<float> d_y(n);
        std::vector<float> h_y(n);

        d_x.copy_from(x.data(), n);

        spmv(*matrix, d_x.data(), d_y.data());

        h_y.assign(n, 0.0f);
        d_y.copy_to(h_y.data(), n);

        EXPECT_TRUE(approx_equal(h_y[0], 3.0f));
        EXPECT_TRUE(approx_equal(h_y[n / 2], 2.0f));
        EXPECT_TRUE(approx_equal(h_y[n - 1], 3.0f));
    }

    TEST(SparseOpsGPUTest, SpmvTranspose) {
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        Buffer<float> d_x(3);
        Buffer<float> d_y(3);
        std::vector<float> h_y(3);

        d_x.copy_from(x.data(), 3);

        spmv_transpose(*matrix, d_x.data(), d_y.data());

        h_y.assign(3, 0.0f);
        d_y.copy_to(h_y.data(), 3);

        EXPECT_TRUE(approx_equal(h_y[0], 6.0f));
        EXPECT_TRUE(approx_equal(h_y[1], 10.0f));
        EXPECT_TRUE(approx_equal(h_y[2], 8.0f));
    }

    TEST(SparseOpsGPUTest, DoublePrecision) {
        std::vector<double> dense = {4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0};
        auto matrix = SparseMatrix<double>::FromDense(dense.data(), 3, 3, 0.0);
        ASSERT_TRUE(matrix.has_value());

        std::vector<double> x = {1.0, 2.0, 3.0};
        Buffer<double> d_x(3);
        Buffer<double> d_y(3);
        std::vector<double> h_y(3);

        d_x.copy_from(x.data(), 3);

        spmv(*matrix, d_x.data(), d_y.data());

        h_y.assign(3, 0.0);
        d_y.copy_to(h_y.data(), 3);

        EXPECT_TRUE(approx_equal(h_y[0], 6.0, 1e-8));
        EXPECT_TRUE(approx_equal(h_y[1], 10.0, 1e-8));
        EXPECT_TRUE(approx_equal(h_y[2], 8.0, 1e-8));
    }

    TEST(SparseOpsGPUTest, CusparseContextSingleton) {
        auto& ctx1 = detail::CusparseContext::get();
        auto& ctx2 = detail::CusparseContext::get();
        EXPECT_EQ(&ctx1, &ctx2);
        EXPECT_NE(ctx1.handle(), nullptr);
    }

    TEST(SparseOpsGPUTest, SpmvAsyncRunsOnItsStreamWithoutBlocking) {
        // 3x3 tridiagonal; y = A * [1, 2, 3] = [6, 10, 8].
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        Buffer<float> d_x(3);
        Buffer<float> d_y(3);
        d_x.copy_from(x.data(), x.size());
        const std::vector<float> sentinel(3, -7.0f);
        d_y.copy_from(sentinel.data(), sentinel.size());

        cudaStream_t stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        // Warm the per-thread workspace up once so capture sees no allocation.
        spmv_async(*matrix, d_x.data(), d_y.data(), stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        d_y.copy_from(sentinel.data(), sentinel.size());

        // A blocking call or a call issued on the default stream would invalidate the
        // capture (cudaErrorStreamCaptureUnsupported / cudaErrorStreamCaptureImplicit);
        // a successful capture proves the product was enqueued on `stream` without waiting.
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        bool threw = false;
        try {
            spmv_async(*matrix, d_x.data(), d_y.data(), stream);
        } catch (...) {
            threw = true;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t capture_status = cudaStreamEndCapture(stream, &graph);
        if (capture_status != cudaSuccess) {
            (void)cudaGetLastError();
        }
        EXPECT_FALSE(threw) << "spmv_async threw while the stream was capturing";
        ASSERT_EQ(capture_status, cudaSuccess) << cudaGetErrorString(capture_status);
        ASSERT_NE(graph, nullptr);

        cudaGraphExec_t executable = nullptr;
        ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::vector<float> h_y(3, 0.0f);
        d_y.copy_to(h_y.data(), h_y.size());
        EXPECT_NEAR(h_y[0], 6.0f, 1e-4f);
        EXPECT_NEAR(h_y[1], 10.0f, 1e-4f);
        EXPECT_NEAR(h_y[2], 8.0f, 1e-4f);

        (void)cudaGraphExecDestroy(executable);
        (void)cudaGraphDestroy(graph);
        (void)cudaStreamDestroy(stream);
    }

    TEST(SparseOpsGPUTest, SynchronousSpmvReturnsOnlyAfterItsStreamCompletes) {
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        Buffer<float> d_x(3);
        Buffer<float> d_y(3);
        d_x.copy_from(x.data(), x.size());

        // Queue a sizeable piece of work ahead of the product on the default stream.
        // A synchronous spmv must drain it before returning, so the default stream is
        // idle when the call returns; an asynchronous implementation would leave it busy.
        Buffer<float> churn(16u * 1024u * 1024u);
        const size_t churn_bytes = churn.size() * sizeof(float);
        for (int i = 0; i < 8; ++i) {
            ASSERT_EQ(cudaMemsetAsync(churn.data(), i, churn_bytes, nullptr), cudaSuccess);
        }

        spmv(*matrix, d_x.data(), d_y.data());
        const cudaError_t pending = cudaStreamQuery(nullptr);
        if (pending != cudaSuccess) {
            (void)cudaGetLastError();
        }
        EXPECT_EQ(pending, cudaSuccess) << "spmv returned while work on its stream was still pending";

        std::vector<float> h_y(3, 0.0f);
        d_y.copy_to(h_y.data(), h_y.size());
        EXPECT_NEAR(h_y[0], 6.0f, 1e-4f);
        EXPECT_NEAR(h_y[1], 10.0f, 1e-4f);
        EXPECT_NEAR(h_y[2], 8.0f, 1e-4f);
    }

    TEST(SparseOpsGPUTest, SpmvAsyncUsesPerStreamWorkspacesAndGrowsThem) {
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        cudaStream_t stream_a = nullptr;
        cudaStream_t stream_b = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking), cudaSuccess);

        const std::vector<float> x_a = {1.0f, 2.0f, 3.0f};
        const std::vector<float> x_b = {-1.0f, 0.5f, 4.0f};
        const std::vector<float> sentinel(3, -99.0f);
        Buffer<float> d_xa(3), d_xb(3), d_ya(3), d_yb(3);
        d_xa.copy_from(x_a.data(), x_a.size());
        d_xb.copy_from(x_b.data(), x_b.size());
        d_ya.copy_from(sentinel.data(), sentinel.size());
        d_yb.copy_from(sentinel.data(), sentinel.size());

        // Both products are in flight at once; sharing one workspace across streams
        // would let one product read the buffer the other is using.
        spmv_async(*matrix, d_xa.data(), d_ya.data(), stream_a);
        spmv_async(*matrix, d_xb.data(), d_yb.data(), stream_b);
        ASSERT_EQ(cudaStreamSynchronize(stream_a), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream_b), cudaSuccess);

        std::vector<float> h_ya(3, 0.0f);
        std::vector<float> h_yb(3, 0.0f);
        d_ya.copy_to(h_ya.data(), h_ya.size());
        d_yb.copy_to(h_yb.data(), h_yb.size());
        EXPECT_NEAR(h_ya[0], 6.0f, 1e-4f);
        EXPECT_NEAR(h_ya[1], 10.0f, 1e-4f);
        EXPECT_NEAR(h_ya[2], 8.0f, 1e-4f);
        EXPECT_NEAR(h_yb[0], -3.5f, 1e-4f);
        EXPECT_NEAR(h_yb[1], 4.5f, 1e-4f);
        EXPECT_NEAR(h_yb[2], 8.5f, 1e-4f);

        // A larger matrix needs a bigger cuSPARSE workspace; the cached one must grow
        // on the same stream without a host wait and still produce the right answer.
        const int n = 256;
        std::vector<float> values;
        std::vector<int> row_offsets(static_cast<size_t>(n) + 1);
        std::vector<int> col_indices;
        for (int row = 0; row < n; ++row) {
            row_offsets[static_cast<size_t>(row)] = static_cast<int>(values.size());
            values.push_back(2.0f);
            col_indices.push_back(row);
            if (row + 1 < n) {
                values.push_back(1.0f);
                col_indices.push_back(row + 1);
            }
        }
        row_offsets[static_cast<size_t>(n)] = static_cast<int>(values.size());
        auto larger = SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);

        const std::vector<float> ones(static_cast<size_t>(n), 1.0f);
        Buffer<float> d_lx(static_cast<size_t>(n));
        Buffer<float> d_ly(static_cast<size_t>(n));
        d_lx.copy_from(ones.data(), ones.size());
        spmv_async(larger, d_lx.data(), d_ly.data(), stream_a);
        ASSERT_EQ(cudaStreamSynchronize(stream_a), cudaSuccess);
        std::vector<float> h_ly(static_cast<size_t>(n), 0.0f);
        d_ly.copy_to(h_ly.data(), h_ly.size());
        for (int row = 0; row < n; ++row) {
            EXPECT_NEAR(h_ly[static_cast<size_t>(row)], row + 1 < n ? 3.0f : 2.0f, 1e-4f);
        }

        (void)cudaStreamDestroy(stream_a);
        (void)cudaStreamDestroy(stream_b);
    }

    TEST(SparseOpsGPUTest, SpmvAsyncReportsARefusedCudaCall) {
        std::vector<float> dense = {4.0f, 1.0f, 0.0f, 1.0f, 3.0f, 1.0f, 0.0f, 1.0f, 2.0f};
        auto matrix = SparseMatrix<float>::FromDense(dense.data(), 3, 3, 0.0f);
        ASSERT_TRUE(matrix.has_value());

        Buffer<float> d_x(3);
        // Zeroing a null output is refused by CUDA. The failure must surface as an
        // exception rather than being left pending for an unrelated later call.
        EXPECT_THROW(spmv_async(*matrix, d_x.data(), static_cast<float*>(nullptr), nullptr), std::runtime_error);
        (void)cudaGetLastError();
    }

}  // namespace nova::sparse::test
