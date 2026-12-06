#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>

#include "cuda/algo/spmv.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

namespace cuda::algo::spmv::test {

    class SpMVTest : public ::testing::Test {
    protected:
        // Drain any sticky CUDA error left by a previous case in the same process.
        //
        // multiply_csr() ends in CUDA_CHECK(cudaGetLastError()), which reports whatever the last
        // CUDA call left behind. A preceding case that provoked an error and did not clear it --
        // an intentionally failing launch, an aborted stream capture -- therefore made THIS case
        // fail with an error it did not cause. Measured once: MultiplyCSRSimple threw
        // "spmv.cu:99 - CUDA error: invalid argument" in a batch where the same case passed alone
        // and in 24 later batch runs.
        //
        // The neighbouring SpmvEmptyTest and SpmvNegativeExtentTest already call
        // (void)cudaGetLastError() for exactly this reason; this fixture had empty hooks.
        void SetUp() override { (void)cudaGetLastError(); }

        // And leave none behind for whoever runs next.
        void TearDown() override { (void)cudaGetLastError(); }
    };
    // multiply_csr sized its grid as ceil(num_rows / block_size), which is zero for an empty
    // matrix. CUDA rejects a zero-block launch, and the CUDA_CHECK below turned that into an
    // exception -- for a request that should do nothing. multiply_csc, right beside it, already
    // clamps with std::max(1, ...) for exactly this reason.
    TEST(SpmvEmptyTest, AZeroRowCountIsANoOp) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        EXPECT_NO_THROW(cuda::algo::spmv::multiply_csr<float>(nullptr, nullptr, nullptr, nullptr, nullptr, 0)) << "an empty matrix multiply should do nothing, not fail to launch";
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a no-op must not leave a pending launch error";
    }

    // The zero-extent case above is legal and stays a no-op. A NEGATIVE extent is a different
    // thing, and none of the three entries rejected one. They take their sizes as ints and use them
    // where a size_t is expected, so the negative value became a larger request rather than an
    // error:
    //
    //     multiply_csc: cudaMemsetAsync(y, 0, static_cast<size_t>(num_rows) * sizeof(float))
    //                   with num_rows = -1 asks to zero 18.4 EiB. Measured: cudaMemsetAsync
    //                   returns cudaSuccess for it, so nothing reports the mistake until an
    //                   unrelated call later faults.
    //     multiply_csr: num_blocks is clamped with std::max(1, ...), so one block is launched and
    //                   its only thread fails `row < num_rows` immediately -- y is left untouched
    //                   and the call looks like a success.
    TEST(SpmvNegativeExtentTest, ANegativeCountIsRefusedRatherThanWidened) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        // The guard runs before any pointer is touched, so null operands are the honest thing to
        // pass: a dereference here would crash the case instead of failing an assertion.
        EXPECT_THROW((cuda::algo::spmv::multiply_csr<float>(nullptr, nullptr, nullptr, nullptr, nullptr, -1)), std::invalid_argument)
            << "a negative row count must not become a one-block no-op";
        EXPECT_THROW((cuda::algo::spmv::multiply_csc<float>(nullptr, nullptr, nullptr, nullptr, nullptr, -1, 4)), std::invalid_argument);
        EXPECT_THROW((cuda::algo::spmv::multiply_csc<float>(nullptr, nullptr, nullptr, nullptr, nullptr, 4, -1)), std::invalid_argument)
            << "the column count sizes the grid and a negative one must not be clamped into a launch";
        EXPECT_THROW((cuda::algo::spmv::multiply<float>(nullptr, nullptr, nullptr, nullptr, nullptr, -1, cuda::algo::spmv::Format::CSR)), std::invalid_argument);
        EXPECT_THROW((cuda::algo::spmv::multiply<float>(nullptr, nullptr, nullptr, nullptr, nullptr, -1, cuda::algo::spmv::Format::CSC)), std::invalid_argument);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a refused call must not leave a pending launch error";
    }

    TEST_F(SpMVTest, MultiplyCSRSimple) {
        std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<int> row_offsets = {0, 2, 3, 4};
        std::vector<int> col_indices = {0, 1, 1, 2};
        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        std::vector<float> y(3);

        cuda::memory::Buffer<float> d_values(values.size());
        cuda::memory::Buffer<int> d_row_offsets(row_offsets.size());
        cuda::memory::Buffer<int> d_col_indices(col_indices.size());
        cuda::memory::Buffer<float> d_x(x.size());
        cuda::memory::Buffer<float> d_y(3);

        cudaMemcpy(d_values.data(), values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_row_offsets.data(), row_offsets.data(), row_offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_col_indices.data(), col_indices.data(), col_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda::algo::spmv::multiply_csr(d_values.data(), d_row_offsets.data(), d_col_indices.data(), d_x.data(), d_y.data(), 3);

        cudaMemcpy(y.data(), d_y.data(), 3 * sizeof(float), cudaMemcpyDeviceToHost);

        EXPECT_NEAR(y[0], 1.0f * 1.0f + 2.0f * 2.0f, 1e-5f);
        EXPECT_NEAR(y[1], 3.0f * 2.0f, 1e-5f);
        EXPECT_NEAR(y[2], 4.0f * 3.0f, 1e-5f);
    }

    TEST_F(SpMVTest, MultiplyCSRDouble) {
        std::vector<double> values = {1.0, 2.0};
        std::vector<int> row_offsets = {0, 1, 2};
        std::vector<int> col_indices = {0, 1};
        std::vector<double> x = {2.0, 3.0};
        std::vector<double> y(2);

        cuda::memory::Buffer<double> d_values(values.size());
        cuda::memory::Buffer<int> d_row_offsets(row_offsets.size());
        cuda::memory::Buffer<int> d_col_indices(col_indices.size());
        cuda::memory::Buffer<double> d_x(x.size());
        cuda::memory::Buffer<double> d_y(2);

        cudaMemcpy(d_values.data(), values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_row_offsets.data(), row_offsets.data(), row_offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_col_indices.data(), col_indices.data(), col_indices.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x.data(), x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice);

        cuda::algo::spmv::multiply_csr(d_values.data(), d_row_offsets.data(), d_col_indices.data(), d_x.data(), d_y.data(), 2);

        cudaMemcpy(y.data(), d_y.data(), 2 * sizeof(double), cudaMemcpyDeviceToHost);

        EXPECT_NEAR(y[0], 1.0 * 2.0, 1e-10);
        EXPECT_NEAR(y[1], 2.0 * 3.0, 1e-10);
    }

    TEST_F(SpMVTest, MultiplyGeneric) {
        std::vector<float> values = {1.0f, 2.0f};
        std::vector<int> offsets = {0, 1, 2};
        std::vector<int> indices = {0, 1};
        std::vector<float> x = {2.0f, 3.0f};
        std::vector<float> y(2);

        cuda::memory::Buffer<float> d_values(values.size());
        cuda::memory::Buffer<int> d_offsets(offsets.size());
        cuda::memory::Buffer<int> d_indices(indices.size());
        cuda::memory::Buffer<float> d_x(x.size());
        cuda::memory::Buffer<float> d_y(2);

        cudaMemcpy(d_values.data(), values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_offsets.data(), offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_indices.data(), indices.data(), indices.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda::algo::spmv::multiply(d_values.data(), d_offsets.data(), d_indices.data(), d_x.data(), d_y.data(), 2, Format::CSR);

        cudaMemcpy(y.data(), d_y.data(), 2 * sizeof(float), cudaMemcpyDeviceToHost);

        EXPECT_NEAR(y[0], 2.0f, 1e-5f);
        EXPECT_NEAR(y[1], 6.0f, 1e-5f);
    }

    TEST_F(SpMVTest, ConfigSetters) {
        SpMVConfig config;
        config.vectorization_width = 8;
        config.row_chunk_size = 128;

        cuda::algo::spmv::set_config(config);

        auto retrieved = cuda::algo::spmv::get_config();
        EXPECT_EQ(retrieved.vectorization_width, 8);
        EXPECT_EQ(retrieved.row_chunk_size, 128);
    }

    TEST_F(SpMVTest, MultiplyCSCSimple) {
        // A = [[1, 0, 2],
        //      [0, 3, 0],
        //      [4, 0, 5]]
        // CSC: col_offsets = [0, 2, 3, 5]
        //      row_indices = [0, 2, 1, 0, 2]
        //      values      = [1, 4, 3, 2, 5]
        // x = [1, 2, 3]
        // y = A * x = [1*1+2*3, 3*2, 4*1+5*3] = [7, 6, 19]
        std::vector<float> values = {1.0f, 4.0f, 3.0f, 2.0f, 5.0f};
        std::vector<int> col_offsets = {0, 2, 3, 5};
        std::vector<int> row_indices = {0, 2, 1, 0, 2};
        std::vector<float> x = {1.0f, 2.0f, 3.0f};
        std::vector<float> y = {0.0f, 0.0f, 0.0f};

        cuda::memory::Buffer<float> d_values(values.size());
        cuda::memory::Buffer<int> d_col_offsets(col_offsets.size());
        cuda::memory::Buffer<int> d_row_indices(row_indices.size());
        cuda::memory::Buffer<float> d_x(x.size());
        cuda::memory::Buffer<float> d_y(y.size());

        d_values.copy_from(values.data(), values.size());
        d_col_offsets.copy_from(col_offsets.data(), col_offsets.size());
        d_row_indices.copy_from(row_indices.data(), row_indices.size());
        d_x.copy_from(x.data(), x.size());

        cuda::algo::spmv::multiply_csc(d_values.data(), d_col_offsets.data(), d_row_indices.data(), d_x.data(), d_y.data(), 3, 3);

        d_y.copy_to(y.data(), y.size());

        EXPECT_NEAR(y[0], 7.0f, 1e-5f);
        EXPECT_NEAR(y[1], 6.0f, 1e-5f);
        EXPECT_NEAR(y[2], 19.0f, 1e-5f);
    }

    TEST_F(SpMVTest, MultiplyCSCRectangularMoreRowsThanCols) {
        // A is 4 rows x 2 cols:
        //   [[1, 2],
        //    [0, 3],
        //    [4, 0],
        //    [0, 5]]
        // CSC: col_offsets = [0, 2, 5], row_indices = [0, 2, 0, 1, 3]
        //      values      = [1, 4, 2, 3, 5]
        // x = [1, 1]; y = A*x = [3, 3, 4, 5].
        // The old signature memsets only num_cols=2 entries: y[2] and y[3] started
        // uninitialized before the atomicAdd scatter polluted them.
        std::vector<float> values = {1.0f, 4.0f, 2.0f, 3.0f, 5.0f};
        std::vector<int> col_offsets = {0, 2, 5};
        std::vector<int> row_indices = {0, 2, 0, 1, 3};
        std::vector<float> x = {1.0f, 1.0f};
        std::vector<float> y = {0.0f, 0.0f, 0.0f, 0.0f};

        cuda::memory::Buffer<float> d_values(values.size());
        cuda::memory::Buffer<int> d_col_offsets(col_offsets.size());
        cuda::memory::Buffer<int> d_row_indices(row_indices.size());
        cuda::memory::Buffer<float> d_x(x.size());
        cuda::memory::Buffer<float> d_y(y.size());

        d_values.copy_from(values.data(), values.size());
        d_col_offsets.copy_from(col_offsets.data(), col_offsets.size());
        d_row_indices.copy_from(row_indices.data(), row_indices.size());
        d_x.copy_from(x.data(), x.size());

        cuda::algo::spmv::multiply_csc(d_values.data(), d_col_offsets.data(), d_row_indices.data(), d_x.data(), d_y.data(), 4, 2);

        d_y.copy_to(y.data(), y.size());

        EXPECT_NEAR(y[0], 3.0f, 1e-5f);
        EXPECT_NEAR(y[1], 3.0f, 1e-5f);
        EXPECT_NEAR(y[2], 4.0f, 1e-5f);
        EXPECT_NEAR(y[3], 5.0f, 1e-5f);
    }

}  // namespace cuda::algo::spmv::test
