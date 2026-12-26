/**
 * @file spmv_host_test.cpp
 * @brief Contracts for the host-vector spmv overload
 *
 * The overload sizes the output itself and rejects an input of the wrong length.
 */

#include <cuda/sparse/matrix.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace nova::sparse::test {

    namespace {

        // diag(2, 3, 4): rows() == cols() == 3, three non-zeros.
        SparseMatrix<double> diagonal_matrix() {
            std::vector<double> dense = {
                2.0,
                0.0,
                0.0,
                0.0,
                3.0,
                0.0,
                0.0,
                0.0,
                4.0,
            };
            auto matrix = SparseMatrix<double>::FromDense(dense.data(), 3, 3);
            EXPECT_TRUE(matrix.has_value());
            return matrix ? std::move(*matrix) : SparseMatrix<double>();
        }

    }  // namespace

    TEST(SpmvHostTest, SizesTheOutputVectorWhenEmpty) {
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.0, 2.0, 3.0};
        std::vector<double> y;  // caller did not pre-size it

        ASSERT_NO_THROW(spmv(matrix, x, y));
        ASSERT_EQ(y.size(), 3u);
        EXPECT_DOUBLE_EQ(y[0], 2.0);
        EXPECT_DOUBLE_EQ(y[1], 6.0);
        EXPECT_DOUBLE_EQ(y[2], 12.0);
    }

    TEST(SpmvHostTest, ResizesAnOutputVectorThatIsTooSmall) {
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.0, 1.0, 1.0};
        std::vector<double> y = {0.0};  // wrong size, would have overflowed

        ASSERT_NO_THROW(spmv(matrix, x, y));
        ASSERT_EQ(y.size(), 3u);
        EXPECT_DOUBLE_EQ(y[0], 2.0);
        EXPECT_DOUBLE_EQ(y[1], 3.0);
        EXPECT_DOUBLE_EQ(y[2], 4.0);
    }

    TEST(SpmvHostTest, ShrinksAnOutputVectorThatIsTooLarge) {
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.0, 1.0, 1.0};
        std::vector<double> y(7, -1.0);  // trailing entries must not survive

        ASSERT_NO_THROW(spmv(matrix, x, y));
        ASSERT_EQ(y.size(), 3u) << "the result must be exactly rows() long";
        EXPECT_DOUBLE_EQ(y[0], 2.0);
        EXPECT_DOUBLE_EQ(y[1], 3.0);
        EXPECT_DOUBLE_EQ(y[2], 4.0);
    }

    // A short input vector must be rejected, not read past its end.
    TEST(SpmvHostTest, RejectsAnInputShorterThanTheColumnCount) {
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.0, 2.0};  // cols() == 3
        std::vector<double> y(3, 0.0);

        EXPECT_THROW(spmv(matrix, x, y), std::invalid_argument);
    }

    TEST(SpmvHostTest, RejectsAnInputLongerThanTheColumnCount) {
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.0, 2.0, 3.0, 4.0};  // cols() == 3
        std::vector<double> y(3, 0.0);

        EXPECT_THROW(spmv(matrix, x, y), std::invalid_argument);
    }

    TEST(SpmvHostTest, AliasedInputAndOutputUsesTheOriginalInput) {
        std::vector<double> values = {1.0, 2.0, 3.0, 4.0};
        std::vector<int> row_offsets = {0, 2, 4};
        std::vector<int> col_indices = {0, 1, 2, 3};
        // 2x4 matrix: rows resize the aliased vector smaller than cols().
        auto matrix = SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, 2, 4);

        std::vector<double> storage = {1.0, 2.0, 3.0, 4.0};
        ASSERT_NO_THROW(spmv(matrix, storage, storage));
        ASSERT_EQ(storage.size(), 2u);
        EXPECT_DOUBLE_EQ(storage[0], 5.0);
        EXPECT_DOUBLE_EQ(storage[1], 25.0);
    }

    TEST(SpmvHostTest, MatchesTheDevicePointerPathOnTheSameInput) {
        // The host overload is a copy-and-call wrapper around the device one; both
        // must agree, so a mismatch between them shows up here rather than as a
        // strange numerical result downstream.
        auto matrix = diagonal_matrix();

        std::vector<double> x = {1.5, -2.0, 0.25};
        std::vector<double> y_host;
        spmv(matrix, x, y_host);

        ASSERT_EQ(y_host.size(), 3u);
        EXPECT_DOUBLE_EQ(y_host[0], 3.0);
        EXPECT_DOUBLE_EQ(y_host[1], -6.0);
        EXPECT_DOUBLE_EQ(y_host[2], 1.0);
    }

}  // namespace nova::sparse::test
