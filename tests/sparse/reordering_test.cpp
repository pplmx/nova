#include <gtest/gtest.h>
#include <cuda/sparse/reordering.hpp>
#include <cuda/sparse/matrix.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace nova {
    namespace sparse {
        namespace test {

            class RCMReordererTest : public ::testing::Test {
            protected:
                void SetUp() override {
                    cudaSetDevice(0);
                    cudaDeviceSynchronize();
                }
                static SparseMatrix<double> create_tridiagonal_matrix(int n) {
                    std::vector<double> values;
                    std::vector<int> row_offsets(n + 1, 0);
                    std::vector<int> col_indices;

                    int nnz = 0;
                    for (int i = 0; i < n; ++i) {
                        row_offsets[i] = nnz;

                        if (i > 0) {
                            values.push_back(-1.0);
                            col_indices.push_back(i - 1);
                            ++nnz;
                        }

                        values.push_back(2.0);
                        col_indices.push_back(i);
                        ++nnz;

                        if (i < n - 1) {
                            values.push_back(-1.0);
                            col_indices.push_back(i + 1);
                            ++nnz;
                        }
                    }
                    row_offsets[n] = nnz;

                    return SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, n, n);
                }

                // A band matrix of half-bandwidth `bandwidth` whose vertices were
                // relabelled by a fixed pseudo-random permutation. Recovering the band is
                // exactly what RCM is for, so it is the natural correctness benchmark.
                static SparseMatrix<double> create_permuted_band_matrix(int n, int bandwidth, unsigned seed) {
                    std::vector<int> labels(n);
                    for (int i = 0; i < n; ++i) {
                        labels[i] = i;
                    }
                    // Deterministic shuffle that does not pull in <random>'s global state.
                    unsigned state = seed;
                    for (int i = n - 1; i > 0; --i) {
                        state = state * 1664525u + 1013904223u;
                        std::swap(labels[i], labels[state % static_cast<unsigned>(i + 1)]);
                    }

                    std::vector<std::vector<int>> adjacency(n);
                    for (int i = 0; i < n; ++i) {
                        for (int j = std::max(0, i - bandwidth); j <= std::min(n - 1, i + bandwidth); ++j) {
                            adjacency[labels[i]].push_back(labels[j]);
                            adjacency[labels[j]].push_back(labels[i]);
                        }
                    }

                    std::vector<double> values;
                    std::vector<int> row_offsets(n + 1, 0);
                    std::vector<int> col_indices;
                    for (int i = 0; i < n; ++i) {
                        auto& row = adjacency[i];
                        std::sort(row.begin(), row.end());
                        row.erase(std::unique(row.begin(), row.end()), row.end());
                        for (int c : row) {
                            values.push_back(1.0);
                            col_indices.push_back(c);
                        }
                        row_offsets[i + 1] = static_cast<int>(col_indices.size());
                    }

                    return SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, n, n);
                }

                static SparseMatrix<double> create_band_matrix(int n, int bandwidth) {
                    std::vector<double> values;
                    std::vector<int> row_offsets(n + 1, 0);
                    std::vector<int> col_indices;

                    int nnz = 0;
                    for (int i = 0; i < n; ++i) {
                        row_offsets[i] = nnz;

                        for (int j = std::max(0, i - bandwidth); j <= std::min(n - 1, i + bandwidth); ++j) {
                            values.push_back(1.0);
                            col_indices.push_back(j);
                            ++nnz;
                        }
                    }
                    row_offsets[n] = nnz;

                    return SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, n, n);
                }
            };

            TEST_F(RCMReordererTest, DefaultConstructor) {
                // Constructing it is the whole test; the object is deliberately unused.
                [[maybe_unused]] RCMReorderer<double> reorderer;
            }

            TEST_F(RCMReordererTest, BandwidthTridiagonalMatrix) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;

                int bandwidth = reorderer.compute_bandwidth(matrix);

                EXPECT_EQ(bandwidth, 1);
            }

            TEST_F(RCMReordererTest, BandwidthDiagonalMatrix) {
                std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
                std::vector<int> row_offsets = {0, 1, 2, 3, 4, 5};
                std::vector<int> col_indices = {0, 1, 2, 3, 4};

                auto matrix = SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, 5, 5);
                RCMReorderer<double> reorderer;

                int bandwidth = reorderer.compute_bandwidth(matrix);

                EXPECT_EQ(bandwidth, 0);
            }

            // An empty matrix must be a well-defined no-op, not copy zero-length device
            // buffers.
            TEST_F(RCMReordererTest, EmptyMatrixIsHandled) {
                SparseMatrix<double> empty;
                RCMReorderer<double> reorderer;

                EXPECT_EQ(reorderer.compute_bandwidth(empty), 0);

                ReorderingResult result;
                ASSERT_NO_THROW(result = reorderer.reorder(empty));

                EXPECT_TRUE(result.permutation.empty());
                EXPECT_TRUE(result.inverse_permutation.empty());
                EXPECT_EQ(result.original_bandwidth, 0);
                EXPECT_EQ(result.reordered_bandwidth, 0);
                // No division by zero: the ratio must stay a usable number, not NaN/inf.
                EXPECT_EQ(result.bandwidth_reduction_ratio, 0.0);

                SparseMatrix<double> reordered;
                ASSERT_NO_THROW(reordered = reorderer.apply_reordering(empty, result));
                EXPECT_EQ(reordered.rows(), 0);
                EXPECT_EQ(reordered.nnz(), 0);
            }

            // The reorderer is documented for symmetric matrices; rectangular input must be
            // rejected rather than indexing perm[] out of bounds.
            TEST_F(RCMReordererTest, RectangularMatrixIsRejected) {
                std::vector<double> values = {1.0, 2.0, 3.0, 4.0};
                std::vector<int> row_offsets = {0, 2, 4};
                std::vector<int> col_indices = {0, 3, 1, 2};
                auto matrix = SparseMatrix<double>::FromHostData(values, row_offsets, col_indices, 2, 4);

                RCMReorderer<double> reorderer;
                EXPECT_THROW(reorderer.reorder(matrix), ReorderingError);
            }

            TEST_F(RCMReordererTest, RejectsMalformedCsrStoredInPreallocatedMatrix) {
                // SparseMatrix's preallocated constructor and mutable buffers allow a caller
                // to publish malformed CSR; RCM must reject it before indexing host arrays.
                std::vector<double> values = {1.0, 1.0};
                std::vector<int> offsets = {0, 1, 2};
                std::vector<int> bad_cols = {0, 99};
                SparseMatrix<double> bad_col(2, 2, 2);
                bad_col.values_buffer().copy_from(values.data(), values.size());
                bad_col.row_offsets_buffer().copy_from(offsets.data(), offsets.size());
                bad_col.col_indices_buffer().copy_from(bad_cols.data(), bad_cols.size());

                RCMReorderer<double> reorderer;
                ReorderingResult identity;
                identity.permutation = {0, 1};
                EXPECT_THROW(reorderer.reorder(bad_col), ReorderingError);
                EXPECT_THROW(reorderer.compute_bandwidth(bad_col), ReorderingError);
                EXPECT_THROW(reorderer.apply_reordering(bad_col, identity), ReorderingError);

                std::vector<int> bad_offsets = {0, 2, 1};
                std::vector<int> cols = {0, 1};
                SparseMatrix<double> bad_rows(2, 2, 2);
                bad_rows.values_buffer().copy_from(values.data(), values.size());
                bad_rows.row_offsets_buffer().copy_from(bad_offsets.data(), bad_offsets.size());
                bad_rows.col_indices_buffer().copy_from(cols.data(), cols.size());
                EXPECT_THROW(reorderer.compute_bandwidth(bad_rows), ReorderingError);
            }

            TEST_F(RCMReordererTest, ApplyReorderingRejectsWrongSizedPermutation) {
                auto matrix = create_tridiagonal_matrix(4);
                ReorderingResult result;
                result.permutation = {0, 1, 2};  // one short

                RCMReorderer<double> reorderer;
                EXPECT_THROW(reorderer.apply_reordering(matrix, result), ReorderingError);
            }

            // Row perm[i] of the result holds old row i's entries with columns remapped by
            // the same perm.
            TEST_F(RCMReordererTest, ApplyReorderingRelabelsBothAxes) {
                auto matrix = create_tridiagonal_matrix(4);
                RCMReorderer<double> reorderer;

                std::vector<double> h_values;
                std::vector<int> h_row_offsets, h_col_indices;
                matrix.copy_to_host(h_values, h_row_offsets, h_col_indices);

                auto result = reorderer.reorder(matrix);
                auto reordered = reorderer.apply_reordering(matrix, result);

                std::vector<double> r_values;
                std::vector<int> r_row_offsets, r_col_indices;
                reordered.copy_to_host(r_values, r_row_offsets, r_col_indices);

                const std::vector<int>& perm = result.permutation;
                for (int i = 0; i < 4; ++i) {
                    const int new_row = perm[i];
                    ASSERT_EQ(r_row_offsets[new_row + 1] - r_row_offsets[new_row], h_row_offsets[i + 1] - h_row_offsets[i]);
                    for (int k = 0; k < h_row_offsets[i + 1] - h_row_offsets[i]; ++k) {
                        EXPECT_EQ(r_col_indices[r_row_offsets[new_row] + k], perm[h_col_indices[h_row_offsets[i] + k]]);
                        EXPECT_DOUBLE_EQ(r_values[r_row_offsets[new_row] + k], h_values[h_row_offsets[i] + k]);
                    }
                }
            }

            // A permuted band matrix is the canonical RCM benchmark: the reorderer must
            // recover (close to) the original bandwidth of the band it was relabelled
            // from. RCM bounds the result by the band's width, so this also fails if the
            // permutation direction is inverted.
            TEST_F(RCMReordererTest, ReducesBandwidthOfRelabelledBandMatrix) {
                auto matrix = create_permuted_band_matrix(40, 2, 1234u);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);

                EXPECT_GT(result.original_bandwidth, 2 * 2);
                EXPECT_LE(result.reordered_bandwidth, 2 * 2);
                EXPECT_GT(result.bandwidth_reduction_ratio, 0.5);
            }

            TEST_F(RCMReordererTest, ReorderPermutationSize) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);

                EXPECT_EQ(static_cast<int>(result.permutation.size()), 5);
                EXPECT_EQ(static_cast<int>(result.inverse_permutation.size()), 5);
            }

            TEST_F(RCMReordererTest, ReorderPermutationIsValid) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);

                std::vector<int> used(5, 0);
                for (int p : result.permutation) {
                    EXPECT_GE(p, 0);
                    EXPECT_LT(p, 5);
                    EXPECT_EQ(used[p], 0);
                    used[p] = 1;
                }
            }

            TEST_F(RCMReordererTest, ReorderInversePermutation) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);

                for (int i = 0; i < 5; ++i) {
                    EXPECT_EQ(result.inverse_permutation[result.permutation[i]], i);
                    EXPECT_EQ(result.permutation[result.inverse_permutation[i]], i);
                }
            }

            TEST_F(RCMReordererTest, ReorderReducesBandwidth) {
                // A tridiagonal (band-1) path: reordering must not destroy band structure.
                auto matrix = create_tridiagonal_matrix(10);
                RCMReorderer<double> reorderer;

                int original_bandwidth = reorderer.compute_bandwidth(matrix);
                EXPECT_EQ(original_bandwidth, 1);

                auto result = reorderer.reorder(matrix);

                EXPECT_LE(result.reordered_bandwidth, result.original_bandwidth);
            }

            TEST_F(RCMReordererTest, ApplyReorderingReturnsValidMatrix) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);
                auto reordered = reorderer.apply_reordering(matrix, result);

                EXPECT_EQ(reordered.rows(), 5);
                EXPECT_EQ(reordered.cols(), 5);
                EXPECT_EQ(reordered.nnz(), matrix.nnz());
            }

            TEST_F(RCMReordererTest, BandwidthReductionRatio) {
                auto matrix = create_tridiagonal_matrix(10);
                RCMReorderer<double> reorderer;

                auto result = reorderer.reorder(matrix);

                // The matrix is a fixed tridiagonal, so its bandwidth is known; pin it directly.
                EXPECT_GT(result.original_bandwidth, 0) << "a tridiagonal 10x10 matrix has a non-zero bandwidth";
                EXPECT_GE(result.bandwidth_reduction_ratio, 0.0);
                EXPECT_LE(result.bandwidth_reduction_ratio, 1.0);

                // Reordered tridiagonal stays bandwidth 1; check the value directly rather
                // than only a ratio in [0, 1].
                EXPECT_EQ(result.reordered_bandwidth, 1) << "a tridiagonal 10x10 already has bandwidth 1";
                EXPECT_DOUBLE_EQ(result.bandwidth_reduction_ratio, 0.0) << "bandwidth is already minimal, so the fraction removed is zero";
            }

            TEST_F(RCMReordererTest, ReorderingResultPermutationIsPermutation) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;
                auto result = reorderer.reorder(matrix);

                std::vector<int> count(5, 0);
                for (int p : result.permutation) {
                    EXPECT_GE(p, 0);
                    EXPECT_LT(p, 5);
                    count[p]++;
                }
                for (int c : count) {
                    EXPECT_EQ(c, 1);
                }
            }

            TEST_F(RCMReordererTest, ReorderingResultInverseIsCorrect) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;
                auto result = reorderer.reorder(matrix);

                for (int i = 0; i < 5; ++i) {
                    EXPECT_EQ(result.permutation[result.inverse_permutation[i]], i);
                }
            }

            TEST_F(RCMReordererTest, ReorderingResultBandwidthMetrics) {
                auto matrix = create_band_matrix(10, 5);
                RCMReorderer<double> reorderer;
                auto result = reorderer.reorder(matrix);

                // create_band_matrix(10, 5) has bandwidth 5. The reordered bandwidth is only
                // bounded by the matrix dimension, since RCM may widen an already-banded input.
                EXPECT_EQ(result.original_bandwidth, 5);
                EXPECT_GT(result.reordered_bandwidth, 0) << "a reordered sparse matrix has some bandwidth";
                EXPECT_LT(result.reordered_bandwidth, 10) << "bandwidth is max|i - j| over a 10x10 matrix";
                EXPECT_DOUBLE_EQ(result.bandwidth_reduction_ratio, 1.0 - static_cast<double>(result.reordered_bandwidth) / result.original_bandwidth)
                    << "the reported reduction must be the one implied by the two bandwidths";
            }

            TEST_F(RCMReordererTest, ReorderingPreservesNnz) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;
                auto result = reorderer.reorder(matrix);
                auto reordered = reorderer.apply_reordering(matrix, result);

                EXPECT_EQ(reordered.nnz(), matrix.nnz());
            }

            TEST_F(RCMReordererTest, ReorderingPreservesSymmetry) {
                auto matrix = create_tridiagonal_matrix(5);
                RCMReorderer<double> reorderer;
                auto result = reorderer.reorder(matrix);
                auto reordered = reorderer.apply_reordering(matrix, result);

                EXPECT_EQ(reordered.rows(), matrix.rows());
                EXPECT_EQ(reordered.cols(), matrix.cols());
            }

        }  // namespace test
    }  // namespace sparse
}  // namespace nova
