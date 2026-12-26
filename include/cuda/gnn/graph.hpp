#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nova::gnn {

    /// Host-side CSR adjacency container consumed by the header-only GNN layers.
    ///
    /// The device-resident nova::sparse::SparseMatrix cannot be indexed on the host;
    /// GNN layers operate on caller-owned host arrays, so this minimal container keeps
    /// those arrays together without owning a second sparse linear-algebra API.
    class Graph {
    public:
        Graph() = default;

        Graph(std::vector<float> values, std::vector<int> row_offsets, std::vector<int> col_indices, int num_rows, int num_cols)
            : values_(std::move(values)),
              row_offsets_(std::move(row_offsets)),
              col_indices_(std::move(col_indices)),
              num_rows_(num_rows),
              num_cols_(num_cols) {
            if (num_rows_ < 0 || num_cols_ < 0) {
                throw std::invalid_argument("Graph: dimensions must be non-negative, got " + std::to_string(num_rows_) + "x" + std::to_string(num_cols_));
            }
            if (row_offsets_.size() != static_cast<size_t>(num_rows_) + 1) {
                throw std::invalid_argument("Graph: row_offsets has " + std::to_string(row_offsets_.size()) + " entries, expected " + std::to_string(num_rows_ + 1));
            }
            if (values_.size() != col_indices_.size()) {
                throw std::invalid_argument("Graph: values has " + std::to_string(values_.size()) + " entries but col_indices has " + std::to_string(col_indices_.size()));
            }
            if (values_.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("Graph: edge count exceeds int range");
            }
            if (row_offsets_.front() != 0) {
                throw std::invalid_argument("Graph: row_offsets must start at 0, got " + std::to_string(row_offsets_.front()));
            }
            for (int row = 0; row < num_rows_; ++row) {
                if (row_offsets_[static_cast<size_t>(row) + 1] < row_offsets_[static_cast<size_t>(row)]) {
                    throw std::invalid_argument("Graph: row_offsets decrease at row " + std::to_string(row));
                }
            }
            if (row_offsets_.back() < 0 || static_cast<size_t>(row_offsets_.back()) > col_indices_.size()) {
                throw std::invalid_argument("Graph: row_offsets end " + std::to_string(row_offsets_.back()) + " exceeds col_indices size " + std::to_string(col_indices_.size()));
            }
        }

        int num_rows() const { return num_rows_; }
        int num_cols() const { return num_cols_; }
        int nnz() const { return static_cast<int>(values_.size()); }

        const float* values() const { return values_.data(); }
        const int* row_offsets() const { return row_offsets_.data(); }
        const int* col_indices() const { return col_indices_.data(); }

    private:
        std::vector<float> values_;
        std::vector<int> row_offsets_;
        std::vector<int> col_indices_;
        int num_rows_ = 0;
        int num_cols_ = 0;
    };

}  // namespace nova::gnn
