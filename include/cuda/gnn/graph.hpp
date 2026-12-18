#pragma once

#include <cstddef>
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
              num_cols_(num_cols) {}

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
