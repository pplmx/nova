#include "cuda/graph/csr_graph.h"

#include "cuda/device/error.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

namespace cuda::graph {

    CSRGraph::CSRGraph()
        : num_vertices(0),
          num_edges(0),
          row_offsets(nullptr),
          columns(nullptr),
          weights(nullptr),
          d_row_offsets(nullptr),
          d_columns(nullptr),
          d_weights(nullptr) {}

    CSRGraph::CSRGraph(int num_vertices, int num_edges)
        : num_vertices(num_vertices),
          num_edges(num_edges),
          row_offsets(nullptr),
          columns(nullptr),
          weights(nullptr),
          d_row_offsets(nullptr),
          d_columns(nullptr),
          d_weights(nullptr) {
        // Reject negative dimensions before casting them to size_t for allocation.
        if (num_vertices < 0) {
            throw ::std::invalid_argument("CSRGraph: num_vertices must not be negative, got " + ::std::to_string(num_vertices));
        }
        if (num_edges < 0) {
            throw ::std::invalid_argument("CSRGraph: num_edges must not be negative, got " + ::std::to_string(num_edges));
        }
        // Constructor destructors do not run if allocation throws; release partial arrays.
        try {
            row_offsets = new int[static_cast<size_t>(num_vertices) + 1];
            columns = new int[static_cast<size_t>(num_edges)];
            weights = new float[static_cast<size_t>(num_edges)];
        } catch (...) {
            delete[] row_offsets;
            delete[] columns;
            delete[] weights;
            row_offsets = nullptr;
            columns = nullptr;
            weights = nullptr;
            throw;
        }
    }

    CSRGraph::CSRGraph(CSRGraph&& other) noexcept
        : num_vertices(other.num_vertices),
          num_edges(other.num_edges),
          row_offsets(other.row_offsets),
          columns(other.columns),
          weights(other.weights),
          d_row_offsets(other.d_row_offsets),
          d_columns(other.d_columns),
          d_weights(other.d_weights) {
        // The source must not free what this object now owns.
        other.row_offsets = nullptr;
        other.columns = nullptr;
        other.weights = nullptr;
        other.d_row_offsets = nullptr;
        other.d_columns = nullptr;
        other.d_weights = nullptr;
        other.num_vertices = 0;
        other.num_edges = 0;
    }

    CSRGraph& CSRGraph::operator=(CSRGraph&& other) noexcept {
        if (this != &other) {
            free_device();
            // new[]/delete[] pairs with how the constructor allocates these.
            delete[] row_offsets;
            delete[] columns;
            delete[] weights;

            num_vertices = other.num_vertices;
            num_edges = other.num_edges;
            row_offsets = other.row_offsets;
            columns = other.columns;
            weights = other.weights;
            d_row_offsets = other.d_row_offsets;
            d_columns = other.d_columns;
            d_weights = other.d_weights;

            other.row_offsets = nullptr;
            other.columns = nullptr;
            other.weights = nullptr;
            other.d_row_offsets = nullptr;
            other.d_columns = nullptr;
            other.d_weights = nullptr;
            other.num_vertices = 0;
            other.num_edges = 0;
        }
        return *this;
    }

    CSRGraph::~CSRGraph() {
        clear();
    }

    void CSRGraph::allocate_device() {
        int* new_rows = nullptr;
        int* new_columns = nullptr;
        float* new_weights = nullptr;
        try {
            CUDA_CHECK(cudaMalloc(&new_rows, (static_cast<size_t>(num_vertices) + 1) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&new_columns, static_cast<size_t>(num_edges) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&new_weights, static_cast<size_t>(num_edges) * sizeof(float)));
        } catch (...) {
            if (new_rows != nullptr) {
                (void)cudaFree(new_rows);
            }
            if (new_columns != nullptr) {
                (void)cudaFree(new_columns);
            }
            if (new_weights != nullptr) {
                (void)cudaFree(new_weights);
            }
            throw;
        }
        free_device();
        d_row_offsets = new_rows;
        d_columns = new_columns;
        d_weights = new_weights;
    }

    void CSRGraph::upload() {
        // Require host arrays explicitly; empty trailing copies are not validated by the driver.
        if (row_offsets == nullptr) {
            throw ::std::invalid_argument(
                "CSRGraph::upload: row_offsets is null; construct with dimensions or fill the "
                "graph before uploading");
        }

        if (!d_row_offsets) {
            allocate_device();
        }

        CUDA_CHECK(cudaMemcpy(d_row_offsets, row_offsets, (num_vertices + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_columns, columns, num_edges * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights, weights, num_edges * sizeof(float), cudaMemcpyHostToDevice));
    }

    void CSRGraph::free_device() {
        // Unchecked cudaFree: this runs from the destructor path, where throwing is
        // undefined behaviour. Callers needing errors can check cudaGetLastError().
        if (d_row_offsets) {
            cudaFree(d_row_offsets);
            d_row_offsets = nullptr;
        }
        if (d_columns) {
            cudaFree(d_columns);
            d_columns = nullptr;
        }
        if (d_weights) {
            cudaFree(d_weights);
            d_weights = nullptr;
        }
    }

    void CSRGraph::clear() {
        delete[] row_offsets;
        delete[] columns;
        delete[] weights;

        row_offsets = nullptr;
        columns = nullptr;
        weights = nullptr;

        free_device();

        // Counts describe the buffers; reset them after releasing.
        num_vertices = 0;
        num_edges = 0;
    }

    size_t CSRGraph::memory_usage() const {
        // Report only buffers actually held.
        if (row_offsets == nullptr) {
            return 0;
        }
        const size_t host_mem = static_cast<size_t>(num_vertices + 1) * sizeof(int) + static_cast<size_t>(num_edges) * (sizeof(int) + sizeof(float));
        return host_mem * 2;  // host copy plus the device copy
    }

    std::unique_ptr<CSRGraph> create_csr_from_edges(const int* src_vertices, const int* dst_vertices, const float* weights, int num_vertices, int num_edges) {
        // Validate arguments before indexing counts[] with caller-supplied vertex ids.
        if (num_vertices <= 0) {
            throw ::std::invalid_argument("create_csr_from_edges: num_vertices must be positive, got " + ::std::to_string(num_vertices));
        }
        if (num_edges < 0) {
            throw ::std::invalid_argument("create_csr_from_edges: num_edges must not be negative, got " + ::std::to_string(num_edges));
        }
        if (num_edges > 0 && (src_vertices == nullptr || dst_vertices == nullptr)) {
            throw ::std::invalid_argument("create_csr_from_edges: num_edges is positive but a vertex array is null");
        }

        auto graph = std::make_unique<CSRGraph>(num_vertices, num_edges);

        // Own the scratch arrays so a bad_alloc or range-check throw releases them.
        std::unique_ptr<int[]> counts(new int[num_vertices]());
        for (int i = 0; i < num_edges; ++i) {
            const int src = src_vertices[i];
            if (src < 0 || src >= num_vertices) {
                throw ::std::out_of_range("create_csr_from_edges: src_vertices[" + ::std::to_string(i) + "] = " + ::std::to_string(src) + " is outside [0, "
                                          + ::std::to_string(num_vertices) + ")");
            }
            counts[src]++;
        }

        graph->row_offsets[0] = 0;
        for (int v = 0; v < num_vertices; ++v) {
            graph->row_offsets[v + 1] = graph->row_offsets[v] + counts[v];
        }

        std::unique_ptr<int[]> current_offset(new int[num_vertices]());
        for (int i = 0; i < num_edges; ++i) {
            int src = src_vertices[i];
            const int dst = dst_vertices[i];
            // Reject out-of-range destinations instead of returning malformed columns.
            if (dst < 0 || dst >= num_vertices) {
                throw ::std::out_of_range("create_csr_from_edges: dst_vertices[" + ::std::to_string(i) + "] = " + ::std::to_string(dst) + " is outside [0, "
                                          + ::std::to_string(num_vertices) + ")");
            }
            int pos = graph->row_offsets[src] + current_offset[src]++;
            graph->columns[pos] = dst;
            graph->weights[pos] = weights ? weights[i] : 1.0f;
        }

        return graph;
    }

    std::unique_ptr<CSRGraph> create_csr_from_adjacency(const std::vector<std::vector<int>>& adjacency, const std::vector<std::vector<float>>& weights) {
        const int num_vertices = static_cast<int>(adjacency.size());
        if (!weights.empty() && weights.size() != adjacency.size()) {
            throw std::invalid_argument("create_csr_from_adjacency: weights has " + std::to_string(weights.size()) + " rows but adjacency has " + std::to_string(adjacency.size()));
        }

        int num_edges = 0;
        for (size_t v = 0; v < adjacency.size(); ++v) {
            if (!weights.empty() && weights[v].size() != adjacency[v].size()) {
                throw std::invalid_argument("create_csr_from_adjacency: row " + std::to_string(v) + " has " + std::to_string(weights[v].size()) + " weights but "
                                            + std::to_string(adjacency[v].size()) + " neighbors");
            }
            num_edges += static_cast<int>(adjacency[v].size());
        }

        auto graph = std::make_unique<CSRGraph>(num_vertices, num_edges);

        graph->row_offsets[0] = 0;
        for (int v = 0; v < num_vertices; ++v) {
            graph->row_offsets[v + 1] = graph->row_offsets[v] + static_cast<int>(adjacency[v].size());
        }

        for (int v = 0; v < num_vertices; ++v) {
            int offset = graph->row_offsets[v];
            for (size_t i = 0; i < adjacency[v].size(); ++i) {
                const int neighbour = adjacency[v][i];
                // Reject invalid column indices instead of returning a malformed graph.
                if (neighbour < 0 || neighbour >= num_vertices) {
                    throw ::std::out_of_range("create_csr_from_adjacency: adjacency[" + ::std::to_string(v) + "][" + ::std::to_string(i) + "] = " + ::std::to_string(neighbour)
                                              + " is outside [0, " + ::std::to_string(num_vertices) + ")");
                }
                graph->columns[offset + i] = neighbour;
                graph->weights[offset + i] = weights.empty() ? 1.0f : weights[v][i];
            }
        }

        return graph;
    }

    __global__ void csr_mv_kernel(const int* row_offsets, const int* columns, const float* weights, const float* x, float* y, int num_vertices) {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= num_vertices) {
            return;
        }

        float sum = 0.0f;
        int start = row_offsets[v];
        int end = row_offsets[v + 1];

        for (int i = start; i < end; ++i) {
            sum += weights[i] * x[columns[i]];
        }

        y[v] = sum;
    }

    void csr_mv(const CSRGraph& graph, const float* x, float* y, cudaStream_t stream) {
        // Zero-vertex graph has an empty result; skip the zero-block launch.
        if (graph.num_vertices <= 0) {
            return;
        }
        if (graph.d_row_offsets == nullptr || (graph.num_edges > 0 && graph.d_columns == nullptr)) {
            throw std::logic_error("csr_mv: graph has no device arrays; call upload() first");
        }
        if (y == nullptr || (x == nullptr && graph.num_edges > 0)) {
            throw std::invalid_argument("csr_mv: y must not be null and x must not be null when the graph has edges");
        }

        int block_size = 256;
        int grid_size = (graph.num_vertices + block_size - 1) / block_size;

        csr_mv_kernel<<<grid_size, block_size, 0, stream>>>(graph.d_row_offsets, graph.d_columns, graph.d_weights, x, y, graph.num_vertices);
        CUDA_CHECK(cudaGetLastError());
    }

    __global__ void csr_mv_transpose_kernel(const int* row_offsets, const int* columns, const float* weights, const float* x, float* y, int num_vertices, int num_edges) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= num_edges) {
            return;
        }

        // y = A^T x: edge tid (u -> v) contributes x[u]; recover the source row u by
        // binary search over row_offsets.
        int lo = 0;
        int hi = num_vertices;  // row_offsets[hi] == num_edges
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (row_offsets[mid] <= tid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        const int dst = columns[tid];
        atomicAdd(&y[dst], weights[tid] * x[lo]);
    }

    void csr_mv_transpose(const CSRGraph& graph, const float* x, float* y, cudaStream_t stream) {
        if (graph.num_vertices <= 0) {
            return;
        }
        if (graph.d_row_offsets == nullptr || (graph.num_edges > 0 && graph.d_columns == nullptr)) {
            throw std::logic_error("csr_mv_transpose: graph has no device arrays; call upload() first");
        }
        if (y == nullptr || (x == nullptr && graph.num_edges > 0)) {
            throw std::invalid_argument("csr_mv_transpose: y must not be null and x must not be null when the graph has edges");
        }
        CUDA_CHECK(cudaMemsetAsync(y, 0, graph.num_vertices * sizeof(float), stream));

        int block_size = 256;
        // No edges means y = 0, already written by the memset above.
        if (graph.num_edges <= 0) {
            return;
        }

        int grid_size = (graph.num_edges + block_size - 1) / block_size;

        csr_mv_transpose_kernel<<<grid_size, block_size, 0, stream>>>(graph.d_row_offsets, graph.d_columns, graph.d_weights, x, y, graph.num_vertices, graph.num_edges);
        CUDA_CHECK(cudaGetLastError());
    }

    __global__ void compute_degrees_kernel(const int* row_offsets, int* out_degrees, int num_vertices) {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= num_vertices) {
            return;
        }

        out_degrees[v] = row_offsets[v + 1] - row_offsets[v];
    }

    __global__ void compute_in_degrees_kernel(const int* columns, int* in_degrees, int num_edges) {
        int e = blockIdx.x * blockDim.x + threadIdx.x;
        if (e >= num_edges) {
            return;
        }

        atomicAdd(&in_degrees[columns[e]], 1);
    }

    void compute_degrees(const CSRGraph& graph, int* out_degrees, int* in_degrees, cudaStream_t stream) {
        // Zero-vertex graph would produce a rejected zero-block grid.
        if (graph.num_vertices <= 0) {
            return;
        }
        if (graph.d_row_offsets == nullptr || (in_degrees != nullptr && graph.num_edges > 0 && graph.d_columns == nullptr)) {
            throw std::logic_error("compute_degrees: graph has no device arrays; call upload() first");
        }
        if (out_degrees == nullptr) {
            throw std::invalid_argument("compute_degrees: out_degrees must not be null");
        }

        const int block_size = 256;
        const int vertex_grid = (graph.num_vertices + block_size - 1) / block_size;

        compute_degrees_kernel<<<vertex_grid, block_size, 0, stream>>>(graph.d_row_offsets, out_degrees, graph.num_vertices);
        CUDA_CHECK(cudaGetLastError());

        if (in_degrees) {
            CUDA_CHECK(cudaMemsetAsync(in_degrees, 0, graph.num_vertices * sizeof(int), stream));
            const int edge_grid = std::max(1, (graph.num_edges + block_size - 1) / block_size);
            compute_in_degrees_kernel<<<edge_grid, block_size, 0, stream>>>(graph.d_columns, in_degrees, graph.num_edges);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    bool validate_csr(const CSRGraph& graph) {
        if (graph.num_vertices < 0 || graph.num_edges < 0) {
            return false;
        }

        // Null host arrays mean an invalid graph; report false rather than dereferencing.
        if (graph.row_offsets == nullptr) {
            return false;
        }
        if (graph.num_edges > 0 && graph.columns == nullptr) {
            return false;
        }

        if (graph.row_offsets[0] != 0) {
            return false;
        }
        if (graph.row_offsets[graph.num_vertices] != graph.num_edges) {
            return false;
        }

        for (int v = 0; v < graph.num_vertices; ++v) {
            if (graph.row_offsets[v] > graph.row_offsets[v + 1]) {
                return false;
            }
            for (int i = graph.row_offsets[v]; i < graph.row_offsets[v + 1]; ++i) {
                if (graph.columns[i] < 0 || graph.columns[i] >= graph.num_vertices) {
                    return false;
                }
            }
        }

        return true;
    }

}  // namespace cuda::graph
