#include "cuda/algo/sssp.h"

#include "cuda/device/error.h"

#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <stdexcept>
#include <string>

namespace cuda::algo::sssp {

    static SSSPConfig g_config;

    void set_config(const SSSPConfig& config) {
        g_config = config;
    }

    SSSPConfig get_config() {
        return g_config;
    }

    template <typename Weight>
    RunStats delta_stepping(const graph::CSRGraph& graph, int source, Weight* distances, Weight delta, cudaStream_t stream) {
        // Delegates to Bellman-Ford; delta only selects a bucket strategy and never
        // changes the result. A bucket-parallel delta-stepping implementation is not
        // yet available.
        (void)delta;
        return bellman_ford(graph, source, distances, stream);
    }

    template <typename Weight>
    RunStats bellman_ford(const graph::CSRGraph& graph, int source, Weight* distances, cudaStream_t stream) {
        const int num_vertices = static_cast<int>(graph.num_vertices);
        if (num_vertices <= 0) {
            throw ::std::invalid_argument("sssp::bellman_ford: graph must have at least one vertex");
        }
        if (source < 0 || source >= num_vertices) {
            throw ::std::out_of_range("sssp::bellman_ford: source " + ::std::to_string(source) + " is outside [0, " + ::std::to_string(num_vertices) + ")");
        }
        if (distances == nullptr) {
            throw ::std::invalid_argument("sssp::bellman_ford: distances must not be null");
        }
        if (!graph::validate_csr(graph)) {
            throw ::std::invalid_argument("sssp::bellman_ford: graph CSR arrays are missing or inconsistent");
        }
        const int* row_offsets = graph.row_offsets;
        const int* col_indices = graph.columns;
        const float* graph_weights = graph.weights;

        // Run Bellman-Ford on a host vector using the caller-populated CSR host arrays,
        // then publish to the device buffer. thrust::host_vector avoids libcu++'s
        // incomplete std::vector shadowing in this TU.
        thrust::host_vector<Weight> h_dist(static_cast<size_t>(num_vertices), static_cast<Weight>(INF));
        h_dist[source] = Weight {0};

        RunStats stats;
        for (int iter = 0; iter < num_vertices - 1; ++iter) {
            stats.iterations = iter + 1;
            bool changed = false;

            for (int u = 0; u < num_vertices; ++u) {
                if (h_dist[u] == static_cast<Weight>(INF)) {
                    continue;
                }

                const int row_start = row_offsets[u];
                const int row_end = row_offsets[u + 1];

                for (int i = row_start; i < row_end; ++i) {
                    int v = col_indices[i];
                    Weight w = graph_weights ? static_cast<Weight>(graph_weights[i]) : Weight {1};

                    if (h_dist[u] + w < h_dist[v]) {
                        h_dist[v] = h_dist[u] + w;
                        changed = true;
                    }
                }
            }

            if (!changed) {
                stats.converged = true;
                break;
            }
        }

        // A run using all n-1 rounds may still be correct, so do one more pass: any
        // further relaxation means a reachable negative cycle and unbounded distances.
        stats.converged = true;
        for (int u = 0; u < num_vertices && !stats.negative_cycle; ++u) {
            if (h_dist[u] == static_cast<Weight>(INF)) {
                continue;
            }
            const int row_start = row_offsets[u];
            const int row_end = row_offsets[u + 1];
            for (int i = row_start; i < row_end; ++i) {
                const int v = col_indices[i];
                const Weight w = graph_weights ? static_cast<Weight>(graph_weights[i]) : Weight {1};
                if (h_dist[u] + w < h_dist[v]) {
                    stats.negative_cycle = true;
                    break;
                }
            }
        }
        if (stats.negative_cycle) {
            stats.converged = false;
        }

        CUDA_CHECK(cudaMemcpyAsync(distances, h_dist.data(), num_vertices * sizeof(Weight), cudaMemcpyHostToDevice, stream));
        // Keep this path synchronous so callers observe a fully-written buffer.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return stats;
    }

    template <typename Weight>
    RunStats compute_distances(const graph::CSRGraph& graph, int source, Weight delta, Weight* distances, cudaStream_t stream) {
        if (g_config.use_delta_stepping) {
            return delta_stepping(graph, source, distances, delta, stream);
        }
        return bellman_ford(graph, source, distances, stream);
    }

    template <typename Weight>
    memory::Buffer<Weight> compute_distances(const graph::CSRGraph& graph, int source, Weight delta, cudaStream_t stream) {
        const int num_vertices = static_cast<int>(graph.num_vertices);
        memory::Buffer<Weight> distances(static_cast<size_t>(num_vertices));
        (void)compute_distances(graph, source, delta, distances.data(), stream);
        return distances;
    }

    SSSPResult run(const graph::CSRGraph& graph, int source, float delta, cudaStream_t stream) {
        SSSPResult result;
        result.num_vertices = static_cast<int>(graph.num_vertices);
        // Report the solver's actual convergence and iteration count.
        result.converged = false;
        result.iterations = 0;
        result.negative_cycle = false;

        result.distances = memory::Buffer<float>(static_cast<size_t>(graph.num_vertices));
        const RunStats stats = compute_distances<float>(graph, source, delta, result.distances.data(), stream);
        result.converged = stats.converged;
        result.iterations = stats.iterations;
        result.negative_cycle = stats.negative_cycle;

        return result;
    }

    template RunStats delta_stepping<float>(const graph::CSRGraph&, int, float*, float, cudaStream_t);

    template RunStats bellman_ford<float>(const graph::CSRGraph&, int, float*, cudaStream_t);

    template RunStats compute_distances<float>(const graph::CSRGraph&, int, float, float*, cudaStream_t);
    template memory::Buffer<float> compute_distances<float>(const graph::CSRGraph&, int, float, cudaStream_t);

}  // namespace cuda::algo::sssp
