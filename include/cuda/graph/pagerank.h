#pragma once

#include "cuda/graph/csr_graph.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace cuda::graph {

    struct PageRankResult {
        int num_vertices;
        float* ranks;
        float* d_ranks;
        int iterations;
        float final_delta;

        PageRankResult();
        explicit PageRankResult(int num_vertices);
        ~PageRankResult();

        // Owns raw host+device pointers: move-only (a shallow copy would leave
        // two objects freeing the same memory).
        PageRankResult(const PageRankResult&) = delete;
        PageRankResult& operator=(const PageRankResult&) = delete;
        PageRankResult(PageRankResult&& other) noexcept;
        PageRankResult& operator=(PageRankResult&& other) noexcept;

        void upload();
        void download();
        void clear();

        /**
         * @brief PageRank score of vertex v
         *
         * @throws std::out_of_range if v is outside [0, num_vertices), or if ranks is null
         */
        float rank_at(int v) const {
            if (ranks == nullptr) {
                throw ::std::out_of_range("PageRankResult::rank_at: the result holds no ranks");
            }
            if (v < 0 || v >= num_vertices) {
                throw ::std::out_of_range("PageRankResult::rank_at: vertex " + ::std::to_string(v) + " is outside [0, " + ::std::to_string(num_vertices) + ")");
            }
            return ranks[v];
        }

        /**
         * @brief Index of the highest-ranked vertex
         * @return The vertex index, or -1 when the result holds no vertices
         *         (default-constructed, cleared, or moved-from)
         */
        int top_vertex() const;
        std::vector<int> top_k(int k) const;

        size_t memory_usage() const;
    };

    /**
     * @brief PageRank options
     *
     * @warning Uses sink-collapsing dangling semantics: a vertex with out-degree 0 keeps
     *          no rank, is reset to @ref min_rank, and its rank is discarded rather than
     *          redistributed, so ranks need not sum to 1. Add a self-loop to dangling
     *          vertices or normalise the result if mass conservation is required.
     */
    struct PageRankOptions {
        float damping = 0.85f;
        float tolerance = 1e-6f;
        int max_iterations = 50;
        /// Value a dangling vertex's rank is reset to instead of accumulating.
        float min_rank = 0.0f;
    };

    PageRankResult pagerank(const CSRGraph& graph, const PageRankOptions& options = PageRankOptions {}, cudaStream_t stream = nullptr);

    /**
     * @brief One PageRank update step
     *
     * Push-based: each edge u -> v adds prev_ranks[u] / out_degree(u) to next_ranks[v], then
     * the teleport term is folded in and the damping applied. A vertex with out-degree 0 is
     * assigned @p min_rank, which is the sink-collapsing behaviour described on
     * PageRankOptions.
     *
     * @warning Reads the graph's device arrays, so upload() must have been called. A
     *          zero-vertex graph returns without doing anything.
     */
    void pagerank_iteration(const CSRGraph& graph, const float* prev_ranks, float* next_ranks, float damping, float min_rank, cudaStream_t stream = nullptr);

    /**
     * @brief Sum of |next - prev| over every vertex
     *
     * The L1 difference the iteration loop compares against options.tolerance. Both arrays
     * are host arrays of @p num_vertices elements.
     */
    float compute_pagerank_delta(const float* prev_ranks, const float* next_ranks, int num_vertices);

}  // namespace cuda::graph
