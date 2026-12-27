#pragma once

#include "cuda/graph/csr_graph.h"

#include <stdexcept>
#include <string>

namespace cuda::graph {

    struct BFSResult {
        int num_vertices;
        int* distances;
        int* d_distances;
        bool* visited;
        bool* d_visited;
        int visited_count;
        int max_distance;

        BFSResult();
        explicit BFSResult(int num_vertices);
        ~BFSResult();

        // Owns raw host+device pointers: move-only (a shallow copy would leave
        // two objects freeing the same memory).
        BFSResult(const BFSResult&) = delete;
        BFSResult& operator=(const BFSResult&) = delete;
        BFSResult(BFSResult&& other) noexcept;
        BFSResult& operator=(BFSResult&& other) noexcept;

        void init_source(int source);
        void upload();
        void download();
        void clear();

        /**
         * @brief Distance from the BFS source to vertex v, or -1 when unreachable
         *
         * @throws std::out_of_range if distances is null or v is outside [0, num_vertices)
         */
        int distance_to(int v) const {
            if (distances == nullptr) {
                throw ::std::out_of_range("BFSResult::distance_to: the result holds no vertices");
            }
            if (v < 0 || v >= num_vertices) {
                throw ::std::out_of_range("BFSResult::distance_to: vertex " + ::std::to_string(v) + " is outside [0, " + ::std::to_string(num_vertices) + ")");
            }
            return distances[v];
        }

        /**
         * @brief Whether vertex v was reached by the BFS
         *
         * @throws std::out_of_range if distances is null or v is outside [0, num_vertices)
         */
        bool is_reachable(int v) const { return distance_to(v) >= 0; }

        size_t memory_usage() const;
    };

    /**
     * @brief Traverse the graph from @p source
     *
     * Returns when the result is complete and its HOST arrays are populated: the final
     * cudaMemcpy is followed by download(). Passing a @p stream moves the device work onto
     * that stream, but the function still synchronises before returning, so the returned
     * object is always ready to read.
     *
     * @param graph Graph to traverse; uploaded when its device arrays are not allocated yet.
     *              Call graph.upload() again after changing its host arrays.
     * @param source Vertex to start from; must be in [0, num_vertices)
     * @param stream Stream for the device work; work is completed before returning
     */
    BFSResult bfs(const CSRGraph& graph, int source, cudaStream_t stream = nullptr);

}  // namespace cuda::graph
