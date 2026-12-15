#include "cuda/graph/bfs.h"
#include <stdexcept>
#include <string>

#include "cuda/device/error.h"
#include "cuda/memory/unique_ptr.h"

#include <cooperative_groups.h>

#include <algorithm>
#include <climits>
#include <queue>
#include <utility>

namespace cuda::graph {

    namespace {

        // Shared by BFSResult::init_source and bfs(): both must reject an empty result or a
        // source outside [0, num_vertices) with the same errors. bfs() does not call
        // init_source() because the traversal overwrites the host arrays from the device.
        void validate_bfs_source(int num_vertices, const int* distances, const bool* visited, int source) {
            // A moved-from, cleared or empty result owns no buffers: the fills below
            // would be no-ops over zero elements, but distances[source] and
            // visited[source] then write through null — measured "dumped core".
            if (num_vertices <= 0 || distances == nullptr || visited == nullptr) {
                throw ::std::invalid_argument("BFSResult::init_source: the result holds no vertices");
            }
            // source indexes both arrays directly, so an out-of-range vertex would write
            // past them.
            if (source < 0 || source >= num_vertices) {
                throw ::std::invalid_argument("BFSResult::init_source: source " + ::std::to_string(source) + " is outside [0, " + ::std::to_string(num_vertices) + ")");
            }
        }

    }  // anonymous namespace

    BFSResult::BFSResult()
        : num_vertices(0),
          distances(nullptr),
          d_distances(nullptr),
          visited(nullptr),
          d_visited(nullptr),
          visited_count(0),
          max_distance(0) {}

    BFSResult::BFSResult(int num_vertices)
        : num_vertices(num_vertices),
          distances(nullptr),
          d_distances(nullptr),
          visited(nullptr),
          d_visited(nullptr),
          visited_count(0),
          max_distance(0) {
        // A throwing constructor does not run its own destructor, so anything acquired before the
        // throw is lost. Both CUDA_CHECKs can fail — a large graph exhausting device memory is the
        // ordinary way — and they sat after both host allocations.
        distances = new int[num_vertices];
        try {
            visited = new bool[num_vertices];
            CUDA_CHECK(cudaMalloc(&d_distances, num_vertices * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_visited, num_vertices * sizeof(bool)));
        } catch (...) {
            clear();
            throw;
        }
    }

    BFSResult::~BFSResult() {
        clear();
    }

    BFSResult::BFSResult(BFSResult&& other) noexcept
        : num_vertices(other.num_vertices),
          distances(other.distances),
          d_distances(other.d_distances),
          visited(other.visited),
          d_visited(other.d_visited),
          visited_count(other.visited_count),
          max_distance(other.max_distance) {
        other.num_vertices = 0;
        other.distances = nullptr;
        other.d_distances = nullptr;
        other.visited = nullptr;
        other.d_visited = nullptr;
        other.visited_count = 0;
        other.max_distance = 0;
    }

    BFSResult& BFSResult::operator=(BFSResult&& other) noexcept {
        if (this != &other) {
            clear();
            num_vertices = other.num_vertices;
            distances = other.distances;
            d_distances = other.d_distances;
            visited = other.visited;
            d_visited = other.d_visited;
            visited_count = other.visited_count;
            max_distance = other.max_distance;
            other.num_vertices = 0;
            other.distances = nullptr;
            other.d_distances = nullptr;
            other.visited = nullptr;
            other.d_visited = nullptr;
            other.visited_count = 0;
            other.max_distance = 0;
        }
        return *this;
    }

    void BFSResult::init_source(int source) {
        validate_bfs_source(num_vertices, distances, visited, source);

        ::std::fill(distances, distances + num_vertices, -1);
        ::std::fill(visited, visited + num_vertices, false);
        distances[source] = 0;
        visited[source] = true;
    }

    void BFSResult::upload() {
        CUDA_CHECK(cudaMemcpy(d_distances, distances, num_vertices * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_visited, visited, num_vertices * sizeof(bool), cudaMemcpyHostToDevice));
    }

    void BFSResult::download() {
        CUDA_CHECK(cudaMemcpy(distances, d_distances, num_vertices * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(visited, d_visited, num_vertices * sizeof(bool), cudaMemcpyDeviceToHost));
    }

    void BFSResult::clear() {
        delete[] distances;
        delete[] visited;
        if (d_distances) {
            cudaFree(d_distances);
            d_distances = nullptr;
        }
        if (d_visited) {
            cudaFree(d_visited);
            d_visited = nullptr;
        }
        distances = nullptr;
        visited = nullptr;
        // The counts describe the buffers. Leaving them set after the buffers are
        // released made a later upload()/download() copy num_vertices elements
        // through null pointers, and memory_usage() report memory that is gone.
        num_vertices = 0;
        visited_count = 0;
    }

    size_t BFSResult::memory_usage() const {
        size_t host_mem = num_vertices * (sizeof(int) + sizeof(bool));
        size_t device_mem = num_vertices * (sizeof(int) + sizeof(bool));
        return host_mem + device_mem;
    }

    namespace {

        namespace cg = cooperative_groups;

        constexpr int kBfsBlockSize = 256;
        constexpr int kBfsMaxGridBlocks = 65535;
        constexpr int kBfsWarpsPerBlock = kBfsBlockSize / 32;
        // Per-block staging buffer for frontier appends. One global atomic per block (plus one
        // per overflowed entry) replaces one atomic per discovered vertex, which was the single
        // hottest serialization point of the traversal on large graphs.
        constexpr int kBfsSharedFrontierCapacity = 512;

        // Reduces per-thread visited/max-distance counters within a block and folds the block's
        // totals into stats[0] (visited_count) and stats[1] (max_distance). All threads of the
        // block must call it; warp shuffles require the full block to be converged.
        __device__ __forceinline__ void publish_block_stats(int local_count, int local_max, int* warp_count, int* warp_max, int* stats) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_count += __shfl_down_sync(0xffffffffu, local_count, offset);
                const int shifted_max = __shfl_down_sync(0xffffffffu, local_max, offset);
                local_max = shifted_max > local_max ? shifted_max : local_max;
            }
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            if (lane == 0) {
                warp_count[warp] = local_count;
                warp_max[warp] = local_max;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int total_count = 0;
                int maximum = 0;
                for (int w = 0; w < kBfsWarpsPerBlock; ++w) {
                    total_count += warp_count[w];
                    maximum = warp_max[w] > maximum ? warp_max[w] : maximum;
                }
                if (total_count > 0) {
                    atomicAdd(&stats[0], total_count);
                }
                if (maximum > 0) {
                    atomicMax(&stats[1], maximum);
                }
            }
        }

        // Fallback initialiser for devices that cannot launch a cooperative kernel: fills both
        // device arrays, seeds the level-zero frontier and clears the stats accumulators.
        __global__ void bfs_init_kernel(int* distances, bool* visited, int* frontier, int* stats, int source, int num_vertices) {
            const int stride = gridDim.x * blockDim.x;
            for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < num_vertices; v += stride) {
                const bool is_source = v == source;
                distances[v] = is_source ? 0 : -1;
                visited[v] = is_source;
            }
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                frontier[0] = source;
                stats[0] = 0;
                stats[1] = 0;
            }
        }

        // Expands one BFS level for the fallback path. atomicCAS on the distance slot is the
        // single discovery point: a vertex is claimed by exactly one thread no matter how many
        // frontier vertices point at it, so its distance, its visited flag and its next-frontier
        // slot are written exactly once.
        __global__ void bfs_expand_kernel(const int* row_offsets,
                                          const int* columns,
                                          int* distances,
                                          bool* visited,
                                          const int* frontier,
                                          int frontier_size,
                                          int* next_frontier,
                                          int* next_frontier_size,
                                          int next_level) {
            const int stride = gridDim.x * blockDim.x;
            for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < frontier_size; index += stride) {
                const int vertex = frontier[index];
                const int start = row_offsets[vertex];
                const int end = row_offsets[vertex + 1];
                for (int edge = start; edge < end; ++edge) {
                    const int neighbor = columns[edge];
                    if (atomicCAS(&distances[neighbor], -1, next_level) == -1) {
                        visited[neighbor] = true;
                        const int slot = atomicAdd(next_frontier_size, 1);
                        next_frontier[slot] = neighbor;
                    }
                }
            }
        }

        // Fallback statistics pass for the fallback path, once the traversal has completed.
        __global__ void bfs_stats_kernel(const int* distances, int* stats, int num_vertices) {
            __shared__ int warp_count[kBfsWarpsPerBlock];
            __shared__ int warp_max[kBfsWarpsPerBlock];
            int local_count = 0;
            int local_max = 0;
            const int stride = gridDim.x * blockDim.x;
            for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < num_vertices; v += stride) {
                const int distance = distances[v];
                if (distance >= 0) {
                    ++local_count;
                    if (distance > local_max) {
                        local_max = distance;
                    }
                }
            }
            publish_block_stats(local_count, local_max, warp_count, warp_max, stats);
        }

        // Runs the whole level-synchronous traversal in one cooperative launch. a grid-wide
        // barrier replaces one host round trip per level, which dominated low-diameter graphs.
        //
        // Double-buffered frontier and counts: each level resets the count it is about to fill
        // one iteration ahead and publishes that zero through the barrier before any block
        // appends to it. Rotating through three count buffers means a fast block resetting the
        // next level's count never races with a slow block still reading the previous level's
        // count, which keeps the traversal at one grid barrier per level.
        __global__ void bfs_cooperative_kernel(const int* row_offsets,
                                               const int* columns,
                                               int* distances,
                                               bool* visited,
                                               int* stats,
                                               int* frontier_a,
                                               int* frontier_b,
                                               int* count_a,
                                               int* count_b,
                                               int* count_c,
                                               int source,
                                               int num_vertices) {
            cg::grid_group grid = cg::this_grid();
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int stride = gridDim.x * blockDim.x;

            __shared__ int shared_frontier[kBfsSharedFrontierCapacity];
            __shared__ int shared_frontier_count;
            __shared__ int shared_frontier_base;
            __shared__ int warp_count[kBfsWarpsPerBlock];
            __shared__ int warp_max[kBfsWarpsPerBlock];

            for (int v = tid; v < num_vertices; v += stride) {
                const bool is_source = v == source;
                distances[v] = is_source ? 0 : -1;
                visited[v] = is_source;
            }
            if (tid == 0) {
                frontier_a[0] = source;
                stats[0] = 0;
                stats[1] = 0;
                count_a[0] = 0;
                count_b[0] = 0;
                count_c[0] = 0;
            }
            grid.sync();

            int* current_frontier = frontier_a;
            int* next_frontier = frontier_b;
            int* next_count = count_a;
            int* reset_count = count_b;
            int* spare_count = count_c;
            int frontier_size = 1;
            int next_level = 1;
            while (frontier_size > 0) {
                if (tid == 0) {
                    reset_count[0] = 0;
                }
                if (threadIdx.x == 0) {
                    shared_frontier_count = 0;
                    shared_frontier_base = 0;
                }
                __syncthreads();

                for (int index = tid; index < frontier_size; index += stride) {
                    const int vertex = current_frontier[index];
                    const int start = row_offsets[vertex];
                    const int end = row_offsets[vertex + 1];
                    for (int edge = start; edge < end; ++edge) {
                        const int neighbor = columns[edge];
                        if (atomicCAS(&distances[neighbor], -1, next_level) == -1) {
                            visited[neighbor] = true;
                            const int slot = atomicAdd(&shared_frontier_count, 1);
                            if (slot < kBfsSharedFrontierCapacity) {
                                shared_frontier[slot] = neighbor;
                            } else {
                                // A single block discovering more than the staging capacity
                                // (a very high-degree vertex) appends directly; the global
                                // counter still hands out disjoint slots either way.
                                const int global_slot = atomicAdd(next_count, 1);
                                next_frontier[global_slot] = neighbor;
                            }
                        }
                    }
                }
                __syncthreads();
                const int stored = shared_frontier_count < kBfsSharedFrontierCapacity ? shared_frontier_count : kBfsSharedFrontierCapacity;
                if (threadIdx.x == 0 && stored > 0) {
                    shared_frontier_base = atomicAdd(next_count, stored);
                }
                __syncthreads();
                for (int i = threadIdx.x; i < stored; i += blockDim.x) {
                    next_frontier[shared_frontier_base + i] = shared_frontier[i];
                }
                grid.sync();

                frontier_size = next_count[0];
                int* tmp = current_frontier;
                current_frontier = next_frontier;
                next_frontier = tmp;
                int* rotated = next_count;
                next_count = reset_count;
                reset_count = spare_count;
                spare_count = rotated;
                ++next_level;
            }

            // The final grid barrier guarantees every distance write is visible; each block
            // folds its chunk into the two accumulators, which the initial barrier zeroed.
            int local_count = 0;
            int local_max = 0;
            for (int v = tid; v < num_vertices; v += stride) {
                const int distance = distances[v];
                if (distance >= 0) {
                    ++local_count;
                    if (distance > local_max) {
                        local_max = distance;
                    }
                }
            }
            publish_block_stats(local_count, local_max, warp_count, warp_max, stats);
        }

        struct CooperativeLaunchInfo {
            bool supported;
            int max_blocks;
        };

        // Queries the device once per host thread and device. The occupancy query and attribute
        // reads are cheap but not free, and the benchmark calls bfs() thousands of times on one
        // device; caching keeps the cooperative decision out of the measured path.
        CooperativeLaunchInfo cooperative_launch_info() {
            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));
            thread_local int cached_device = -1;
            thread_local bool cached_supported = false;
            thread_local int cached_max_blocks = 0;
            if (cached_device != device) {
                int cooperative = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
                int max_blocks = 0;
                if (cooperative != 0) {
                    int multiprocessors = 0;
                    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
                    int blocks_per_multiprocessor = 0;
                    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_multiprocessor, bfs_cooperative_kernel, kBfsBlockSize, 0));
                    if (blocks_per_multiprocessor > 0 && multiprocessors > 0) {
                        max_blocks = blocks_per_multiprocessor * multiprocessors;
                    }
                }
                cached_device = device;
                cached_supported = max_blocks > 0;
                cached_max_blocks = max_blocks;
            }
            return {cached_supported, cached_max_blocks};
        }

    }  // anonymous namespace

    BFSResult bfs(const CSRGraph& graph, int source, cudaStream_t stream) {
        BFSResult result(graph.num_vertices);
        validate_bfs_source(result.num_vertices, result.distances, result.visited, source);

        CSRGraph& non_const_graph = const_cast<CSRGraph&>(graph);
        // The graph owns its device arrays once uploaded; re-copying the CSR every call costs
        // more than the traversal itself on the benchmark shapes. The header contract only
        // promises an upload when the graph has not been uploaded yet.
        if (non_const_graph.d_row_offsets == nullptr) {
            non_const_graph.upload();
        }

        const int n = graph.num_vertices;

        // Compact frontier double buffer, three single-int frontier counts and a two-int result
        // statistics buffer. The cooperative kernel rotates three count buffers one level ahead;
        // the fallback resets its single next count between host-synchronised levels. Owned by
        // unique_ptr so any CUDA_CHECK failure between allocation and return releases every
        // working buffer.
        ::cuda::memory::unique_ptr<int> d_frontier_owned(n);
        ::cuda::memory::unique_ptr<int> d_next_frontier_owned(n);
        ::cuda::memory::unique_ptr<int> d_frontier_size_owned(1);
        ::cuda::memory::unique_ptr<int> d_next_frontier_size_owned(1);
        ::cuda::memory::unique_ptr<int> d_spare_count_owned(1);
        ::cuda::memory::unique_ptr<int> d_stats_owned(2);
        int* d_frontier = d_frontier_owned.get();
        int* d_next_frontier = d_next_frontier_owned.get();
        int* d_frontier_size = d_frontier_size_owned.get();
        int* d_next_frontier_size = d_next_frontier_size_owned.get();
        int* d_spare_count = d_spare_count_owned.get();
        int* d_stats = d_stats_owned.get();

        int host_stats[2] = {0, 0};
        const CooperativeLaunchInfo cooperative = cooperative_launch_info();
        if (cooperative.supported) {
            const int grid_size = ::std::min(cooperative.max_blocks, ::std::max(1, (n + kBfsBlockSize - 1) / kBfsBlockSize));
            const int* row_offsets = graph.d_row_offsets;
            const int* columns = graph.d_columns;
            int* distances = result.d_distances;
            bool* visited = result.d_visited;
            int* stats = d_stats;
            int* frontier_a = d_frontier;
            int* frontier_b = d_next_frontier;
            int* count_a = d_frontier_size;
            int* count_b = d_next_frontier_size;
            int* count_c = d_spare_count;
            int source_vertex = source;
            int num_vertices = n;
            void* kernel_args[] = {&row_offsets, &columns, &distances, &visited, &stats, &frontier_a, &frontier_b, &count_a, &count_b, &count_c, &source_vertex, &num_vertices};
            CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(bfs_cooperative_kernel), dim3(grid_size), dim3(kBfsBlockSize), kernel_args, 0, stream));
            if (stream) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            CUDA_CHECK(cudaMemcpy(host_stats, d_stats, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        } else {
            const int init_grid_size = ::std::min(kBfsMaxGridBlocks, ::std::max(1, (n + kBfsBlockSize - 1) / kBfsBlockSize));
            bfs_init_kernel<<<init_grid_size, kBfsBlockSize, 0, stream>>>(result.d_distances, result.d_visited, d_frontier, d_stats, source, n);
            CUDA_CHECK(cudaGetLastError());

            int* current_frontier = d_frontier;
            int* next_frontier = d_next_frontier;
            int frontier_size = 1;
            int next_level = 1;
            while (frontier_size > 0) {
                CUDA_CHECK(cudaMemsetAsync(d_next_frontier_size, 0, sizeof(int), stream));
                const int grid_size = ::std::min(kBfsMaxGridBlocks, ::std::max(1, (frontier_size + kBfsBlockSize - 1) / kBfsBlockSize));
                bfs_expand_kernel<<<grid_size, kBfsBlockSize, 0, stream>>>(
                    graph.d_row_offsets, graph.d_columns, result.d_distances, result.d_visited, current_frontier, frontier_size, next_frontier, d_next_frontier_size, next_level);
                CUDA_CHECK(cudaGetLastError());

                int next_frontier_size = 0;
                CUDA_CHECK(cudaMemcpyAsync(&next_frontier_size, d_next_frontier_size, sizeof(int), cudaMemcpyDeviceToHost, stream));
                if (stream) {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    CUDA_CHECK(cudaDeviceSynchronize());
                }

                ::std::swap(current_frontier, next_frontier);
                frontier_size = next_frontier_size;
                ++next_level;
            }

            const int stats_grid_size = ::std::min(kBfsMaxGridBlocks, ::std::max(1, (n + kBfsBlockSize - 1) / kBfsBlockSize));
            bfs_stats_kernel<<<stats_grid_size, kBfsBlockSize, 0, stream>>>(result.d_distances, d_stats, n);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(host_stats, d_stats, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
            if (stream) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                CUDA_CHECK(cudaDeviceSynchronize());
            }
        }

        result.download();

        result.visited_count = host_stats[0];
        result.max_distance = host_stats[1];

        // The working buffers are released by their destructors.
        return result;
    }

    void bfs_async(const CSRGraph& graph, BFSResult& result, int source, cudaStream_t stream) {
        result = bfs(graph, source, stream);
    }

    // See the declaration in bfs.h: this counts distance-zero vertices, which for a completed
    // single-source BFS is just the source. It does not and cannot count connected components.
    int count_reachable_components(const BFSResult& result) {
        int components = 0;
        for (int v = 0; v < result.num_vertices; ++v) {
            if (result.distances[v] == 0) {
                components++;
            }
        }
        return components;
    }

}  // namespace cuda::graph
