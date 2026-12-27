#include "cuda/graph/pagerank.h"

#include "cuda/device/error.h"
#include "cuda/memory/unique_ptr.h"

#include <cooperative_groups.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace cuda::graph {

    PageRankResult::PageRankResult()
        : num_vertices(0),
          ranks(nullptr),
          d_ranks(nullptr),
          iterations(0),
          final_delta(0.0f) {}

    PageRankResult::PageRankResult(int num_vertices)
        : num_vertices(num_vertices),
          ranks(nullptr),
          d_ranks(nullptr),
          iterations(0),
          final_delta(0.0f) {
        if (num_vertices < 0) {
            throw ::std::invalid_argument("PageRankResult: num_vertices must not be negative, got " + ::std::to_string(num_vertices));
        }
        // Free host array if cudaMalloc throws; the destructor will not run.
        try {
            ranks = new float[num_vertices];
            CUDA_CHECK(cudaMalloc(&d_ranks, num_vertices * sizeof(float)));
        } catch (...) {
            delete[] ranks;
            ranks = nullptr;
            d_ranks = nullptr;
            throw;
        }
    }

    PageRankResult::~PageRankResult() {
        clear();
    }

    PageRankResult::PageRankResult(PageRankResult&& other) noexcept
        : num_vertices(other.num_vertices),
          ranks(other.ranks),
          d_ranks(other.d_ranks),
          iterations(other.iterations),
          final_delta(other.final_delta) {
        other.num_vertices = 0;
        other.ranks = nullptr;
        other.d_ranks = nullptr;
        other.iterations = 0;
        other.final_delta = 0.0f;
    }

    PageRankResult& PageRankResult::operator=(PageRankResult&& other) noexcept {
        if (this != &other) {
            clear();
            num_vertices = other.num_vertices;
            ranks = other.ranks;
            d_ranks = other.d_ranks;
            iterations = other.iterations;
            final_delta = other.final_delta;
            other.num_vertices = 0;
            other.ranks = nullptr;
            other.d_ranks = nullptr;
            other.iterations = 0;
            other.final_delta = 0.0f;
        }
        return *this;
    }

    void PageRankResult::upload() {
        if (num_vertices <= 0 || ranks == nullptr || d_ranks == nullptr) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(d_ranks, ranks, num_vertices * sizeof(float), cudaMemcpyHostToDevice));
    }

    void PageRankResult::download() {
        if (num_vertices <= 0 || ranks == nullptr || d_ranks == nullptr) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(ranks, d_ranks, num_vertices * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void PageRankResult::clear() {
        delete[] ranks;
        if (d_ranks) {
            cudaFree(d_ranks);
            d_ranks = nullptr;
        }
        ranks = nullptr;
        // All result fields describe the buffers; reset them after releasing them.
        num_vertices = 0;
        iterations = 0;
        final_delta = 0.0f;
    }

    int PageRankResult::top_vertex() const {
        // Empty, cleared or moved-from results have no ranks to report.
        if (num_vertices <= 0 || ranks == nullptr) {
            return -1;
        }

        int best = 0;
        float best_rank = ranks[0];
        for (int v = 1; v < num_vertices; ++v) {
            if (ranks[v] > best_rank) {
                best_rank = ranks[v];
                best = v;
            }
        }
        return best;
    }

    ::std::vector<int> PageRankResult::top_k(int k) const {
        ::std::vector<::std::pair<float, int>> scored(num_vertices);
        for (int v = 0; v < num_vertices; ++v) {
            scored[v] = {ranks[v], v};
        }

        // Clamp k to [0, num_vertices] so the partial_sort range is valid.
        const int take = ::std::max(0, ::std::min(k, num_vertices));
        ::std::partial_sort(scored.begin(), scored.begin() + take, scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        ::std::vector<int> result;
        for (int i = 0; i < take; ++i) {
            result.push_back(scored[i].second);
        }
        return result;
    }

    size_t PageRankResult::memory_usage() const {
        size_t host_mem = num_vertices * sizeof(float);
        size_t device_mem = num_vertices * sizeof(float);
        return host_mem + device_mem;
    }

    namespace {

        constexpr int kPageRankBlockSize = 256;
        constexpr int kPageRankWarpSize = 32;
        constexpr int kPageRankWarpsPerBlock = kPageRankBlockSize / kPageRankWarpSize;

        // Push-based PageRank update, one warp per CSR row: edge (u -> v) adds
        // prev_ranks[u] / out_deg(u) to next_ranks[v]. Lanes cover one row's edges
        // coalesced, and high-degree rows still use all lanes.
        __global__ void pagerank_scatter_kernel(const int* row_offsets, const int* columns, const float* prev_ranks, float* next_ranks, int num_vertices) {
            const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kPageRankWarpSize;
            const int lane = threadIdx.x % kPageRankWarpSize;
            if (warp_id >= num_vertices) {
                return;
            }

            const int row_start = row_offsets[warp_id];
            const int row_end = row_offsets[warp_id + 1];
            const int degree = row_end - row_start;
            if (degree == 0) {
                return;  // dangling source distributes nothing
            }

            const float contribution = prev_ranks[warp_id] / static_cast<float>(degree);
            for (int e = row_start + lane; e < row_end; e += kPageRankWarpSize) {
                atomicAdd(&next_ranks[columns[e]], contribution);
            }
        }

        // Fold in teleport, apply damping, and set dangling vertices to min_rank.
        __global__ void pagerank_finalize_kernel(const int* row_offsets,
                                                 float* ranks,  // in: accumulated scatter sums; out: final ranks
                                                 float damping,
                                                 float min_rank,
                                                 float teleport,
                                                 int num_vertices) {
            int v = blockIdx.x * blockDim.x + threadIdx.x;
            if (v >= num_vertices) {
                return;
            }

            if (row_offsets[v + 1] == row_offsets[v]) {
                ranks[v] = min_rank;
                return;
            }
            ranks[v] = teleport + damping * ranks[v];
        }

        __device__ __forceinline__ float pagerank_warp_sum(float value) {
            for (int offset = kPageRankWarpSize / 2; offset > 0; offset >>= 1) {
                value += __shfl_down_sync(0xffffffffu, value, offset);
            }
            return value;
        }

        // Finalize and compute the L1 delta in one pass; each block folds its partial
        // sum into *delta with one atomic.
        __global__ void pagerank_finalize_delta_kernel(const int* row_offsets,
                                                       const float* prev_ranks,
                                                       float* ranks,  // in: accumulated scatter sums; out: final ranks
                                                       float damping,
                                                       float min_rank,
                                                       float teleport,
                                                       int num_vertices,
                                                       float* delta) {
            const int v = blockIdx.x * blockDim.x + threadIdx.x;
            float local_delta = 0.0f;
            if (v < num_vertices) {
                float next_rank;
                if (row_offsets[v + 1] == row_offsets[v]) {
                    next_rank = min_rank;
                } else {
                    next_rank = teleport + damping * ranks[v];
                }
                ranks[v] = next_rank;
                local_delta = fabsf(next_rank - prev_ranks[v]);
            }

            __shared__ float warp_sums[kPageRankWarpsPerBlock];
            const int lane = threadIdx.x % kPageRankWarpSize;
            const int warp = threadIdx.x / kPageRankWarpSize;
            local_delta = pagerank_warp_sum(local_delta);
            if (lane == 0) {
                warp_sums[warp] = local_delta;
            }
            __syncthreads();
            if (warp == 0) {
                float block_sum = lane < kPageRankWarpsPerBlock ? warp_sums[lane] : 0.0f;
                block_sum = pagerank_warp_sum(block_sum);
                if (lane == 0) {
                    atomicAdd(delta, block_sum);
                }
            }
        }

        // Folds a per-thread contribution into the block total; only thread 0's return
        // value is meaningful. All threads in the block must call it.
        __device__ __forceinline__ float pagerank_block_sum(float value, float* warp_sums) {
            const int lane = threadIdx.x % kPageRankWarpSize;
            const int warp = threadIdx.x / kPageRankWarpSize;
            value = pagerank_warp_sum(value);
            if (lane == 0) {
                warp_sums[warp] = value;
            }
            __syncthreads();
            if (warp != 0) {
                return 0.0f;
            }
            float block_sum = lane < kPageRankWarpsPerBlock ? warp_sums[lane] : 0.0f;
            return pagerank_warp_sum(block_sum);
        }

        // Runs the convergence loop in one cooperative launch, so the host wakes once.
        // Every block is resident (grid capped at occupancy) for grid.sync barriers, which
        // keeps the arithmetic identical to the multi-kernel path. Four delta slots rotate
        // ahead of use; finalize clears the old prev buffer for the next accumulation,
        // leaving two grid barriers per iteration.
        __global__ void pagerank_cooperative_kernel(const int* row_offsets,
                                                    const int* columns,
                                                    float* prev_ranks,
                                                    float* next_ranks,
                                                    float* out_ranks,
                                                    int num_vertices,
                                                    float damping,
                                                    float min_rank,
                                                    float teleport,
                                                    float tolerance,
                                                    int max_iterations,
                                                    float* delta_slots,
                                                    int* meta) {
            cooperative_groups::grid_group grid = cooperative_groups::this_grid();
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            const int thread_stride = gridDim.x * blockDim.x;
            const int lane = threadIdx.x % kPageRankWarpSize;
            const int global_warp = tid / kPageRankWarpSize;
            const int total_warps = thread_stride / kPageRankWarpSize;
            __shared__ float warp_sums[kPageRankWarpsPerBlock];

            float* prev = prev_ranks;
            float* next = next_ranks;
            float* latest = next;
            int last_iter = 0;

            for (int iter = 1; iter <= max_iterations; ++iter) {
                const int slot = (iter - 1) & 3;
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    delta_slots[(iter + 1) & 3] = 0.0f;
                }

                for (int u = global_warp; u < num_vertices; u += total_warps) {
                    const int row_start = row_offsets[u];
                    const int row_end = row_offsets[u + 1];
                    const int degree = row_end - row_start;
                    if (degree == 0) {
                        continue;
                    }
                    const float contribution = prev[u] / static_cast<float>(degree);
                    for (int e = row_start + lane; e < row_end; e += kPageRankWarpSize) {
                        atomicAdd(&next[columns[e]], contribution);
                    }
                }
                grid.sync();

                float local_delta = 0.0f;
                for (int v = tid; v < num_vertices; v += thread_stride) {
                    const float old_rank = prev[v];
                    float next_rank;
                    if (row_offsets[v + 1] == row_offsets[v]) {
                        next_rank = min_rank;
                    } else {
                        next_rank = teleport + damping * next[v];
                    }
                    next[v] = next_rank;
                    local_delta += fabsf(next_rank - old_rank);
                    prev[v] = 0.0f;
                }
                const float block_delta = pagerank_block_sum(local_delta, warp_sums);
                if (threadIdx.x == 0) {
                    atomicAdd(&delta_slots[slot], block_delta);
                }
                grid.sync();

                latest = next;
                last_iter = iter;
                if (delta_slots[slot] < tolerance || iter == max_iterations) {
                    break;
                }
                float* swap_buffer = prev;
                prev = next;
                next = swap_buffer;
            }

            if (tid == 0) {
                meta[0] = last_iter;
            }
            for (int v = tid; v < num_vertices; v += thread_stride) {
                out_ranks[v] = latest[v];
            }
        }

    }  // anonymous namespace

    void pagerank_iteration(const CSRGraph& graph, const float* prev_ranks, float* next_ranks, float damping, float min_rank, cudaStream_t stream) {
        const int n = graph.num_vertices;

        // Zero vertices: avoid a zero-sized grid and teleport division by n.
        if (n <= 0) {
            return;
        }

        // Row offsets encode out-degrees; graph device arrays must be uploaded.
        const int vertex_grid = (n + kPageRankBlockSize - 1) / kPageRankBlockSize;
        const int warp_grid = (n + kPageRankWarpsPerBlock - 1) / kPageRankWarpsPerBlock;

        const float teleport = (1.0f - damping) / static_cast<float>(n);

        CUDA_CHECK(cudaMemsetAsync(next_ranks, 0, static_cast<size_t>(n) * sizeof(float), stream));

        pagerank_scatter_kernel<<<warp_grid, kPageRankBlockSize, 0, stream>>>(graph.d_row_offsets, graph.d_columns, prev_ranks, next_ranks, n);
        CUDA_CHECK(cudaGetLastError());

        pagerank_finalize_kernel<<<vertex_grid, kPageRankBlockSize, 0, stream>>>(graph.d_row_offsets, next_ranks, damping, min_rank, teleport, n);
        CUDA_CHECK(cudaGetLastError());
    }

    float compute_pagerank_delta(const float* prev_ranks, const float* next_ranks, int num_vertices) {
        float delta = 0.0f;
        for (int v = 0; v < num_vertices; ++v) {
            delta += fabsf(next_ranks[v] - prev_ranks[v]);
        }
        return delta;
    }

    PageRankResult pagerank(const CSRGraph& graph, const PageRankOptions& options, cudaStream_t stream) {
        const int n = graph.num_vertices;

        // Zero vertices: the initial 1/n fill would divide by zero.
        if (n <= 0) {
            return PageRankResult(0);
        }

        // Fixed point requires damping in [0, 1): at 1 the walk never jumps, above 1
        // accumulated weights are negative; tolerance and max_iterations must be positive.
        if (!(options.damping >= 0.0f && options.damping < 1.0f)) {
            throw ::std::invalid_argument("pagerank: damping must be in [0, 1), got " + ::std::to_string(options.damping));
        }
        if (!(options.tolerance > 0.0f)) {
            throw ::std::invalid_argument("pagerank: tolerance must be positive, got " + ::std::to_string(options.tolerance));
        }
        if (options.max_iterations <= 0) {
            throw ::std::invalid_argument("pagerank: max_iterations must be positive, got " + ::std::to_string(options.max_iterations));
        }

        PageRankResult result(n);

        // Rank buffers, delta slots and iteration metadata, owned so a CUDA_CHECK throw
        // releases them.
        ::cuda::memory::unique_ptr<float> d_prev_owned(n);
        ::cuda::memory::unique_ptr<float> d_next_owned(n);
        ::cuda::memory::unique_ptr<float> d_delta_owned(4);
        ::cuda::memory::unique_ptr<int> d_meta_owned(1);
        float* d_prev = d_prev_owned.get();
        float* d_next = d_next_owned.get();
        float* d_delta = d_delta_owned.get();
        int* d_meta = d_meta_owned.get();

        ::std::fill(result.ranks, result.ranks + n, 1.0f / n);

        // Order prior stream work before the synchronous upload overwrites the device CSR.
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CSRGraph& non_const_graph = const_cast<CSRGraph&>(graph);
        non_const_graph.upload();

        CUDA_CHECK(cudaMemcpyAsync(d_prev, result.ranks, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));

        const int vertex_grid = (n + kPageRankBlockSize - 1) / kPageRankBlockSize;
        const int warp_grid = (n + kPageRankWarpsPerBlock - 1) / kPageRankWarpsPerBlock;
        const float teleport = (1.0f - options.damping) / static_cast<float>(n);

        bool solved_on_device = false;

        // Use a cooperative launch when supported, with the grid capped at occupancy so all
        // blocks are resident for grid.sync(); otherwise fall back to the multi-kernel path.
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        int cooperative_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cooperative_launch, cudaDevAttrCooperativeLaunch, device));
        if (cooperative_launch != 0) {
            int sm_count = 0;
            int blocks_per_sm = 0;
            CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, pagerank_cooperative_kernel, kPageRankBlockSize, 0));
            const int max_blocks = blocks_per_sm * sm_count;
            if (max_blocks > 0) {
                const int grid_blocks = ::std::min(max_blocks, ::std::max(1, warp_grid));

                const int* row_offsets_arg = graph.d_row_offsets;
                const int* columns_arg = graph.d_columns;
                float* prev_ranks_arg = d_prev;
                float* next_ranks_arg = d_next;
                float* out_ranks_arg = result.d_ranks;
                int num_vertices_arg = n;
                float damping_arg = options.damping;
                float min_rank_arg = options.min_rank;
                float teleport_arg = teleport;
                float tolerance_arg = options.tolerance;
                int max_iterations_arg = options.max_iterations;
                float* delta_arg = d_delta;
                int* meta_arg = d_meta;
                void* kernel_args[] = {&row_offsets_arg,
                                       &columns_arg,
                                       &prev_ranks_arg,
                                       &next_ranks_arg,
                                       &out_ranks_arg,
                                       &num_vertices_arg,
                                       &damping_arg,
                                       &min_rank_arg,
                                       &teleport_arg,
                                       &tolerance_arg,
                                       &max_iterations_arg,
                                       &delta_arg,
                                       &meta_arg};

                // The kernel clears subsequent accumulation buffers in finalize; clear the
                // initial buffer and delta slots here.
                CUDA_CHECK(cudaMemsetAsync(d_next, 0, static_cast<size_t>(n) * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_delta, 0, 4 * sizeof(float), stream));
                const cudaError_t status =
                    cudaLaunchCooperativeKernel(reinterpret_cast<void*>(pagerank_cooperative_kernel), dim3(grid_blocks), dim3(kPageRankBlockSize), kernel_args, 0, stream);
                if (status == cudaSuccess) {
                    int host_meta = 0;
                    float host_delta_slots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    CUDA_CHECK(cudaMemcpyAsync(&host_meta, d_meta, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(host_delta_slots, d_delta, 4 * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(result.ranks, result.d_ranks, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    result.iterations = host_meta;
                    result.final_delta = host_delta_slots[(host_meta - 1) & 3];
                    solved_on_device = true;
                } else if (status == cudaErrorCooperativeLaunchTooLarge || status == cudaErrorInvalidConfiguration || status == cudaErrorNotSupported) {
                    (void)cudaGetLastError();
                } else {
                    CUDA_CHECK(status);
                }
            }
        }

        if (!solved_on_device) {
            float* d_prev_temp = d_prev;
            float* d_next_temp = d_next;
            float* d_latest = d_next_temp;

            int iters_run = 0;
            float delta = 0.0f;

            while (iters_run < options.max_iterations) {
                CUDA_CHECK(cudaMemsetAsync(d_next_temp, 0, static_cast<size_t>(n) * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_delta, 0, sizeof(float), stream));

                pagerank_scatter_kernel<<<warp_grid, kPageRankBlockSize, 0, stream>>>(graph.d_row_offsets, graph.d_columns, d_prev_temp, d_next_temp, n);
                CUDA_CHECK(cudaGetLastError());

                pagerank_finalize_delta_kernel<<<vertex_grid, kPageRankBlockSize, 0, stream>>>(
                    graph.d_row_offsets, d_prev_temp, d_next_temp, options.damping, options.min_rank, teleport, n, d_delta);
                CUDA_CHECK(cudaGetLastError());

                float host_delta = 0.0f;
                CUDA_CHECK(cudaMemcpyAsync(&host_delta, d_delta, sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                delta = host_delta;
                result.final_delta = delta;
                iters_run++;
                d_latest = d_next_temp;

                if (delta < options.tolerance) {
                    break;
                }

                ::std::swap(d_prev_temp, d_next_temp);
            }

            result.iterations = iters_run;

            // Publish the final ranks to both result buffers once, after the loop.
            CUDA_CHECK(cudaMemcpyAsync(result.d_ranks, d_latest, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(result.ranks, result.d_ranks, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        return result;
    }

}  // namespace cuda::graph
