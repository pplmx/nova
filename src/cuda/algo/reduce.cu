#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

#include "cuda/algo/reduce.h"
#include "cuda/device/reduce_kernels.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/device/error.h"

namespace cuda::algo {

    namespace {
        // Maximum number of blocks the reduction launches. The kernels stride over the
        // input, so this only bounds the partial-result count, not the input size.
        constexpr size_t MAX_REDUCE_BLOCKS = 1024;

        // Block partial results use memory from the stream-ordered pool, whose
        // allocations survive cudaDeviceReset() without being destroyed or reusing
        // caller-buffer addresses. Workspaces are recycled through a process-wide
        // per-device pool: one idle block is cached per device and extra blocks are
        // released asynchronously. This avoids both cross-reset pointer aliasing and
        // per-thread accumulation when short-lived threads call reductions. No CUDA
        // calls are made in static destruction; the cached block is process-lifetime
        // storage bounded by one MAX_REDUCE_BLOCKS * sizeof(T) block per device.
        struct ReduceWorkspace {
            void* data = nullptr;
            size_t bytes = 0;
            int device = -1;
        };

        class ReduceWorkspacePool {
        public:
            static auto instance() -> ReduceWorkspacePool& {
                static ReduceWorkspacePool pool;
                return pool;
            }

            auto acquire(size_t required, int device) -> ReduceWorkspace {
                ReduceWorkspace workspace {};
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (auto it = free_workspaces_.begin(); it != free_workspaces_.end(); ++it) {
                        if (it->device == device) {
                            workspace = *it;
                            free_workspaces_.erase(it);
                            break;
                        }
                    }
                }

                if (workspace.data != nullptr && workspace.bytes >= required) {
                    return workspace;
                }

                void* replacement = nullptr;
                const cudaError_t alloc_status = cudaMallocAsync(&replacement, required, nullptr);
                if (alloc_status != cudaSuccess) {
                    release(std::move(workspace));
                    CUDA_CHECK(alloc_status);
                }
                if (workspace.data != nullptr) {
                    const cudaError_t free_status = cudaFreeAsync(workspace.data, nullptr);
                    if (free_status != cudaSuccess) {
                        (void)cudaFreeAsync(replacement, nullptr);
                        release(std::move(workspace));
                        CUDA_CHECK(free_status);
                    }
                }
                return ReduceWorkspace {replacement, required, device};
            }

            void release(ReduceWorkspace workspace) {
                if (workspace.data == nullptr) {
                    return;
                }
                bool dispose = false;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    bool has_cached = false;
                    for (const auto& cached : free_workspaces_) {
                        if (cached.device == workspace.device) {
                            has_cached = true;
                            break;
                        }
                    }
                    if (!has_cached) {
                        free_workspaces_.push_back(workspace);
                    } else {
                        dispose = true;
                    }
                }
                if (dispose) {
                    const cudaError_t status = cudaFreeAsync(workspace.data, nullptr);
                    if (status != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                }
            }

        private:
            std::mutex mutex_;
            std::vector<ReduceWorkspace> free_workspaces_;
        };

        class PartialBufferLease {
        public:
            explicit PartialBufferLease(ReduceWorkspace workspace)
                : workspace_(workspace) {}

            PartialBufferLease(const PartialBufferLease&) = delete;
            auto operator=(const PartialBufferLease&) -> PartialBufferLease& = delete;
            PartialBufferLease(PartialBufferLease&&) = delete;
            auto operator=(PartialBufferLease&&) -> PartialBufferLease& = delete;

            ~PartialBufferLease() {
                if (workspace_.data != nullptr) {
                    // An exception interrupted the reduction; free the block in stream
                    // order instead of returning it to the shared pool.
                    const cudaError_t status = cudaFreeAsync(workspace_.data, nullptr);
                    if (status != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                }
            }

            template <typename T>
            auto data() const -> T* {
                return static_cast<T*>(workspace_.data);
            }

            void release() {
                ReduceWorkspacePool::instance().release(workspace_);
                workspace_ = {};
            }

        private:
            ReduceWorkspace workspace_;
        };

        template <typename T>
        auto acquire_partial_buffer(size_t count, int device) -> PartialBufferLease {
            return PartialBufferLease(ReduceWorkspacePool::instance().acquire(count * sizeof(T), device));
        }

        // Two-phase reduction: GPU produces block partials, CPU aggregates the result.
        template <typename T>
        T execute_reduce(const T* input, size_t size, bool optimized, cuda::device::ReduceOp op) {
            // Handle empty input - return identity value for the operation
            if (size == 0) {
                return T {};
            }

            constexpr size_t blockSize = cuda::device::REDUCE_BLOCK_SIZE;

            // The kernel strides over the input, so cap the grid to bound partials.
            const size_t blocksNeeded = (size + blockSize * 2 - 1) / (blockSize * 2);
            const size_t gridSize = std::min(MAX_REDUCE_BLOCKS, blocksNeeded);

            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));

            PartialBufferLease output_lease = acquire_partial_buffer<T>(gridSize, device);
            T* output = output_lease.data<T>();

            // Basic has predictable latency; optimized uses warp shuffles.
            if (optimized) {
                cuda::device::reduce_optimized_kernel<T><<<gridSize, blockSize>>>(input, output, size, op);
            } else {
                cuda::device::reduce_basic_kernel<T><<<gridSize, blockSize>>>(input, output, size, op);
            }
            CUDA_CHECK(cudaGetLastError());

            // Copy block partials to host for final aggregation.
            std::vector<T> h_output(gridSize);
            // The synchronous copy waits for the kernel, so no explicit device-wide
            // synchronize is needed; it also reports a runtime kernel failure.
            CUDA_CHECK(cudaMemcpy(h_output.data(), output, gridSize * sizeof(T), cudaMemcpyDeviceToHost));
            output_lease.release();

            // Final CPU-side aggregation.
            if (op == cuda::device::ReduceOp::SUM) {
                T result = 0;
                for (T val : h_output) {
                    result += val;
                }
                return result;
            } else if (op == cuda::device::ReduceOp::MAX) {
                // Seed with the first element to avoid identity-value issues.
                T result = h_output[0];
                for (size_t i = 1; i < h_output.size(); ++i) {
                    result = std::max(result, h_output[i]);
                }
                return result;
            } else {
                T result = h_output[0];
                for (size_t i = 1; i < h_output.size(); ++i) {
                    result = std::min(result, h_output[i]);
                }
                return result;
            }
        }
    }  // namespace

    // Basic sum reduction; use reduce_sum_optimized for hot paths.
    template <typename T>
    T reduce_sum(const T* input, size_t size) {
        return execute_reduce(input, size, false, cuda::device::ReduceOp::SUM);
    }

    // Optimized sum reduction using warp-level primitives.
    template <typename T>
    T reduce_sum_optimized(const T* input, size_t size) {
        return execute_reduce(input, size, true, cuda::device::ReduceOp::SUM);
    }

    // Maximum value reduction
    template <typename T>
    T reduce_max(const T* input, size_t size) {
        return execute_reduce(input, size, false, cuda::device::ReduceOp::MAX);
    }

    // Minimum value reduction
    template <typename T>
    T reduce_min(const T* input, size_t size) {
        return execute_reduce(input, size, false, cuda::device::ReduceOp::MIN);
    }

// Explicit template instantiation for supported types
#define REDUCE_ALGO_INSTANTIATE(T)                        \
    template T reduce_sum<T>(const T*, size_t);           \
    template T reduce_sum_optimized<T>(const T*, size_t); \
    template T reduce_max<T>(const T*, size_t);           \
    template T reduce_min<T>(const T*, size_t);

    REDUCE_ALGO_INSTANTIATE(int)
    REDUCE_ALGO_INSTANTIATE(float)
    REDUCE_ALGO_INSTANTIATE(double)
    REDUCE_ALGO_INSTANTIATE(unsigned int)

}  // namespace cuda::algo
