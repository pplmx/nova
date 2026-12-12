#include <algorithm>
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

        // Per-thread scratch for the block partial results.
        //
        // Allocating this buffer on every call was the dominant cost of a reduction:
        // cudaMalloc + cudaFree of the (typically 8 KiB) buffer measured 25-100 ms on
        // this project's A100 while the reduction kernel itself is about 10 us. The
        // buffer is therefore reused across calls.
        //
        // The workspace is deliberately never freed from a thread-exit destructor:
        // running a CUDA call during teardown after the context is gone is a known
        // failure mode in this tree. The leak is bounded by MAX_REDUCE_BLOCKS * sizeof(T)
        // per call site thread (8 KiB for double), and a context reset is handled by
        // re-allocating below rather than reusing a dead pointer.
        struct ReduceWorkspace {
            void* data = nullptr;
            size_t bytes = 0;
            int device = -1;
        };

        thread_local ReduceWorkspace reduce_workspace;

        template <typename T>
        auto acquire_partial_buffer(size_t count, int device) -> T* {
            const size_t required = count * sizeof(T);
            ReduceWorkspace& workspace = reduce_workspace;

            if (workspace.data != nullptr && workspace.bytes >= required && workspace.device == device) {
                // A cached pointer from a context that has since been reset still answers
                // cudaPointerGetAttributes(), but with type unregistered and device -2.
                // Validating costs ~0.1 us and turns the otherwise dangling workspace into
                // a fresh allocation. Tests here call cudaDeviceReset() between fixtures.
                cudaPointerAttributes attributes {};
                if (cudaPointerGetAttributes(&attributes, workspace.data) == cudaSuccess && attributes.type == cudaMemoryTypeDevice && attributes.device == device) {
                    return static_cast<T*>(workspace.data);
                }
                workspace.data = nullptr;
                workspace.bytes = 0;
                workspace.device = -1;
            }

            void* replacement = nullptr;
            CUDA_CHECK(cudaMalloc(&replacement, required));
            if (workspace.data != nullptr) {
                // Same live context, the cached block is merely too small: release it now
                // that its replacement exists. A block owned by a different device/context
                // was cleared above and cannot be freed from here.
                (void)cudaFree(workspace.data);
            }
            workspace.data = replacement;
            workspace.bytes = required;
            workspace.device = device;
            return static_cast<T*>(replacement);
        }

        // Internal reduce implementation - handles kernel launch and result aggregation
        // Two-phase reduction: GPU reduces to block-level results, CPU aggregates final result
        template <typename T>
        T execute_reduce(const T* input, size_t size, bool optimized, cuda::device::ReduceOp op) {
            // Handle empty input - return identity value for the operation
            if (size == 0) {
                return T {};
            }

            // Each block processes 2*blockSize elements (two-pass loading)
            constexpr size_t blockSize = cuda::device::REDUCE_BLOCK_SIZE;

            // The kernel strides over the input, so the grid can be capped. Without the
            // cap a 16M-element input launched 32768 blocks and allocated a 128 KiB
            // partial buffer, which made the per-call allocation even more expensive.
            const size_t blocksNeeded = (size + blockSize * 2 - 1) / (blockSize * 2);
            const size_t gridSize = std::min(MAX_REDUCE_BLOCKS, blocksNeeded);

            int device = 0;
            CUDA_CHECK(cudaGetDevice(&device));

            // Reused per-thread scratch buffer for the block-level results.
            T* output = acquire_partial_buffer<T>(gridSize, device);

            // Launch chosen kernel variant
            // Basic: simpler, more predictable latency
            // Optimized: warp shuffle reduction, ~30% faster
            if (optimized) {
                cuda::device::reduce_optimized_kernel<T><<<gridSize, blockSize>>>(input, output, size, op);
            } else {
                cuda::device::reduce_basic_kernel<T><<<gridSize, blockSize>>>(input, output, size, op);
            }
            CUDA_CHECK(cudaGetLastError());

            // Copy block results to host for final aggregation
            // Grid size is typically small (<1000), so host-side reduction is fast
            std::vector<T> h_output(gridSize);
            // The synchronous copy waits for the kernel, so no explicit device-wide
            // synchronize is needed; it also reports a runtime kernel failure.
            CUDA_CHECK(cudaMemcpy(h_output.data(), output, gridSize * sizeof(T), cudaMemcpyDeviceToHost));

            // Final CPU-side aggregation
            // For large arrays, this is negligible compared to GPU time
            if (op == cuda::device::ReduceOp::SUM) {
                T result = 0;
                for (T val : h_output) {
                    result += val;
                }
                return result;
            } else if (op == cuda::device::ReduceOp::MAX) {
                // Initialize with first element to avoid identity value issues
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

    // Public API: basic sum reduction
    // Suitable for most use cases; optimized variant available for hot paths
    template <typename T>
    T reduce_sum(const T* input, size_t size) {
        return execute_reduce(input, size, false, cuda::device::ReduceOp::SUM);
    }

    // Optimized sum reduction using warp-level primitives
    // Recommended for large reductions in performance-critical code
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
