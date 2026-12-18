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

        // Per-thread scratch for block partial results, reused across calls to avoid
        // per-call cudaMalloc/cudaFree. Intentionally never freed at thread exit:
        // CUDA calls during teardown are unsafe. Context resets are handled by
        // revalidating the cached pointer below.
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
                // Revalidate the cached pointer; a context reset leaves it unregistered.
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
                // Release the old block only in the same live context, once its
                // replacement exists.
                (void)cudaFree(workspace.data);
            }
            workspace.data = replacement;
            workspace.bytes = required;
            workspace.device = device;
            return static_cast<T*>(replacement);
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

            T* output = acquire_partial_buffer<T>(gridSize, device);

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
