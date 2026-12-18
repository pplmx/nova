#pragma once

/**
 * @file reduce.h
 * @brief Multi-GPU all-reduce using ring algorithm
 *
 * Ring all-reduce: reduce-scatter then all-gather, 2N-2 steps with O(N) bandwidth per GPU.
 *
 * @warning send_data and recv_data must be device pointers. The single-device path copies
 * with cudaMemcpyDeviceToDevice and the multi-device path passes them to NCCL; host pointers
 * fault.
 *
 * @example
 * @code
 * // Each GPU has local data, after call all GPUs have the sum.
 * // send_data and recv_data are device allocations, not host vectors.
 * float* send_data = nullptr;   // cudaMalloc'd, count elements
 * float* recv_data = nullptr;   // cudaMalloc'd, count elements
 * DistributedReduce::all_reduce(
 *     send_data, recv_data, count, ReductionOp::Sum);
 * @endcode
 */

#include "common.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda::distributed {

    /**
     * @brief Multi-GPU ring all-reduce. Single-GPU fallback copies send_data to recv_data.
     */
    class DistributedReduce {
    public:
        /**
         * @brief All-reduce across all GPUs in the mesh
         *
         * @param send_data Input data on each GPU (device pointer)
         * @param recv_data Output buffer (device pointer; same on all GPUs after call)
         * @param count Number of elements
         * @param op Reduction operation to perform
         * @param dtype CUDA data type (default: CUDA_R_32F)
         *
         * @note send_data and recv_data can be the same pointer for in-place operation
         */
        static void all_reduce(const void* send_data, void* recv_data, size_t count, ReductionOp op, cudaDataType dtype = cudaDataType::CUDA_R_32F);

        /**
         * @brief Async all-reduce with explicit stream
         *
         * Async variant that returns immediately. The caller must ensure
         * proper synchronization before accessing recv_data.
         *
         * @param send_data Input data on each GPU (device pointer)
         * @param recv_data Output buffer (device pointer)
         * @param count Number of elements
         * @param op Reduction operation
         * @param stream Base CUDA stream (operations use device-specific streams)
         * @param dtype CUDA data type
         */
        static void all_reduce_async(const void* send_data, void* recv_data, size_t count, ReductionOp op, cudaStream_t stream, cudaDataType dtype = cudaDataType::CUDA_R_32F);

        /**
         * @brief Check if multi-GPU operation is needed
         * @return true if device count > 1
         */
        static bool needs_multi_gpu();
    };

}  // namespace cuda::distributed
