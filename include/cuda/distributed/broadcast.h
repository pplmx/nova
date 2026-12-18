#pragma once

/**
 * @file broadcast.h
 * @brief Multi-GPU broadcast operation
 *
 * Broadcasts data from a root GPU to all other GPUs in the mesh.
 * Each non-root GPU receives a copy of the root's data.
 *
 * @warning data must be a device pointer. With more than one device the pointer goes to
 * NCCL, which does not dereference host memory; the single-device path is a no-op.
 *
 * @example
 * @code
 * // Broadcast from GPU 0 to all other GPUs. data is a device allocation.
 * float* data = nullptr;   // cudaMalloc'd, count elements on every rank
 * DistributedBroadcast::broadcast(data, count, root=0);
 * @endcode
 */

#include "common.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda::distributed {

    /**
     * @brief Broadcasts data from a root GPU to all other GPUs via P2P peer copy.
     * Single-GPU is a no-op; non-root GPUs still must call it, and their data is ignored.
     */
    class DistributedBroadcast {
    public:
        /**
         * @brief Broadcast data from root GPU to all other GPUs
         *
         * @param data Data buffer (source on root, receives copy on others) (device pointer)
         * @param count Number of elements
         * @param root Source GPU rank (default: 0)
         * @param dtype CUDA data type (default: CUDA_R_32F)
         *
         * @note All GPUs must call this function with the same root and count
         */
        static void broadcast(void* data, size_t count, int root = 0, cudaDataType dtype = cudaDataType::CUDA_R_32F);

        /**
         * @brief Async broadcast with explicit stream
         *
         * @param data Data buffer (device pointer)
         * @param count Number of elements
         * @param root Source GPU rank
         * @param stream CUDA stream for the operation
         * @param dtype CUDA data type
         *
         * @note All GPUs must call this function with the same parameters
         */
        static void broadcast_async(void* data, size_t count, int root, cudaStream_t stream, cudaDataType dtype = cudaDataType::CUDA_R_32F);
    };

}  // namespace cuda::distributed
