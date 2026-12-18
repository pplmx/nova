#pragma once

/**
 * @file barrier.h
 * @brief Multi-GPU barrier synchronization
 *
 * Synchronizes all GPUs in the mesh such that no GPU proceeds past the
 * barrier until all GPUs have reached it.
 *
 * @example
 * @code
 * MeshBarrier barrier;
 *
 * // All GPUs must call synchronize (one thread per rank)
 * barrier.synchronize();
 *
 * // Safe to proceed - all GPUs are synchronized
 * @endcode
 */

#include "common.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <vector>

namespace cuda::distributed {

    /**
     * @brief Multi-GPU barrier backed by a per-rank NcclBarrier collective.
     *
     * Every rank must enter from its own thread pinned with cudaSetDevice.
     * Thread-safe for concurrent use from one thread per rank. Single-GPU falls
     * back to cudaDeviceSynchronize.
     */
    class MeshBarrier {
    public:
        /**
         * @brief Construct a barrier for all GPUs in the mesh
         */
        MeshBarrier();

        /**
         * @brief Destructor
         */
        ~MeshBarrier();

        // Non-copyable, non-movable
        MeshBarrier(const MeshBarrier&) = delete;
        MeshBarrier& operator=(const MeshBarrier&) = delete;
        MeshBarrier(MeshBarrier&&) = delete;
        MeshBarrier& operator=(MeshBarrier&&) = delete;

        /**
         * @brief Synchronize all GPUs: all must arrive before any proceeds
         *
         * Blocking call - returns only when all GPUs have reached the barrier.
         * Every rank must call this (one thread per device, pinned with
         * cudaSetDevice) for the collective to complete.
         */
        void synchronize();

        /**
         * @brief Async barrier: NCCL barrier ordered on the given stream
         *
         * Every rank must call this for the collective to complete. The barrier
         * is ordered on @p stream; the caller synchronizes that stream before
         * proceeding with dependent operations.
         *
         * @param stream CUDA stream on which the barrier is ordered
         */
        void synchronize_async(cudaStream_t stream);

        /**
         * @brief Synchronize a specific subset of GPUs.
         *
         * Only the full NCCL group is supported; a proper subset throws
         * NcclException because a partial group would deadlock and NcclContext
         * exposes no sub-communicators.
         *
         * @param devices Vector of device indices to synchronize.
         */
        void synchronize_devices(const std::vector<int>& devices);

        /**
         * @brief Check if barrier is currently engaged
         * @return true if a rank thread is waiting at the barrier
         */
        bool is_barriering() const { return barriering_.load(std::memory_order_acquire); }

    private:
        int device_count_;
        std::atomic<bool> barriering_;
        bool initialized_;
    };

}  // namespace cuda::distributed
