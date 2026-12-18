#pragma once

/**
 * @file nccl_collective.h
 * @brief Base class for NCCL collective operations
 *
 * Provides common infrastructure for NCCL collectives:
 * - NcclContext reference for communicator access
 * - safe_nccl_call wrapper for error handling
 * - Stream ordering for async operations
 *
 * @example
 * @code
 * class MyCollective : public NcclCollective {
 * public:
 *     MyCollective(NcclContext& ctx) : NcclCollective(ctx) {}
 *
 *     NcclResult do_operation(cudaStream_t stream) {
 *         return safe_nccl_call(
 *             [&]() { return ncclOp(comm, stream); },
 *             get_comm(0),
 *             30000);
 *     }
 * };
 * @endcode
 */

#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_error.h"

#include <cuda_runtime.h>

namespace cuda::nccl {

    /**
     * @brief Base class for NCCL collectives: context, communicator, and stream access.
     *
     * Derived classes must ensure NcclContext is initialized; call has_nccl() to check.
     */
    class NcclCollective {
    public:
        /**
         * @brief Construct with NCCL context
         * @param ctx Reference to initialized NcclContext
         */
        explicit NcclCollective(NcclContext& ctx);

        /**
         * @brief Destructor
         */
        virtual ~NcclCollective() = default;

        // Non-copyable
        NcclCollective(const NcclCollective&) = delete;
        NcclCollective& operator=(const NcclCollective&) = delete;

        /**
         * @brief Check if NCCL is available
         * @return true if context has valid NCCL
         */
        [[nodiscard]] bool has_nccl() const;

        /**
         * @brief Get communicator for a device
         * @param device Device index
         * @return NCCL communicator
         */
        [[nodiscard]] ncclComm_t get_comm(int device) const;

        /**
         * @brief Get the communicator for the currently active device.
         *
         * NCCL collectives are per-rank: use the communicator of the current
         * device, not rank 0's.
         */
        [[nodiscard]] ncclComm_t current_comm() const;

        /**
         * @brief Get stream for a device
         * @param device Device index
         * @return CUDA stream
         */
        [[nodiscard]] cudaStream_t get_stream(int device) const;

        /**
         * @brief Get device count in the NCCL group
         * @return Number of devices
         */
        [[nodiscard]] int device_count() const;

    protected:
        /** Reference to NCCL context (non-owning) */
        NcclContext& ctx_;
    };

}  // namespace cuda::nccl
