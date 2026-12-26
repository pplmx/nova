#pragma once

/**
 * @file pipeline_comm.h
 * @brief Pipeline communicator management
 *
 * Handles NCCL communicator splitting for hybrid TP+DP parallelism.
 */

#include "cuda/nccl/nccl_context.h"

#include <cuda_runtime.h>

#include <vector>

namespace cuda::pipeline {

    /**
     * @class PipelineCommunicators
     * @brief Manages NCCL communicators for hybrid parallelism
     *
     * Creates separate communicators for tensor parallelism (TP) and
     * data parallelism (DP) to enable hybrid TP+DP training.
     *
     * @example
     * @code
     * PipelineCommunicators comms(ctx, tp_degree=2, dp_degree=4);
     * ncclComm_t tp_comm = comms.get_tp_comm(tp_rank);
     * ncclComm_t dp_comm = comms.get_dp_comm(dp_rank);
     * @endcode
     */
    class PipelineCommunicators {
    public:
        /**
         * @brief Construct and split communicators
         * @param ctx NCCL context
         * @param tp_degree Tensor parallelism degree
         * @param dp_degree Data parallelism degree
         */
        PipelineCommunicators(::cuda::nccl::NcclContext& ctx, int tp_degree, int dp_degree);

        ~PipelineCommunicators();

        // Non-copyable
        PipelineCommunicators(const PipelineCommunicators&) = delete;
        PipelineCommunicators& operator=(const PipelineCommunicators&) = delete;

        /**
         * @brief Get the TP communicator for a TP rank in DP group 0
         *
         * Compatibility accessor for callers that use the first DP group. Use
         * get_tp_comm_for_device() to select a communicator for a specific device.
         *
         * @param tp_rank Rank within the TP group
         * @return NCCL communicator, or nullptr for an out-of-range rank or split failure
         */
        [[nodiscard]] ncclComm_t get_tp_comm(int tp_rank) const;

        /**
         * @brief Get the DP communicator for a DP rank in TP column 0
         *
         * Compatibility accessor for callers that use the first TP column. Use
         * get_dp_comm_for_device() to select a communicator for a specific device.
         *
         * @param dp_rank Rank within the DP group
         * @return NCCL communicator, or nullptr for an out-of-range rank or split failure
         */
        [[nodiscard]] ncclComm_t get_dp_comm(int dp_rank) const;

        /**
         * @brief Get the split TP communicator for a CUDA device
         * @param device CUDA device id from the owning NcclContext
         * @return Split TP communicator, or nullptr if device is outside the lattice
         */
        [[nodiscard]] ncclComm_t get_tp_comm_for_device(int device) const;

        /**
         * @brief Get the split DP communicator for a CUDA device
         * @param device CUDA device id from the owning NcclContext
         * @return Split DP communicator, or nullptr if device is outside the lattice
         */
        [[nodiscard]] ncclComm_t get_dp_comm_for_device(int device) const;

        /**
         * @brief Get total number of GPUs
         */
        [[nodiscard]] int total_devices() const;

        /**
         * @brief Get TP degree
         */
        [[nodiscard]] int tp_degree() const;

        /**
         * @brief Get DP degree
         */
        [[nodiscard]] int dp_degree() const;

        /**
         * @brief Check whether the communicator lattice was split successfully
         * @return true if the split communicators were created
         */
        [[nodiscard]] bool supports_split() const;

    private:
        int tp_degree_;
        int dp_degree_;
        std::vector<ncclComm_t> tp_comms_;
        std::vector<ncclComm_t> dp_comms_;
        std::vector<int> device_ids_;
        bool supports_split_;
    };

}  // namespace cuda::pipeline
