/**
 * @file pipeline_comm.cpp
 * @brief Pipeline communicator implementation
 */

#include "cuda/pipeline/pipeline_comm.h"
#include "cuda/device/error.h"

#include <stdexcept>
#include <string>

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::pipeline {

    PipelineCommunicators::PipelineCommunicators(::cuda::nccl::NcclContext& ctx, int tp_degree, int dp_degree)
        : tp_degree_(tp_degree),
          dp_degree_(dp_degree),
          supports_split_(false) {
        // Reject non-positive degrees with a clear message.
        if (tp_degree_ <= 0 || dp_degree_ <= 0) {
            throw std::invalid_argument("PipelineCommunicators: tp_degree and dp_degree must be positive, got tp=" + std::to_string(tp_degree_)
                                        + " dp=" + std::to_string(dp_degree_));
        }

#if NOVA_NCCL_ENABLED
        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));

        if (device_count < tp_degree_ * dp_degree_) {
            throw std::invalid_argument("PipelineCommunicators: tp*dp (" + std::to_string(tp_degree_ * dp_degree_) + ") exceeds the " + std::to_string(device_count)
                                        + " available devices");
        }

        tp_comms_.resize(static_cast<size_t>(tp_degree_));
        dp_comms_.resize(static_cast<size_t>(dp_degree_));

        // get_comm() takes a device id; the lattice is row-major with tp fast:
        // TP group d uses devices d*tp..d*tp+tp-1, DP rank t uses devices
        // t, t+tp, ... These vectors hold the handles for DP group 0's TP ranks
        // and TP rank 0's DP ranks.
        for (int t = 0; t < tp_degree_; ++t) {
            tp_comms_[static_cast<size_t>(t)] = ctx.get_comm(t);
        }
        for (int d = 0; d < dp_degree_; ++d) {
            dp_comms_[static_cast<size_t>(d)] = ctx.get_comm(d * tp_degree_);
        }

        supports_split_ = true;
#else
        // No NCCL: report that splitting is unsupported.
        (void)ctx;
        supports_split_ = false;
#endif
    }

    PipelineCommunicators::~PipelineCommunicators() {}

    ncclComm_t PipelineCommunicators::get_tp_comm(int tp_rank) const {
        // tp_rank is the rank within a TP group; bound by the vector, which is
        // empty on the no-NCCL path.
        if (tp_rank >= 0 && tp_rank < static_cast<int>(tp_comms_.size())) {
            return tp_comms_[static_cast<size_t>(tp_rank)];
        }
        return nullptr;
    }

    ncclComm_t PipelineCommunicators::get_dp_comm(int dp_rank) const {
        if (dp_rank >= 0 && dp_rank < static_cast<int>(dp_comms_.size())) {
            return dp_comms_[dp_rank];
        }
        return nullptr;
    }

    int PipelineCommunicators::total_devices() const {
        return tp_degree_ * dp_degree_;
    }

    int PipelineCommunicators::tp_degree() const {
        return tp_degree_;
    }

    int PipelineCommunicators::dp_degree() const {
        return dp_degree_;
    }

    bool PipelineCommunicators::supports_split() const {
        return supports_split_;
    }

}  // namespace cuda::pipeline
