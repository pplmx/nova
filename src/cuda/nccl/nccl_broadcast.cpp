/**
 * @file nccl_broadcast.cpp
 * @brief NCCL broadcast implementation
 */

#include "cuda/nccl/nccl_broadcast.h"
#include "cuda/nccl/nccl_error.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::nccl {

    NcclBroadcast::NcclBroadcast(NcclContext& ctx)
        : NcclCollective(ctx) {}

    NcclResult NcclBroadcast::broadcast_async(const void* data, void* recv_data, size_t count, ncclDataType_t dtype, int root_rank, cudaStream_t stream) {
#if !NOVA_NCCL_ENABLED
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!has_nccl()) {
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL context not initialized"};
        }

        // Broadcast is posted per-rank with the rank's own communicator; `root_rank`
        // is the root's rank within the comm, not the device. Resolve it up front
        // and keep the "returns NcclResult, never throws" contract.
        ncclComm_t comm;
        try {
            comm = current_comm();
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        return safe_nccl_call([&]() { return ncclBroadcast(data, recv_data, count, dtype, root_rank, comm, stream); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
    }

    NcclResult NcclBroadcast::broadcast(const void* data, void* recv_data, size_t count, ncclDataType_t dtype, int root_rank, cudaStream_t stream) {
        auto result = broadcast_async(data, recv_data, count, dtype, root_rank, stream);
        if (result.ok()) {
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess) {
                result.code = ncclSystemError;
                result.error_message = cudaGetErrorString(sync_err);
            }
        }
        return result;
    }

    ncclDataType_t NcclBroadcast::to_nccl_dtype(cudaDataType dtype) {
        return ::cuda::nccl::to_nccl_dtype(dtype);
    }

}  // namespace cuda::nccl
