/**
 * @file nccl_all_gather.cpp
 * @brief NCCL all-gather implementation
 *
 * Implements stream-based all-gather using NCCL when available.
 * Uses safe_nccl_call wrapper for proper async error detection.
 */

#include "cuda/nccl/nccl_all_gather.h"
#include "cuda/nccl/nccl_error.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::nccl {

    NcclAllGather::NcclAllGather(NcclContext& ctx)
        : NcclCollective(ctx) {}

    NcclResult NcclAllGather::all_gather_async(const void* send_data, void* recv_data, size_t send_count, ncclDataType_t dtype, cudaStream_t stream) {
#if !NOVA_NCCL_ENABLED
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!has_nccl()) {
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL context not initialized"};
        }

        // Per-rank operation: use the current device's communicator. Resolve it up
        // front and keep the "returns NcclResult, never throws" contract.
        ncclComm_t comm;
        try {
            comm = current_comm();
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        return safe_nccl_call([&]() { return ncclAllGather(send_data, recv_data, send_count, dtype, comm, stream); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
    }

    NcclResult NcclAllGather::all_gather(const void* send_data, void* recv_data, size_t send_count, ncclDataType_t dtype, cudaStream_t stream) {
        auto result = all_gather_async(send_data, recv_data, send_count, dtype, stream);
        if (!result.ok()) {
            return result;
        }
        ncclComm_t comm;
        try {
            comm = current_comm();
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }
        return safe_stream_wait(comm, stream, ctx_.timeout_ms(), &ctx_);
    }

}  // namespace cuda::nccl
