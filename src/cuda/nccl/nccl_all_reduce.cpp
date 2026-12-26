/**
 * @file nccl_all_reduce.cpp
 * @brief NCCL all-reduce implementation
 *
 * Implements stream-based all-reduce using NCCL when available.
 * Uses safe_nccl_call wrapper for proper async error detection.
 */

#include "cuda/nccl/nccl_all_reduce.h"
#include "cuda/nccl/nccl_error.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::nccl {

    NcclAllReduce::NcclAllReduce(NcclContext& ctx)
        : NcclCollective(ctx) {}

    NcclResult NcclAllReduce::all_reduce_async(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, ncclRedOp_t op, cudaStream_t stream) {
#if !NOVA_NCCL_ENABLED
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!has_nccl()) {
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL context not initialized"};
        }

        // Each rank uses the communicator of the device current on this thread
        // (set with cudaSetDevice). Resolve it up front; never throws.
        ncclComm_t comm;
        try {
            comm = current_comm();
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        return safe_nccl_call([&]() { return ncclAllReduce(send_data, recv_data, count, dtype, op, comm, stream); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
    }

    NcclResult NcclAllReduce::all_reduce(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, ncclRedOp_t op, cudaStream_t stream) {
        auto result = all_reduce_async(send_data, recv_data, count, dtype, op, stream);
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

    ncclRedOp_t NcclAllReduce::to_nccl_op(ReductionOp op) {
        switch (op) {
            case ReductionOp::Sum:
                return ncclSum;
            case ReductionOp::Min:
                return ncclMin;
            case ReductionOp::Max:
                return ncclMax;
            case ReductionOp::Product:
                return ncclProd;
            default:
                return ncclSum;
        }
    }

    ncclDataType_t NcclAllReduce::to_nccl_dtype(cudaDataType dtype) {
        return ::cuda::nccl::to_nccl_dtype(dtype);
    }

}  // namespace cuda::nccl
