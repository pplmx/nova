/**
 * @file nccl_group.cpp
 * @brief NCCL group operations implementation
 *
 * Implements batching of multiple NCCL collective operations.
 */

#include "cuda/nccl/nccl_group.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::nccl {

    NcclGroupHandle::NcclGroupHandle(NcclContext& ctx, cudaStream_t stream)
        : ctx_(ctx),
          stream_(stream) {
#ifndef NOVA_NCCL_ENABLED
        return;
#else
        // ncclGroupStart() deliberately does NOT happen here.
        //
        // It used to, which paired it with the ncclGroupEnd() in execute_internal() across the
        // whole lifetime of the object. Every path out of execute_internal() that returns before
        // that line then left the group open for the rest of the process: `executed_` already
        // true, or `!ctx_.has_nccl()`. NCCL tracks the group nesting depth globally, so the
        // process stayed one level deep into a group that nothing would ever close, and every
        // later collective from any other handle was silently absorbed into it.
        //
        // Opening the group at the point the operations are issued -- execute_internal(), which
        // now calls ncclGroupStart() and ncclGroupEnd() around the same loop -- is what NCCL
        // documents: start, enqueue everything, end, with no path that can skip the end.
#endif
    }

    NcclGroupHandle::~NcclGroupHandle() {
        if (!executed_ && has_operations()) {
            // Not throwing: a destructor is noexcept and an escaping exception would terminate the
            // process. The result is kept instead of discarded so a caller using the RAII form can
            // still find out whether the collectives worked -- see last_result().
            last_result_ = execute();
        }
    }

    NcclResult NcclGroupHandle::last_result() const noexcept {
        return last_result_;
    }

    void NcclGroupHandle::add_all_reduce(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, ncclRedOp_t op) {
        operations_.push_back([this, send_data, recv_data, count, dtype, op]() -> NcclResult {
#ifndef NOVA_NCCL_ENABLED
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
            if (!ctx_.has_nccl()) {
                return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
            }
            ncclComm_t comm;
            try {
                comm = ctx_.current_comm();
            } catch (const std::exception& e) {
                return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
            }
            return safe_nccl_call([&]() { return ncclAllReduce(send_data, recv_data, count, dtype, op, comm, stream_); }, comm, 30000, &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_broadcast(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, int root) {
        operations_.push_back([this, send_data, recv_data, count, dtype, root]() -> NcclResult {
#ifndef NOVA_NCCL_ENABLED
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
            if (!ctx_.has_nccl()) {
                return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
            }
            ncclComm_t comm;
            try {
                comm = ctx_.current_comm();
            } catch (const std::exception& e) {
                return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
            }
            return safe_nccl_call([&]() { return ncclBroadcast(send_data, recv_data, count, dtype, root, comm, stream_); }, comm, 30000, &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_all_gather(const void* send_data, void* recv_data, size_t send_count, ncclDataType_t dtype) {
        operations_.push_back([this, send_data, recv_data, send_count, dtype]() -> NcclResult {
#ifndef NOVA_NCCL_ENABLED
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
            if (!ctx_.has_nccl()) {
                return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
            }
            ncclComm_t comm;
            try {
                comm = ctx_.current_comm();
            } catch (const std::exception& e) {
                return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
            }
            return safe_nccl_call([&]() { return ncclAllGather(send_data, recv_data, send_count, dtype, comm, stream_); }, comm, 30000, &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_reduce_scatter(const void* send_data, void* recv_data, size_t recv_count, ncclDataType_t dtype, ncclRedOp_t op) {
        operations_.push_back([this, send_data, recv_data, recv_count, dtype, op]() -> NcclResult {
#ifndef NOVA_NCCL_ENABLED
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
            if (!ctx_.has_nccl()) {
                return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
            }
            ncclComm_t comm;
            try {
                comm = ctx_.current_comm();
            } catch (const std::exception& e) {
                return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
            }
            return safe_nccl_call([&]() { return ncclReduceScatter(send_data, recv_data, recv_count, dtype, op, comm, stream_); }, comm, 30000, &ctx_);
#endif
        });
    }

    NcclResult NcclGroupHandle::execute() {
        last_result_ = execute_internal();
        return last_result_;
    }

    NcclResult NcclGroupHandle::execute_internal() {
        if (executed_) {
            return NcclResult {.code = ncclInternalError, .error_message = "Already executed"};
        }

#ifndef NOVA_NCCL_ENABLED
        executed_ = true;
        if (operations_.empty()) {
            return NcclResult {.code = ncclSuccess};
        }
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!ctx_.has_nccl()) {
            executed_ = true;
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
        }

        // The operations must be issued BETWEEN ncclGroupStart() and ncclGroupEnd(). Each queued
        // lambda is what calls ncclAllReduce/ncclBroadcast/ncclAllGather/ncclReduceScatter, so
        // calling ncclGroupEnd() first ended an empty group and then launched the collectives
        // one at a time -- batching, the whole point of this class, did nothing. The order below
        // is the one NCCL documents: start, enqueue everything, end.
        //
        // Both calls live here rather than in the constructor, so no path can open a group and
        // fail to close it. The two early returns above are the paths that used to do exactly
        // that.
        ncclGroupStart();

        NcclResult result {.code = ncclSuccess, .error_message = ""};
        for (auto& op : operations_) {
            auto op_result = op();
            if (!op_result.ok() && result.ok()) {
                result = op_result;
            }
        }

        const ncclResult_t group_result = ncclGroupEnd();
        executed_ = true;

        // ncclGroupEnd() is where a group-level failure surfaces -- a rank that issued a
        // different number of collectives, or a broken communicator. It was discarded.
        if (group_result != ncclSuccess && result.ok()) {
            result.code = group_result;
            result.error_message = "ncclGroupEnd failed";
        }

        if (result.ok()) {
            cudaError_t sync_err = cudaStreamSynchronize(stream_);
            if (sync_err != cudaSuccess) {
                result.code = ncclSystemError;
                result.error_message = cudaGetErrorString(sync_err);
            }
        }

        return result;
#endif
    }

    bool NcclGroupHandle::has_operations() const noexcept {
        return !operations_.empty();
    }

    size_t NcclGroupHandle::operation_count() const noexcept {
        return operations_.size();
    }

}  // namespace cuda::nccl
