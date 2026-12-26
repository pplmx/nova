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
#if !NOVA_NCCL_ENABLED
        return;
#else
        // No ncclGroupStart() here: execute_internal() opens and closes the
        // group around enqueueing, so no early return can leave it open.
#endif
    }

    NcclGroupHandle::~NcclGroupHandle() {
        if (!executed_ && has_operations()) {
            // A destructor is noexcept; record the result instead of throwing.
            last_result_ = execute();
        }
    }

    NcclResult NcclGroupHandle::last_result() const noexcept {
        return last_result_;
    }

    void NcclGroupHandle::add_all_reduce(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, ncclRedOp_t op) {
        operations_.push_back([this, send_data, recv_data, count, dtype, op]() -> NcclResult {
#if !NOVA_NCCL_ENABLED
            (void)this;
            (void)send_data;
            (void)recv_data;
            (void)count;
            (void)dtype;
            (void)op;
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
            return safe_nccl_call([&]() { return ncclAllReduce(send_data, recv_data, count, dtype, op, comm, stream_); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_broadcast(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, int root) {
        operations_.push_back([this, send_data, recv_data, count, dtype, root]() -> NcclResult {
#if !NOVA_NCCL_ENABLED
            (void)this;
            (void)send_data;
            (void)recv_data;
            (void)count;
            (void)dtype;
            (void)root;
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
            return safe_nccl_call([&]() { return ncclBroadcast(send_data, recv_data, count, dtype, root, comm, stream_); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_all_gather(const void* send_data, void* recv_data, size_t send_count, ncclDataType_t dtype) {
        operations_.push_back([this, send_data, recv_data, send_count, dtype]() -> NcclResult {
#if !NOVA_NCCL_ENABLED
            (void)this;
            (void)send_data;
            (void)recv_data;
            (void)send_count;
            (void)dtype;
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
            return safe_nccl_call([&]() { return ncclAllGather(send_data, recv_data, send_count, dtype, comm, stream_); }, comm, ctx_.timeout_ms(), &ctx_);
#endif
        });
    }

    void NcclGroupHandle::add_reduce_scatter(const void* send_data, void* recv_data, size_t recv_count, ncclDataType_t dtype, ncclRedOp_t op) {
        operations_.push_back([this, send_data, recv_data, recv_count, dtype, op]() -> NcclResult {
#if !NOVA_NCCL_ENABLED
            (void)this;
            (void)send_data;
            (void)recv_data;
            (void)recv_count;
            (void)dtype;
            (void)op;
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
            return safe_nccl_call([&]() { return ncclReduceScatter(send_data, recv_data, recv_count, dtype, op, comm, stream_); }, comm, ctx_.timeout_ms(), &ctx_);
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

#if !NOVA_NCCL_ENABLED
        executed_ = true;
        if (operations_.empty()) {
            return NcclResult {};
        }
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!ctx_.has_nccl()) {
            executed_ = true;
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL not initialized"};
        }

        // Enqueue all operations between ncclGroupStart() and ncclGroupEnd().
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

        // Group-level failures (mismatched collectives, broken comm) surface at
        // ncclGroupEnd().
        if (group_result != ncclSuccess && result.ok()) {
            result.code = group_result;
            result.error_message = "ncclGroupEnd failed";
        }

        if (result.ok()) {
            ncclComm_t comm;
            try {
                comm = ctx_.current_comm();
            } catch (const std::exception& e) {
                return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
            }
            return safe_stream_wait(comm, stream_, ctx_.timeout_ms(), &ctx_);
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
