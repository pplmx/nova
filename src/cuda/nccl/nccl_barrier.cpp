/**
 * @file nccl_barrier.cpp
 * @brief NCCL barrier implementation
 */

#include "cuda/nccl/nccl_barrier.h"
#include "cuda/nccl/nccl_error.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace cuda::nccl {

    NcclBarrier::NcclBarrier(NcclContext& ctx)
        : NcclCollective(ctx) {}

    NcclResult NcclBarrier::barrier_async(cudaStream_t stream) {
#if !NOVA_NCCL_ENABLED
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!has_nccl()) {
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL context not initialized"};
        }

        // NCCL barrier is a 1-element all-reduce(min) of 0 — meaningless result,
        // only the cross-rank completion matters.
        ncclComm_t comm;
        try {
            // Per-rank operation: use the current device's communicator.
            comm = current_comm();
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        return safe_nccl_call(
            [&]() {
                // NCCL requires device-resident pointers; use a device buffer.
                cuda::memory::Buffer<int> dummy(1);
                int* dummy_ptr = dummy.data();
                return ncclAllReduce(dummy_ptr, dummy_ptr, 1, ncclInt32, ncclMin, comm, stream);
            },
            comm,
            ctx_.timeout_ms(),
            &ctx_);
#endif
    }

    NcclResult NcclBarrier::barrier_async(int device, cudaStream_t stream) {
#if !NOVA_NCCL_ENABLED
        (void)device;
        (void)stream;
        return NcclResult {.code = ncclInternalError, .error_message = "NCCL not enabled"};
#else
        if (!has_nccl()) {
            return NcclResult {.code = ncclInternalError, .error_message = "NCCL context not initialized"};
        }

        ncclComm_t comm;
        try {
            comm = get_comm(device);
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }

        return safe_nccl_call(
            [&]() {
                // Same device-resident requirement: use a device buffer.
                cuda::memory::Buffer<int> dummy(1);
                int* dummy_ptr = dummy.data();
                return ncclAllReduce(dummy_ptr, dummy_ptr, 1, ncclInt32, ncclMin, comm, stream);
            },
            comm,
            ctx_.timeout_ms(),
            &ctx_);
#endif
    }

    NcclResult NcclBarrier::barrier(cudaStream_t stream) {
        auto result = barrier_async(stream);
        if (result.ok()) {
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess) {
                result.code = ncclSystemError;
                result.error_message = cudaGetErrorString(sync_err);
            }
        }
        return result;
    }

    NcclResult NcclBarrier::barrier(int device, cudaStream_t stream) {
        auto result = barrier_async(device, stream);
        if (result.ok()) {
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            if (sync_err != cudaSuccess) {
                result.code = ncclSystemError;
                result.error_message = cudaGetErrorString(sync_err);
            }
        }
        return result;
    }

}  // namespace cuda::nccl
