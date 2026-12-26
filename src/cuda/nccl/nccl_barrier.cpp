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

#if NOVA_NCCL_ENABLED
    namespace {
        NcclResult run_barrier(NcclContext& ctx, ncclComm_t comm, cudaStream_t stream) {
            // Stream-ordered scratch: freeing after the stream-ordered collective is
            // safe, while a local Buffer would be freed before the async NCCL work completes.
            int* dummy = nullptr;
            const cudaError_t alloc_err = cudaMallocAsync(&dummy, sizeof(int), stream);
            if (alloc_err != cudaSuccess) {
                return NcclResult {.code = ncclUnhandledCudaError, .error_message = cudaGetErrorString(alloc_err)};
            }
            struct StreamOrderedFree {
                int* ptr;
                cudaStream_t stream;
                ~StreamOrderedFree() {
                    if (ptr != nullptr) {
                        (void)cudaFreeAsync(ptr, stream);
                    }
                }
            } free_guard {dummy, stream};

            return safe_nccl_call([&]() { return ncclAllReduce(dummy, dummy, 1, ncclInt32, ncclMin, comm, stream); }, comm, ctx.timeout_ms(), &ctx);
        }
    }  // namespace
#endif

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

        return run_barrier(ctx_, comm, stream);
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

        return run_barrier(ctx_, comm, stream);
#endif
    }

    NcclResult NcclBarrier::barrier(cudaStream_t stream) {
        auto result = barrier_async(stream);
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

    NcclResult NcclBarrier::barrier(int device, cudaStream_t stream) {
        auto result = barrier_async(device, stream);
        if (!result.ok()) {
            return result;
        }
        ncclComm_t comm;
        try {
            comm = get_comm(device);
        } catch (const std::exception& e) {
            return NcclResult {.code = ncclInvalidArgument, .error_message = e.what()};
        }
        return safe_stream_wait(comm, stream, ctx_.timeout_ms(), &ctx_);
    }

}  // namespace cuda::nccl
