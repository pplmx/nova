#pragma once

/**
 * @file nccl_group.h
 * @brief NCCL group operations for batching multiple collectives
 *
 * Provides NcclGroupHandle for batching NCCL operations to improve
 * performance and prevent cross-collective deadlocks.
 */

#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_error.h"
#include "cuda/nccl/nccl_all_reduce.h"
#include "cuda/nccl/nccl_broadcast.h"
#include "cuda/nccl/nccl_barrier.h"
#include "cuda/nccl/nccl_all_gather.h"
#include "cuda/nccl/nccl_reduce_scatter.h"

#include <cuda_runtime.h>

#include <functional>
#include <memory>
#include <vector>

namespace cuda::nccl {

    /**
     * @class NcclGroupHandle
     * @brief RAII handle for batching multiple NCCL collective operations
     *
     * Batches multiple NCCL calls using ncclGroupStart/ncclGroupEnd
     * to improve performance and prevent deadlocks.
     *
     * @note Uses RAII pattern: operations are executed when the handle
     *       is destroyed, unless execute() is called explicitly.
     *
     * @example
     * @code
     * NcclContext ctx;
     * ctx.initialize();
     *
     * {
     *     NcclGroupHandle group(ctx, stream);
     *     group.add_all_reduce(send.data(), recv.data(), 1024, ncclFloat32, ncclSum);
     *     group.add_broadcast(root.data(), recv2.data(), 1024, ncclFloat32, 0);
     *     group.execute();  // Optional: explicit execution
     * }
     * @endcode
     */
    class NcclGroupHandle {
    public:
        /**
         * @brief Construct a handle that will batch operations on @p stream
         * @param ctx Initialized NCCL context
         * @param stream CUDA stream for all operations
         *
         * Construction does NOT begin a NCCL group. ncclGroupStart() and ncclGroupEnd() are both
         * issued inside execute(), around the loop that enqueues the queued operations. They used
         * to straddle the object's lifetime -- start in this constructor, end in execute() -- so
         * every path that left execute() before its end call (a second execute(), or a context
         * without NCCL) left the process one level deep into a group that nothing would close, and
         * later collectives from any handle were issued into it.
         */
        explicit NcclGroupHandle(NcclContext& ctx, cudaStream_t stream);

        /**
         * @brief Destructor - executes pending operations if not already done
         */
        ~NcclGroupHandle();

        // Non-copyable
        NcclGroupHandle(const NcclGroupHandle&) = delete;
        NcclGroupHandle& operator=(const NcclGroupHandle&) = delete;

        // Move construction is available and move assignment is not, and only one of these was ever
        // true. Both were `= default` under a `// Movable` comment, but ctx_ is a reference member:
        // a reference cannot be reseated, so the implicit move assignment is ill-formed while move
        // construction still works. Declaring the assignment `= delete` states the asymmetry at the
        // declaration. Nothing in the tree moves a handle either way.
        NcclGroupHandle(NcclGroupHandle&&) = default;
        NcclGroupHandle& operator=(NcclGroupHandle&&) = delete;

        /**
         * @brief Add all-reduce to the group
         */
        void add_all_reduce(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, ncclRedOp_t op);

        /**
         * @brief Add broadcast to the group
         */
        void add_broadcast(const void* send_data, void* recv_data, size_t count, ncclDataType_t dtype, int root);

        /**
         * @brief Add all-gather to the group
         */
        void add_all_gather(const void* send_data, void* recv_data, size_t send_count, ncclDataType_t dtype);

        /**
         * @brief Add reduce-scatter to the group
         */
        void add_reduce_scatter(const void* send_data, void* recv_data, size_t recv_count, ncclDataType_t dtype, ncclRedOp_t op);

        /**
         * @brief Execute all queued operations
         * @return NcclResult with status
         */
        NcclResult execute();

        /**
         * @brief Result of the implicit execution performed by the destructor
         *
         * The destructor runs the queued operations when the caller never called execute(), and it
         * cannot report a failure by throwing -- a destructor is noexcept, so an escaping exception
         * would call std::terminate. It used to discard the NcclResult entirely, which meant a
         * caller using the RAII form had no way to learn that the collectives failed: the object
         * simply went away and the error with it.
         *
         * Read this after the handle is gone, or before if execute() was called explicitly, to find
         * out what happened. It is ncclSuccess when nothing was queued or when execute() succeeded.
         * Calling execute() yourself is still the way to get the error at the point it happens.
         */
        [[nodiscard]] NcclResult last_result() const noexcept;

        /**
         * @brief Check if operations are pending
         */
        [[nodiscard]] bool has_operations() const noexcept;

        /**
         * @brief Get number of queued operations
         */
        [[nodiscard]] size_t operation_count() const noexcept;

    private:
        NcclContext& ctx_;
        cudaStream_t stream_;
        std::vector<std::function<NcclResult()>> operations_;
        bool executed_ = false;
        /// Kept so the destructor's implicit execution is not a silent no-op on failure.
        NcclResult last_result_ {.code = ncclSuccess, .error_message = ""};

        NcclResult execute_internal();
    };

}  // namespace cuda::nccl
