#pragma once

/**
 * @file nccl_recovery.h
 * @brief Comm-poisoning seam for collectives that launch NCCL directly
 *
 * The comm-error layer aborts a dead communicator and notifies its owning
 * NcclContext so has_nccl() becomes false and later collectives fail fast
 * instead of hanging. Header-only code that launches NCCL directly must route
 * failures through this seam, or a broken communicator is silently reused.
 */

/* NcclContext is an opaque handle (void*) here; callers only pass it back on
   failure. The definition lives in src/cuda/nccl/nccl_context.cpp. */

namespace cuda::nccl {

    /**
     * @brief Abort a broken communicator and flag it dead on its owning context
     *
     * Aborts the comm, then notifies the owning context so has_nccl() becomes
     * false and later collectives fail fast.
     *
     * @param comm         The broken NCCL communicator (null is a no-op).
     * @param nccl_context Opaque pointer to the owning NcclContext (may be null:
     *                     the comm is aborted but no owner is notified).
     *
     * @note noexcept: runs on error paths and must never throw.
     */
    void poison_failed_comm(void* comm, void* nccl_context) noexcept;

    /**
     * @brief Ask whether an owning NcclContext is still healthy (has_nccl() true)
     *
     * Before calling NCCL through a caller-supplied communicator, consult the
     * owning context; using a poisoned dead comm is undefined behavior.
     *
     * @param nccl_context Opaque pointer to the owning NcclContext (may be null).
     * @return true when the context is healthy (or no context was wired); false
     *         when the wired context reports has_nccl() false.
     */
    bool comm_context_healthy(void* nccl_context) noexcept;

}  // namespace cuda::nccl
