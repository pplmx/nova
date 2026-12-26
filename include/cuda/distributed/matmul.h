#pragma once

/** @file matmul.h @brief Row-split distributed matrix multiply with NCCL all-gather. */

#include "common.h"
#include "cuda/nccl/nccl_error.h"

#include <cuda_runtime.h>

namespace cuda::distributed {

    /**
     * @enum ParallelismStrategy
     * @brief Strategy for distributing computation across GPUs
     */
    enum class ParallelismStrategy {
        DataParallel,     // Row-partition input A (this phase)
        TensorParallel,   // Column-partition weights (v1.2)
        PipelineParallel  // Layer pipeline (v1.2)
    };

    /**
     * @struct DistributedMatmulOptions
     * @brief Options for distributed matmul operations
     */
    struct DistributedMatmulOptions {
        /** Parallelism strategy to use */
        ParallelismStrategy strategy = ParallelismStrategy::DataParallel;

        /** Scalar multiplier for the product (A @ B) */
        float alpha = 1.0f;

        /** Scalar multiplier for accumulated C */
        float beta = 0.0f;

        /** Transpose A before multiplication */
        bool trans_a = false;

        /** Transpose B before multiplication */
        bool trans_b = false;
    };

    /**
     * Row-wise multi-GPU matmul: each device computes contiguous output rows and an
     * NCCL all-gather reconstructs the full result. Single-GPU systems delegate to
     * cuda::neural::matmul. A, B, and C must be device pointers.
     */
    class DistributedMatmul {
    public:
        /// Distributed matrix multiply (synchronous). A/B/C are device pointers.
        static void matmul(const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options = {});

        /// Multi-GPU when more than one device is visible in an NCCL build (row-split via
        /// matmul_multi_gpu, throwing cuda::nccl::NcclException on failure). Local GEMM on
        /// @p stream for single-device or non-NCCL builds.
        static void matmul_async(const float* A, const float* B, float* C, int m, int n, int k, cudaStream_t stream, DistributedMatmulOptions options = {});

        /// Local GEMM on the current device, submitted on @p stream (nullptr = the null stream).
        static void matmul_single_gpu(const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options = {}, cudaStream_t stream = nullptr);

        /// True when more than one device is visible.
        static bool needs_multi_gpu();

        /// Row-split collective matmul; one thread per rank pinned with cudaSetDevice, all
        /// ranks entering together. Requires m >= device_count, no transposes, and an
        /// initialized NCCL context. The operation uses @p stream when non-null, otherwise
        /// the context stream for the current device. Returns errors in the result, never throws.
        static cuda::nccl::NcclResult matmul_multi_gpu(
            const float* A, const float* B, float* C, int m, int n, int k, DistributedMatmulOptions options = {}, cudaStream_t stream = nullptr);
    };

}  // namespace cuda::distributed
