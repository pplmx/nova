#pragma once

/**
 * @file tensor_parallel_profile.h
 * @brief Memory profiling for tensor parallelism
 *
 * Provides utilities for estimating memory requirements
 * and recommending optimal TP degree based on available memory.
 */

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>

namespace cuda::neural {

    /**
     * @struct TensorParallelProfile
     * @brief Memory profile for tensor-parallel operation
     */
    struct TensorParallelProfile {
        /** Weight shard size in bytes per GPU */
        size_t weight_shard_bytes;

        /** Activation buffer size in bytes per GPU */
        size_t activation_bytes;

        /** Gradient buffer size in bytes per GPU (for training) */
        size_t gradient_bytes;

        /** Total working set size in bytes per GPU */
        size_t total_bytes;

        /** Maximum recommended TP degree for this configuration */
        int max_tp_degree;
    };

    /**
     * @class TensorParallelProfiler
     * @brief Memory profiling utilities for tensor parallelism
     */
    class TensorParallelProfiler {
    public:
        /**
         * @brief Profile memory requirements for given configuration
         * @param batch Batch size
         * @param seq Sequence length
         * @param hidden_dim Hidden dimension (H)
         * @param tp_degree Tensor parallelism degree
         * @return Memory profile
         */
        [[nodiscard]]
        static TensorParallelProfile profile(int batch, int seq, int hidden_dim, int tp_degree);

        /**
         * @brief Recommend TP degree based on available memory
         * @param batch Batch size
         * @param seq Sequence length
         * @param hidden_dim Hidden dimension
         * @return Recommended TP degree
         */
        [[nodiscard]]
        static int recommend_tp_degree(int batch, int seq, int hidden_dim);

        /**
         * @brief Get available memory on device
         * @param device Device index
         * @return Available memory in bytes
         */
        [[nodiscard]]
        static size_t available_memory(int device);

        /**
         * @brief Get current device memory usage
         * @return Bytes currently allocated on the device (total - free)
         *
         * @note CUDA has no API for a true high-water mark, so this reports current
         *       usage.
         */
        [[nodiscard]]
        static size_t peak_memory_usage();

        /**
         * @brief Estimate memory for given hidden_dim and TP degree
         * @param hidden_dim Hidden dimension; must be positive
         * @param tp_degree TP degree; must be positive
         * @return Memory per GPU in bytes, or 0 when either argument is not positive
         *
         * Any non-positive argument returns 0 instead of computing.
         */
        [[nodiscard]]
        static constexpr size_t estimate_memory_per_gpu(int hidden_dim, int tp_degree) {
            if (hidden_dim <= 0 || tp_degree <= 0) {
                return 0;
            }

            constexpr size_t BYTES_PER_FLOAT = sizeof(float);
            constexpr size_t MAX_SIZE = std::numeric_limits<size_t>::max();
            const size_t h = static_cast<size_t>(hidden_dim);
            const size_t tp = static_cast<size_t>(tp_degree);
            if (h > MAX_SIZE / h) {
                return 0;
            }
            const size_t h2 = h * h;

            if (h2 > MAX_SIZE / 3) {
                return 0;
            }
            const size_t qkv_elements = h2 * 3;
            if (qkv_elements > MAX_SIZE / BYTES_PER_FLOAT) {
                return 0;
            }
            const size_t qkv_weight = (qkv_elements * BYTES_PER_FLOAT) / tp;

            if (h2 > MAX_SIZE / 8) {
                return 0;
            }
            const size_t mlp_elements = h2 * 8;
            if (mlp_elements > MAX_SIZE / BYTES_PER_FLOAT) {
                return 0;
            }
            const size_t mlp_weight = (mlp_elements * BYTES_PER_FLOAT) / tp;

            if (qkv_weight > MAX_SIZE - mlp_weight) {
                return 0;
            }
            return qkv_weight + mlp_weight;
        }

        /**
         * @brief Calculate maximum TP degree for given memory budget
         * @param hidden_dim Hidden dimension
         * @param memory_budget_bytes Available memory in bytes
         * @return Maximum TP degree that fits in budget
         */
        [[nodiscard]]
        static int max_tp_for_budget(int hidden_dim, size_t memory_budget_bytes);
    };

}  // namespace cuda::neural
