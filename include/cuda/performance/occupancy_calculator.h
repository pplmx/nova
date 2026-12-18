#pragma once

namespace cuda::performance {

    /// Theoretical occupancy queries for a CUDA kernel launch.
    class OccupancyCalculator {
    public:
        /// Fraction of an SM's thread capacity that a block size can occupy, in [0, 1].
        [[nodiscard]] static float calculate_theoretical_occupancy(int threads_per_block, int registers_per_thread, int shared_mem_bytes, int device_id = 0);

        /// Smallest block size that reaches the best achievable occupancy for the given budgets.
        /// Returns 256 when the device properties cannot be read.
        [[nodiscard]] static int recommended_block_size(int registers_per_thread, int shared_mem_bytes, int device_id = 0);
    };

}  // namespace cuda::performance
