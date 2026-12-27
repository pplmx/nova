#include <cuda/performance/occupancy_calculator.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cuda::performance {

    float OccupancyCalculator::calculate_theoretical_occupancy(int threads_per_block, int registers_per_thread, int shared_mem_bytes, int device_id) {
        if (threads_per_block <= 0) {
            throw std::invalid_argument(
                "calculate_theoretical_occupancy: threads_per_block must be positive, "
                "got "
                + std::to_string(threads_per_block));
        }

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0.0f;
        }

        const int threads_per_block_clamped = std::min(threads_per_block, prop.maxThreadsPerBlock);
        if (prop.maxThreadsPerMultiProcessor <= 0) {
            return 0.0f;
        }
        int max_blocks_per_sm = prop.maxThreadsPerMultiProcessor / threads_per_block_clamped;
        if (prop.maxBlocksPerMultiProcessor > 0) {
            max_blocks_per_sm = std::min(max_blocks_per_sm, prop.maxBlocksPerMultiProcessor);
        }

        // Occupancy is bounded by per-SM resources, not per-block limits.
        // A kernel compiled without register pressure reports 0; treat that as "no
        // register limit" rather than dividing by zero.
        const long long registers_per_block = static_cast<long long>(registers_per_thread) * threads_per_block_clamped;
        if (prop.regsPerMultiprocessor > 0 && registers_per_block > 0) {
            const int max_blocks_by_registers = static_cast<int>(prop.regsPerMultiprocessor / registers_per_block);
            max_blocks_per_sm = std::min(max_blocks_per_sm, max_blocks_by_registers);
        }

        if (prop.sharedMemPerMultiprocessor > 0) {
            const int shared_per_block = std::max(shared_mem_bytes, 1);
            const int max_blocks_by_shared = static_cast<int>(prop.sharedMemPerMultiprocessor / shared_per_block);
            max_blocks_per_sm = std::min(max_blocks_per_sm, max_blocks_by_shared);
        }

        max_blocks_per_sm = std::max(max_blocks_per_sm, 0);
        const int active_threads = max_blocks_per_sm * threads_per_block_clamped;
        return static_cast<float>(active_threads) / static_cast<float>(prop.maxThreadsPerMultiProcessor);
    }

    int OccupancyCalculator::recommended_block_size(int registers_per_thread, int shared_mem_bytes, int device_id) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return 256;
        }

        int best_block_size = 256;
        float best_occupancy = -1.0f;

        for (int bs = 32; bs <= prop.maxThreadsPerBlock; bs += 32) {
            float occ = calculate_theoretical_occupancy(bs, registers_per_thread, shared_mem_bytes, device_id);
            if (occ > best_occupancy) {
                best_occupancy = occ;
                best_block_size = bs;
            }
        }

        return best_block_size;
    }

}  // namespace cuda::performance
