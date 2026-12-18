#include <cuda/performance/occupancy_calculator.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cuda::performance {

    float OccupancyCalculator::calculate_theoretical_occupancy(int threads_per_block, int registers_per_thread, int shared_mem_bytes, int device_id) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            return 0.0f;
        }

        if (threads_per_block <= 0) {
            throw std::invalid_argument(
                "calculate_theoretical_occupancy: threads_per_block must be positive, "
                "got "
                + std::to_string(threads_per_block));
        }

        int threads_per_block_clamped = std::min(threads_per_block, prop.maxThreadsPerBlock);
        int max_blocks_per_sm = std::min(prop.maxThreadsPerMultiProcessor / threads_per_block_clamped, prop.maxBlocksPerMultiProcessor);

        // A kernel compiled without register pressure reports 0; treat that as "no
        // register limit" rather than dividing by zero.
        int registers_per_block = registers_per_thread * threads_per_block_clamped;
        int max_blocks_by_registers = (prop.regsPerBlock > 0 && registers_per_block > 0) ? prop.regsPerBlock / registers_per_block : prop.maxBlocksPerMultiProcessor;
        max_blocks_per_sm = std::min(max_blocks_per_sm, max_blocks_by_registers);

        if (prop.sharedMemPerBlock > 0) {
            int max_blocks_by_shared = static_cast<int>(prop.sharedMemPerBlock / std::max(shared_mem_bytes, 1));
            max_blocks_per_sm = std::min(max_blocks_per_sm, max_blocks_by_shared);
        }

        int active_threads = max_blocks_per_sm * threads_per_block_clamped;
        return static_cast<float>(active_threads) / static_cast<float>(prop.maxThreadsPerMultiProcessor);
    }

    int OccupancyCalculator::recommended_block_size(int registers_per_thread, int shared_mem_bytes, int device_id) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            return 256;
        }

        int best_block_size = 256;
        float best_occupancy = 0.0f;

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
