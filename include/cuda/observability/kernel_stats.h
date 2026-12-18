#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <string>

namespace cuda::observability {

    struct KernelStats {
        std::string kernel_name;
        uint64_t invocations = 0;
        double total_time_us = 0.0;
        double min_time_us = std::numeric_limits<double>::max();
        double max_time_us = 0.0;
        double avg_time_us = 0.0;

        /// Not populated by record_kernel(); 0.0 does not mean measured occupancy.
        double achieved_occupancy = 0.0;

        size_t blocks_launched = 0;
        size_t threads_per_block = 0;
    };

    class KernelStatsCollector {
    public:
        KernelStatsCollector() = default;

        void record_kernel(const char* name, cudaEvent_t start, cudaEvent_t end, size_t blocks, size_t threads_per_block);

        void record_launch(const char* name, size_t blocks, size_t threads_per_block);

        void set_stream(cudaStream_t stream) { stream_ = stream; }
        cudaStream_t stream() const { return stream_; }

        const std::vector<KernelStats>& stats() const { return stats_; }
        KernelStats get_stats(const char* name) const;

        void reset() { stats_.clear(); }
        void clear() { stats_.clear(); }

    private:
        cudaStream_t stream_ = 0;
        std::vector<KernelStats> stats_;
    };

    class ScopedKernelTiming {
    public:
        ScopedKernelTiming(const char* name, KernelStatsCollector& collector, size_t blocks = 0, size_t threads_per_block = 0);

        /// Records the timing on destruction. noexcept: record_kernel() failures are caught
        /// rather than escaping a destructor.
        ~ScopedKernelTiming() noexcept;

        /// Non-copyable and non-movable: owns two events and records at destruction.
        ScopedKernelTiming(const ScopedKernelTiming&) = delete;
        ScopedKernelTiming& operator=(const ScopedKernelTiming&) = delete;
        ScopedKernelTiming(ScopedKernelTiming&&) = delete;
        ScopedKernelTiming& operator=(ScopedKernelTiming&&) = delete;

        void record_blocks(size_t blocks, size_t threads_per_block) {
            blocks_ = blocks;
            threads_per_block_ = threads_per_block;
        }

    private:
        const char* name_;
        KernelStatsCollector& collector_;
        cudaEvent_t start_ = nullptr;
        cudaEvent_t end_ = nullptr;
        size_t blocks_ = 0;
        size_t threads_per_block_ = 0;
    };

    class OccupancyMetrics {
    public:
        double theoretical_occupancy = 0.0;

        /// Not populated by measure_occupancy(), which only fills the theoretical ceiling;
        /// achieved occupancy requires a hardware profiler. 0.0 does not mean measured.
        double achieved_occupancy = 0.0;

        size_t active_blocks_per_sm = 0;
        size_t max_blocks_per_sm = 0;
    };

    OccupancyMetrics measure_occupancy(const void* kernel_func, size_t dynamic_smem_bytes = 0, int device = 0);

}  // namespace cuda::observability
