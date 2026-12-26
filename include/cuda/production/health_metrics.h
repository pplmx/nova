#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>

namespace cuda::production {

    struct HealthMetrics {
        uint32_t device_id;
        /// Always 0.0f: no SM-occupancy query is performed.
        float utilization_percent;
        float memory_used_mb;
        float memory_total_mb;
        uint32_t error_count_24h;
        /// Assigned the literal 0.0f. No thermal query exists in this function.
        float temperature_celsius;
        /// Assigned the literal 0.0f. No power query exists in this function.
        float power_usage_watts;
        uint64_t timestamp_ns;
    };

    struct MemorySnapshot {
        size_t allocated_bytes;
        /// Set to the whole device total, not the pool's reserved bytes.
        size_t reserved_bytes;
        /// Always zero; get_memory_snapshot() does not fill these.
        size_t peak_allocated_bytes;
        size_t pool_size_bytes;
        float fragmentation_percent;
    };

    class HealthMonitor {
    public:
        HealthMonitor() = default;

        [[nodiscard]] HealthMetrics get_health_snapshot();
        [[nodiscard]] MemorySnapshot get_memory_snapshot();

        [[nodiscard]] std::string to_json() const;
        [[nodiscard]] std::string to_csv() const;

        void record_error();
        [[nodiscard]] uint32_t error_count_24h() const;

        void reset_error_count();

    private:
        std::atomic<uint32_t> error_count_24h_ {0};
        std::atomic<uint64_t> last_reset_ns_ {0};
    };

}  // namespace cuda::production
