#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace cuda::production {

    struct HealthMetrics {
        uint32_t device_id;
        /// Assigned the literal 0.0f by get_health_snapshot(). The function makes no
        /// cudaGetDeviceProperties call and has no SM-occupancy query, so the figure is not a
        /// measurement that happens to be zero; a discarded property query used to sit here and
        /// was removed.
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
        /// Set to the WHOLE device total by get_memory_snapshot(), not to what this process has
        /// reserved. See the regression note in the .cu: reporting the device size under this name
        /// makes reserved >= allocated trivially true and says nothing about the pool.
        size_t reserved_bytes;
        /// Left at this initialiser. get_memory_snapshot() fills allocated_bytes and reserved_bytes
        /// and nothing else, so these three are always zero -- and to_json() emits them beside the
        /// computed figures, where a reader has no way to tell them apart.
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
        uint32_t error_count_24h_ {0};
        uint64_t last_reset_ns_ {0};
    };

}  // namespace cuda::production
