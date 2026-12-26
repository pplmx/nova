#include "cuda/production/health_metrics.h"

#include <chrono>
#include <sstream>

namespace cuda::production {

    HealthMetrics HealthMonitor::get_health_snapshot() {
        HealthMetrics metrics {};
        metrics.timestamp_ns = std::chrono::steady_clock::now().time_since_epoch().count();

        int device_id = 0;
        if (cudaGetDevice(&device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            device_id = 0;
        }
        metrics.device_id = static_cast<uint32_t>(device_id);

        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
            metrics.memory_total_mb = static_cast<float>(total_mem / (1024 * 1024));
            // Report used memory (total - free), not free memory.
            metrics.memory_used_mb = static_cast<float>((total_mem - free_mem) / (1024 * 1024));
        } else {
            (void)cudaGetLastError();
        }

        // These need NVML or driver queries unavailable here, so they stay zero.
        metrics.utilization_percent = 0.0f;
        metrics.error_count_24h = error_count_24h_.load(std::memory_order_relaxed);

        metrics.temperature_celsius = 0.0f;

        metrics.power_usage_watts = 0.0f;

        return metrics;
    }

    MemorySnapshot HealthMonitor::get_memory_snapshot() {
        MemorySnapshot snapshot {};

        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
            snapshot.reserved_bytes = total_mem;
            snapshot.allocated_bytes = total_mem - free_mem;
        } else {
            (void)cudaGetLastError();
        }

        return snapshot;
    }

    std::string HealthMonitor::to_json() const {
        auto metrics = const_cast<HealthMonitor*>(this)->get_health_snapshot();
        auto mem = const_cast<HealthMonitor*>(this)->get_memory_snapshot();

        std::ostringstream oss;
        oss << "{";
        oss << "\"device_id\":" << metrics.device_id << ",";
        oss << "\"utilization_percent\":" << metrics.utilization_percent << ",";
        oss << "\"memory_used_mb\":" << metrics.memory_used_mb << ",";
        oss << "\"memory_total_mb\":" << metrics.memory_total_mb << ",";
        oss << "\"memory_allocated_bytes\":" << mem.allocated_bytes << ",";
        oss << "\"error_count_24h\":" << metrics.error_count_24h << ",";
        oss << "\"temperature_celsius\":" << metrics.temperature_celsius << ",";
        oss << "\"power_usage_watts\":" << metrics.power_usage_watts << ",";
        oss << "\"timestamp_ns\":" << metrics.timestamp_ns;
        oss << "}";

        return oss.str();
    }

    std::string HealthMonitor::to_csv() const {
        auto metrics = const_cast<HealthMonitor*>(this)->get_health_snapshot();
        auto mem = const_cast<HealthMonitor*>(this)->get_memory_snapshot();

        std::ostringstream oss;

        // Emit a header row and trailing newline so rows map to columns and stay separated.
        oss << "timestamp_ns,device_id,utilization_percent,memory_used_mb,memory_total_mb,allocated_bytes,error_count_24h,temperature_celsius,power_usage_watts\n";
        oss << metrics.timestamp_ns << "," << metrics.device_id << "," << metrics.utilization_percent << "," << metrics.memory_used_mb << "," << metrics.memory_total_mb << ","
            << mem.allocated_bytes << "," << metrics.error_count_24h << "," << metrics.temperature_celsius << "," << metrics.power_usage_watts << "\n";

        return oss.str();
    }

    void HealthMonitor::record_error() {
        error_count_24h_.fetch_add(1, std::memory_order_relaxed);
    }

    uint32_t HealthMonitor::error_count_24h() const {
        return error_count_24h_.load(std::memory_order_relaxed);
    }

    void HealthMonitor::reset_error_count() {
        error_count_24h_.store(0, std::memory_order_relaxed);
        last_reset_ns_.store(static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()), std::memory_order_relaxed);
    }

}  // namespace cuda::production
