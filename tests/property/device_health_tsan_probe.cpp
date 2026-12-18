// Observation point for PROP-DEVICE-HEALTH-MONITOR-NO-TSAN-RACE.
// Monitor thread reads config while setters write it; TSan reports the races.
#include <cuda/memory_error/memory_error_handler.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

int main() {
    using nova::memory::DeviceHealthMonitor;

    DeviceHealthMonitor& monitor = DeviceHealthMonitor::instance();
    monitor.set_check_interval(std::chrono::milliseconds {1});
    monitor.set_memory_threshold(0.5f, 0.9f);
    monitor.set_health_callback([](const DeviceHealthMonitor::DeviceHealth&) {});
    monitor.start_monitoring();

    std::atomic<bool> stop {false};
    std::thread setter([&monitor, &stop] {
        std::uint64_t iteration = 0;
        while (!stop.load(std::memory_order_acquire)) {
            monitor.set_check_interval(std::chrono::milliseconds {1});
            monitor.set_memory_threshold(0.5f, 0.9f);
            // Rewrite the callback every 4096th iteration to keep the race window small while
            // still exercising the unsynchronized access.
            if ((iteration & 4095U) == 0) {
                monitor.set_health_callback([](const DeviceHealthMonitor::DeviceHealth&) {});
            }
            ++iteration;
        }
    });

    std::this_thread::sleep_for(std::chrono::seconds(2));
    monitor.stop_monitoring();
    stop.store(true, std::memory_order_release);
    setter.join();
    return 0;
}
