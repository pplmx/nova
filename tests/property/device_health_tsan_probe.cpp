// Observation point for PROP-DEVICE-HEALTH-MONITOR-NO-TSAN-RACE.
//
// 0269538dfd fixed DeviceHealthMonitor: the monitor thread read check_interval, the two memory
// thresholds and health_callback on every pass, while set_check_interval(), set_memory_threshold()
// and set_health_callback() assigned those same fields with no synchronisation at all. A normal run
// cannot see that -- a stale interval or threshold only reports a different health value -- and
// property_fixes is not instrumented for it. The observation point is this ThreadSanitizer
// executable, which compiles src/cuda/memory_error/memory_error_handler.cpp into itself: linking
// the ordinary library would leave the racing accesses uninstrumented and report nothing. The
// property execs this probe and requires a clean exit.
//
// The monitor thread is started by start_monitoring(); the setter thread then calls the three
// setters continuously. The interval is kept at 1 ms so the loop re-reads it inside the sleep on
// every pass, the thresholds are a valid warning/critical pair so the monitor compares both, and
// the callback is set before the loop starts so the monitor takes its callback branch as well. On
// the pre-fix code ThreadSanitizer reports a data race on the fields the monitor reads -- the
// threshold read is the first one in a pass, so that is the report the run produces -- and the
// process exits 66; with the atomics and the callback mutex the run is clean and exits 0.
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
            // The callback assignment is spaced out: replacing a std::function while another
            // thread invokes it is undefined behaviour beyond the race itself, and a crash would
            // replace TSan's report with a signal. One write is enough for the report -- the
            // monitor reads the field on every pass with no happens-before edge -- so every 4096th
            // iteration keeps the window small without weakening the observation.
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
