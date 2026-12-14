// Observation point for PROP-TIMEOUT-WATCHDOG-NO-TSAN-RACE.
//
// 59d724ec65 fixed timeout_manager: watchdog_loop() spins on `while (watchdog_running_)` and is the
// only reader, while start/stop/reset wrote the flag under mutex_; the reader takes no lock, and the
// flag was a plain bool -- one thread writing, another reading, no synchronisation. A normal run
// cannot see that: the loop exits all the same, and property_fixes is not instrumented for it. The
// observation point is this ThreadSanitizer executable, which compiles src/cuda/error/timeout.cpp
// into itself; linking the ordinary library would leave the racing accesses uninstrumented and
// report nothing. The property execs this probe and requires a clean exit.
//
// The probe starts the watchdog with set_config(watchdog_enabled = true) and then alternates
// set_config() and reset() for about a second while tracking operations, so the loop walks its
// whole body -- check_timeouts() then the flag read -- between starts. Each reset() writes
// watchdog_running_ = false and joins the thread, which must read the flag one more time to exit.
// With the plain bool those read/write pairs share no happens-before edge and ThreadSanitizer
// reports a data race, which makes the process exit 66.
//
// The stop is reset() rather than set_config(watchdog_enabled = false) on purpose: both write the
// flag under mutex_, but set_config() joins the watchdog while still holding that mutex, so a
// watchdog blocked in check_timeouts() would deadlock the join -- a hang would replace the TSan
// report with a property timeout. reset() releases mutex_ before joining.
#include <cuda/error/timeout.hpp>

#include <chrono>
#include <thread>

int main() {
    using std::chrono::milliseconds;
    using std::chrono::steady_clock;

    nova::error::timeout_manager& manager = nova::error::timeout_manager::instance();

    nova::error::timeout_config config;
    config.default_timeout = milliseconds {5};
    config.watchdog_interval = milliseconds {1};
    config.watchdog_enabled = true;

    const auto deadline = steady_clock::now() + std::chrono::seconds {1};
    while (steady_clock::now() < deadline) {
        // A fresh loop each iteration, so the plain bool is written while a reader that has
        // already consumed the previous value is still alive.
        manager.set_config(config);
        const nova::error::operation_id id = manager.start_operation("tsan-probe", milliseconds {1});
        manager.end_operation(id);
        // Let the loop complete at least one pass before the flag is cleared. Thread creation
        // happens-before the loop's first read, so clearing the flag before the thread runs would
        // be ordered and exercise nothing.
        std::this_thread::sleep_for(milliseconds {3});
        manager.reset();
    }
    // Leave the singleton stopped, as the suites expect to find it.
    manager.reset();
    return 0;
}
