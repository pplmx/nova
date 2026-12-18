// Observation point for PROP-TIMEOUT-WATCHDOG-NO-TSAN-RACE.
// Starts/stops the watchdog while tracking operations; TSan reports races on watchdog_running_.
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
        // A fresh loop each iteration, so the flag is written while a reader is active.
        manager.set_config(config);
        const nova::error::operation_id id = manager.start_operation("tsan-probe", milliseconds {1});
        manager.end_operation(id);
        // Let the loop complete at least one pass before clearing the flag; otherwise thread
        // creation would order the read and exercise nothing.
        std::this_thread::sleep_for(milliseconds {3});
        manager.reset();
    }
    // Leave the singleton stopped, as the suites expect to find it.
    manager.reset();
    return 0;
}
