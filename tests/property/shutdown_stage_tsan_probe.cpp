// Observation point for PROP-SHUTDOWN-STAGE-CALLBACK-NO-TSAN-RACE.
// One thread drives shutdown phases while another replaces the stage callback; TSan reports the race.
#include <cuda/preemption/preemption_handler.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

int main() {
    using nova::preemption::ShutdownConfig;
    using nova::preemption::ShutdownCoordinator;
    using nova::preemption::ShutdownPhase;

    if (std::freopen("/dev/null", "w", stdout) == nullptr) {
        return 2;
    }

    ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();
    ShutdownConfig config;
    config.shutdown_timeout = std::chrono::seconds {1};
    // No checkpoint callback is registered, and this probe only drives the stage callback.
    config.checkpoint_on_shutdown = false;
    coordinator.initialize(config);

    std::atomic<bool> stop {false};

    // The lambda captures nothing, so every assignment rewrites the std::function inline.
    std::thread churner([&coordinator, &stop] {
        while (!stop.load(std::memory_order_acquire)) {
            coordinator.set_stage_callback([](ShutdownPhase) {});
        }
    });

    std::thread stages([&coordinator, &stop] {
        while (!stop.load(std::memory_order_acquire)) {
            coordinator.begin_graceful_shutdown();
            (void)coordinator.checkpoint_coordinated();
            coordinator.finalize_shutdown();
        }
    });

    // Long enough for both threads to run many rounds; a second is what the other TSan probes use.
    std::this_thread::sleep_for(std::chrono::seconds {1});
    stop.store(true, std::memory_order_release);
    stages.join();
    churner.join();

    // Leave the singleton idle, as the suites expect to find it.
    coordinator.shutdown();
    return 0;
}
