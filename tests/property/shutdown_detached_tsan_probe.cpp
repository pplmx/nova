// Observation point for PROP-SHUTDOWN-DETACHED-WORKER-NO-USE-AFTER-FREE.
// Lets main() destroy the singleton after request_shutdown so TSan checks the joined worker.
#include <cuda/preemption/preemption_handler.h>

#include <chrono>
#include <cstdio>
#include <thread>

int main() {
    using nova::preemption::ShutdownConfig;
    using nova::preemption::ShutdownCoordinator;

    if (std::freopen("/dev/null", "w", stdout) == nullptr) {
        return 2;
    }

    ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();
    ShutdownConfig config;
    config.shutdown_timeout = std::chrono::seconds {1};
    config.checkpoint_on_shutdown = false;
    coordinator.initialize(config);

    // Starts the begin -> checkpoint -> finalize worker. The pre-fix code detaches it here.
    coordinator.request_shutdown(SIGTERM);

    // Long enough for the worker to run all three phases and reach notify_all(); see the note
    // above on why this must not be a synchronising observation of the worker's progress.
    std::this_thread::sleep_for(std::chrono::milliseconds {100});

    // Returning from main() destroys the singleton; the destructor must join the worker before
    // destroying shutdown_cv.
    return 0;
}
