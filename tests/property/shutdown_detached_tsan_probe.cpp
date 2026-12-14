// Observation point for PROP-SHUTDOWN-DETACHED-WORKER-NO-USE-AFTER-FREE.
//
// 5f22e19bd5 fixed ShutdownCoordinator::request_shutdown(), which ran its begin -> checkpoint ->
// finalize sequence on a detached std::thread. Nothing could wait for that worker, so when the
// process tore the singleton down, ~Impl() destroyed shutdown_cv while the worker could still be
// inside finalize_shutdown() calling notify_all() on it. A normal run shows nothing and
// property_fixes is not instrumented for it. The observation point is this ThreadSanitizer
// executable, which compiles src/cuda/preemption/preemption_handler.cpp into itself: linking the
// ordinary library would leave the racing accesses uninstrumented and report nothing. The property
// execs this probe and requires a clean exit.
//
// This probe asks for one shutdown and then lets main() return. The sequence is fast, so the short
// sleep gives the worker time to reach finalize_shutdown(): ThreadSanitizer reports the pair
//
//   Write  pthread_cond_destroy    ~Impl()
//   Prior  pthread_cond_broadcast  finalize_shutdown()
//
// even when the broadcast happened before the destruction, because the pre-fix worker is detached
// and the two threads share no happens-before edge. The sleep is the only ordering between them,
// and it is deliberately not a read of shutdown_complete: loading that flag, which the worker
// stores before the notify, would establish the edge and hide the race. With the joined worker
// ~Impl() waits for the broadcast before destroying the condvar, so the run exits 0.
//
// checkpoint_on_shutdown is cleared so the worker does not also print the absent checkpoint
// callback diagnostic: that is another defect and its stderr message is not the observation this
// probe makes. The phases log to stdout, which goes to /dev/null, leaving the sanitizer report on
// stderr as the only output.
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

    // Returning from main() destroys the singleton, and with it Impl and shutdown_cv. The fixed
    // destructor joins the worker first; the pre-fix one destroys the condvar while the detached
    // worker's earlier broadcast is unordered with the destruction, which ThreadSanitizer reports.
    return 0;
}
