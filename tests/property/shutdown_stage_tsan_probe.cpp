// Observation point for PROP-SHUTDOWN-STAGE-CALLBACK-NO-TSAN-RACE.
//
// d302987ef5 fixed ShutdownCoordinator: begin_graceful_shutdown(), checkpoint_coordinated() and
// finalize_shutdown() each read impl_->stage_callback with no lock, while set_stage_callback()
// assigned that same std::function under callback_mutex. A normal run cannot see it -- the phases
// complete either way -- and property_fixes is not instrumented for it. The observation point is
// this ThreadSanitizer executable, which compiles src/cuda/preemption/preemption_handler.cpp into
// itself: linking the ordinary library would leave the racing accesses uninstrumented and report
// nothing. The property execs this probe and requires a clean exit.
//
// One thread drives the three phases back to back while a second thread keeps re-registering a
// stage callback. The pre-fix phase reads take no lock, so they share no happens-before edge with
// the assignment: ThreadSanitizer reports the data race on the std::function, and an assignment
// landing between the phase's operator bool and its call can tear the internal pointer and crash
// -- the SEGV the fix commit records. Either way the process does not exit 0. With the copy under
// callback_mutex the pair is ordered and the run exits 0.
//
// checkpoint_on_shutdown is cleared so checkpoint_coordinated() does not also report the absent
// checkpoint callback: that path is another fixed defect and its stderr message is not the
// observation this probe makes.
//
// The phases log two lines per iteration and this probe runs thousands of them, so stdout goes to
// /dev/null; the sanitizer report on stderr stays the only output.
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

    // The callback assignment and the reads below are the two sides of the race. The lambda
    // captures nothing, so the std::function stores everything inline and every assignment rewrites
    // the member; what matters to ThreadSanitizer is the unordered access pair, not the payload.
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
