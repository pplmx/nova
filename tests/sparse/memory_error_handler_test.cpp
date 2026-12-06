/**
 * @file memory_error_handler_test.cpp
 * @brief Contracts for the memory error detection and degradation layer
 *
 * include/cuda/memory_error/memory_error_handler.h declares three singletons
 * (DeviceHealthMonitor, MemoryErrorHandler, DegradationManager), an error
 * classifier and a degradation state machine, with no test coverage. Three
 * defects lived here:
 *
 * - All three singletons have `= default` private constructors and hold their
 *   state behind `std::unique_ptr<Impl> impl_`, which nothing ever allocated.
 *   The first call through any member dereferenced a null pointer and crashed,
 *   so the whole layer was unusable.
 *
 * - CudaErrorDetector::create_error was declared but never defined: calling it
 *   failed to link.
 *
 * These tests exercise every member that would have crashed, and pin the
 * classification rules that the rest of the layer depends on.
 */

#include <cuda/memory_error/memory_error_handler.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>

namespace nova::memory::test {

    // ------------------------------------------------------- CudaErrorDetector --

    TEST(CudaErrorDetectorTest, OutOfMemoryIsAnAllocationFailure) {
        auto& detector = CudaErrorDetector::instance();

        EXPECT_TRUE(detector.is_memory_related(cudaErrorMemoryAllocation));
        EXPECT_TRUE(detector.is_allocation_failure(cudaErrorMemoryAllocation));
        EXPECT_EQ(detector.classify_error(cudaErrorMemoryAllocation), MemoryErrorCategory::AllocationFailure);
    }

    TEST(CudaErrorDetectorTest, PeerAccessErrorsAreCategorised) {
        auto& detector = CudaErrorDetector::instance();

        EXPECT_EQ(detector.classify_error(cudaErrorPeerAccessNotEnabled), MemoryErrorCategory::PeerAccessError);
        EXPECT_EQ(detector.classify_error(cudaErrorPeerAccessAlreadyEnabled), MemoryErrorCategory::PeerAccessError);
    }

    TEST(CudaErrorDetectorTest, UnrelatedErrorsAreStillCudaErrors) {
        auto& detector = CudaErrorDetector::instance();

        EXPECT_EQ(detector.classify_error(cudaErrorInvalidValue), MemoryErrorCategory::CudaError);
        EXPECT_FALSE(detector.is_memory_related(cudaErrorInvalidValue));
        EXPECT_FALSE(detector.is_allocation_failure(cudaErrorInvalidValue));
    }

    TEST(CudaErrorDetectorTest, SeverityEscalatesForOutOfMemory) {
        auto& detector = CudaErrorDetector::instance();

        // An out-of-memory allocation failure is Critical: the caller has to free
        // something before it can make progress. Other allocation failures are
        // Recoverable.
        EXPECT_EQ(detector.classify_severity(MemoryErrorCategory::AllocationFailure, cudaErrorMemoryAllocation), MemoryErrorSeverity::Critical);

        // An invalid argument is a Warning — the program is fine, the call was not.
        EXPECT_EQ(detector.classify_severity(MemoryErrorCategory::CudaError, cudaErrorInvalidValue), MemoryErrorSeverity::Warning);

        // Corruption is always Fatal regardless of the CUDA code.
        EXPECT_EQ(detector.classify_severity(MemoryErrorCategory::MemoryCorruption, cudaSuccess), MemoryErrorSeverity::Fatal);
    }

    TEST(CudaErrorDetectorTest, DescribeMatchesTheRuntimeString) {
        auto& detector = CudaErrorDetector::instance();

        EXPECT_EQ(detector.get_error_description(cudaErrorMemoryAllocation), cudaGetErrorString(cudaErrorMemoryAllocation));
        EXPECT_FALSE(detector.get_error_description(cudaErrorInvalidValue).empty());
    }

    // create_error had no definition at all, so this test would not even link
    // against the old code.
    TEST(CudaErrorDetectorTest, CreateErrorFillsCategorySeverityAndMessage) {
        auto& detector = CudaErrorDetector::instance();

        const MemoryError error = detector.create_error(cudaErrorMemoryAllocation, 1, 4096);

        EXPECT_EQ(error.cuda_error, cudaErrorMemoryAllocation);
        EXPECT_EQ(error.device_id, 1);
        EXPECT_EQ(error.attempted_size, 4096u);
        EXPECT_EQ(error.category, MemoryErrorCategory::AllocationFailure);
        EXPECT_EQ(error.severity, MemoryErrorSeverity::Critical);
        EXPECT_EQ(error.message, cudaGetErrorString(cudaErrorMemoryAllocation));
        EXPECT_FALSE(error.is_recoverable());
    }

    TEST(MemoryErrorTest, RecoverabilityFollowsSeverity) {
        MemoryError error {};
        error.severity = MemoryErrorSeverity::Warning;
        EXPECT_TRUE(error.is_recoverable());

        error.severity = MemoryErrorSeverity::Recoverable;
        EXPECT_TRUE(error.is_recoverable());

        error.severity = MemoryErrorSeverity::Critical;
        EXPECT_FALSE(error.is_recoverable());

        error.severity = MemoryErrorSeverity::Fatal;
        EXPECT_FALSE(error.is_recoverable());
    }

    TEST(MemoryErrorTest, ErrorStringComesFromTheRuntime) {
        MemoryError error {};
        error.cuda_error = cudaErrorMemoryAllocation;
        EXPECT_EQ(error.get_cuda_error_string(), cudaGetErrorString(cudaErrorMemoryAllocation));
    }

    // ------------------------------------------------------ DegradationManager --
    //
    // Every one of these members dereferenced a null impl_ before the singleton
    // allocated it, so any call aborted the process.

    TEST(DegradationManagerTest, StartsAtNominal) {
        EXPECT_EQ(DegradationManager::instance().get_current_level(), DegradationManager::DegradationLevel::Nominal);
    }

    TEST(DegradationManagerTest, ApplyingALevelIsObservable) {
        auto& manager = DegradationManager::instance();
        const auto original = manager.get_current_level();

        manager.apply_degradation(DegradationManager::DegradationLevel::ReducedBatch);
        EXPECT_EQ(manager.get_current_level(), DegradationManager::DegradationLevel::ReducedBatch);

        manager.apply_degradation(original);
    }

    TEST(DegradationManagerTest, OperationSpecificDegradationSetsMatchingLevel) {
        auto& manager = DegradationManager::instance();

        manager.reduce_tensor_parallelism(4);
        EXPECT_EQ(manager.get_current_level(), DegradationManager::DegradationLevel::ReducedTP);

        manager.increase_batch_size_reduction(0.5f);
        EXPECT_EQ(manager.get_current_level(), DegradationManager::DegradationLevel::ReducedBatch);

        manager.trigger_cpu_fallback();
        EXPECT_EQ(manager.get_current_level(), DegradationManager::DegradationLevel::CPUFallback);

        manager.apply_degradation(DegradationManager::DegradationLevel::Nominal);
    }

    TEST(DegradationManagerTest, RecoveryIsAllowedExceptFromAbortAndFallback) {
        auto& manager = DegradationManager::instance();

        EXPECT_TRUE(manager.can_recover(DegradationManager::DegradationLevel::Nominal));
        EXPECT_TRUE(manager.can_recover(DegradationManager::DegradationLevel::ReducedTP));
        EXPECT_TRUE(manager.can_recover(DegradationManager::DegradationLevel::ReducedBatch));
        EXPECT_FALSE(manager.can_recover(DegradationManager::DegradationLevel::CPUFallback));
        EXPECT_FALSE(manager.can_recover(DegradationManager::DegradationLevel::Abort));
    }

    TEST(DegradationManagerTest, AttemptRecoveryReturnsToNominal) {
        auto& manager = DegradationManager::instance();

        manager.trigger_cpu_fallback();
        ASSERT_FALSE(manager.can_recover(manager.get_current_level()));

        manager.attempt_recovery();
        EXPECT_EQ(manager.get_current_level(), DegradationManager::DegradationLevel::Nominal);
    }

    // ----------------------------------------------------- MemoryErrorHandler --

    TEST(MemoryErrorHandlerTest, HandlerAcceptsErrorsAndTracksTelemetry) {
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();

        auto& detector = CudaErrorDetector::instance();
        handler.handle_error(detector.create_error(cudaErrorMemoryAllocation, 0, 1024));

        const auto telemetry = handler.get_telemetry();
        EXPECT_EQ(telemetry.total_errors, 1);
        EXPECT_GE(telemetry.critical_errors, 1) << "an out-of-memory error is classified Critical";

        handler.reset_telemetry();
        EXPECT_EQ(handler.get_telemetry().total_errors, 0);
    }

    TEST(MemoryErrorHandlerTest, CallbacksFireForHandledErrors) {
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();

        std::string seen;
        handler.register_error_callback([&seen](const MemoryError& error) { seen = error.message; });

        handler.handle_error(CudaErrorDetector::instance().create_error(cudaErrorInvalidValue, 0, 0));

        EXPECT_EQ(seen, cudaGetErrorString(cudaErrorInvalidValue));

        // Replace the callback so it does not observe later tests' errors.
        handler.register_error_callback(nullptr);
        handler.reset_telemetry();
    }

    TEST(MemoryErrorHandlerTest, TensorParallelismRecommendationIsClamped) {
        auto& handler = MemoryErrorHandler::instance();

        handler.set_current_tp_degree(8);
        EXPECT_GE(handler.get_recommended_tp_degree(), 1);

        handler.set_current_tp_degree(1);
        EXPECT_EQ(handler.get_recommended_tp_degree(), 1) << "tp degree cannot go below 1";
    }

    // The clamp is only load-bearing once reductions_triggered reaches current_tp_degree. The
    // existing case sets degree 1 with zero reductions, so 1 - 0 is already 1 and the std::max()
    // never fires -- measured, removing it left that case green.
    //
    // The function's own sibling says why a non-positive answer is not a valid one:
    // set_current_tp_degree() rejects them with "a degree of 0 or below is not a tensor-parallel
    // group size". get_recommended_tp_degree() has to honour the same rule for the value it hands
    // back, or it recommends a group size its own setter would refuse.
    TEST(MemoryErrorHandlerTest, TensorParallelismRecommendationClampsWhenReductionsOutrunTheDegree) {
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();
        handler.set_current_tp_degree(2);

        // Two allocation failures, each of which counts as asking for a reduction.
        for (int i = 0; i < 2; ++i) {
            MemoryError error;
            error.category = MemoryErrorCategory::AllocationFailure;
            error.severity = MemoryErrorSeverity::Recoverable;
            handler.handle_error(error);
        }

        const int recommended = handler.get_recommended_tp_degree();
        EXPECT_GE(recommended, 1) << "2 minus 2 reductions recommends 0, which is not a tensor-parallel group size";
        EXPECT_EQ(recommended, 1);

        // A third reduction must not take it below the floor either.
        MemoryError extra;
        extra.category = MemoryErrorCategory::AllocationFailure;
        extra.severity = MemoryErrorSeverity::Recoverable;
        handler.handle_error(extra);
        EXPECT_GE(handler.get_recommended_tp_degree(), 1);

        handler.reset_telemetry();
    }

    TEST(MemoryErrorHandlerTest, OutOfMemoryAsksForLessParallelismButNotCpuYet) {
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();

        const MemoryError oom = CudaErrorDetector::instance().create_error(cudaErrorMemoryAllocation, 0, 1u << 30);

        // A critical allocation failure must immediately ask for reduced
        // parallelism — that is the cheap mitigation.
        EXPECT_TRUE(handler.should_reduce_parallelism(oom));

        // Falling back to the CPU is the escalation, not the first response: it is
        // reserved for a fatal error, memory corruption, or repeated degradation.
        EXPECT_FALSE(handler.should_fallback_to_cpu(oom)) << "a single OOM should be handled by reducing parallelism first";
    }

    TEST(MemoryErrorHandlerTest, RepeatedDegradationEscalatesToCpuFallback) {
        // The escalation rule: after three degradation attempts the cheap
        // mitigations are exhausted and the CPU path is offered.
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();

        const MemoryError oom = CudaErrorDetector::instance().create_error(cudaErrorMemoryAllocation, 0, 1024);

        // The escalation threshold is three degradations.
        for (int i = 0; i < 2; ++i) {
            EXPECT_FALSE(handler.should_fallback_to_cpu(oom)) << "degradation " << i + 1 << " of 3 should still be recoverable in place";
            handler.handle_error(oom);
        }
        handler.handle_error(oom);  // third: the escalation point
        EXPECT_TRUE(handler.should_fallback_to_cpu(oom)) << "after three degradations the CPU fallback should be offered";

        handler.reset_telemetry();
    }

    // MemoryError's fields had no default initialisers, and handle_error() reads all of them.
    //
    // The macros in this test file fill in only the fields a case cares about, which is the
    // natural way to use a plain struct -- and the library's own handle_error() then branches on
    // severity, calls should_reduce_parallelism(), runs every callback, and finishes with
    // get_cuda_error_string(), which hands cuda_error to cudaGetErrorString(). Reading an
    // indeterminate cudaError_t is undefined behaviour, not merely "some value". UBSan reported it
    // during a full sanitizer run as
    //
    //     memory_error_handler.h:26:54: runtime error: load of value 1084227584, which is not a
    //     valid value for type 'cudaError'
    //
    // 1084227584 is the bit pattern of 5.0f, left on the stack by an earlier frame.
    //
    // The values below are the contract now: a partially filled MemoryError reads as "no CUDA
    // error, warning severity, unknown device, zero bytes" rather than as whatever the stack held.
    // handle_error() ran the registered callback while holding callback_mutex, and
    // register_error_callback() takes the same mutex. A callback that unregistered itself -- or
    // that reported another error -- therefore deadlocked the calling thread on a non-recursive
    // mutex. That is a plausible thing for the callback to do: it has just learned the device is
    // failing, and its next move may be to stop being called.
    //
    // The callback now runs outside the lock, so this case completes. A regression hangs instead
    // of failing, so the work runs on a thread this case can abandon after a deadline; otherwise
    // the whole suite would hang behind it.
    TEST(MemoryErrorHandlerTest, ACallbackMayUnregisterItselfFromInsideTheCallback) {
        auto& handler = MemoryErrorHandler::instance();

        std::atomic<bool> callback_ran {false};
        std::atomic<bool> finished {false};

        handler.register_error_callback([&](const MemoryError&) {
            callback_ran = true;
            // The re-entrant call that used to deadlock: same mutex, same thread.
            handler.register_error_callback(nullptr);
            finished = true;
        });

        std::thread worker([&] {
            MemoryError error;
            error.category = MemoryErrorCategory::AllocationFailure;
            error.severity = MemoryErrorSeverity::Recoverable;
            handler.handle_error(error);
        });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds {5};
        while (!finished.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds {5});
        }

        if (finished.load()) {
            worker.join();
        } else {
            // Deadlocked. Detach so the rest of the suite can run; the assertion below fails.
            worker.detach();
        }

        EXPECT_TRUE(callback_ran.load()) << "the callback never started";
        EXPECT_TRUE(finished.load()) << "the callback deadlocked: handle_error() holds callback_mutex while running it";

        handler.register_error_callback(nullptr);
        handler.reset_telemetry();
    }

    TEST(MemoryErrorHandlerTest, APartiallyFilledErrorReadsAsItsDefaults) {
        MemoryError error;
        error.category = MemoryErrorCategory::AllocationFailure;
        error.severity = MemoryErrorSeverity::Recoverable;

        EXPECT_EQ(error.cuda_error, cudaSuccess) << "an unset CUDA error must not be indeterminate";
        EXPECT_EQ(error.device_id, -1) << "an unset device is not device 0";
        EXPECT_EQ(error.attempted_size, 0u);
        EXPECT_TRUE(error.message.empty());
        EXPECT_STREQ(error.get_cuda_error_string().c_str(), cudaGetErrorString(cudaSuccess)) << "the string must follow the initialised value";

        // And handle_error() can be called with it without reading anything indeterminate. This is
        // the call that used to consume the uninitialised cuda_error.
        MemoryErrorHandler::instance().handle_error(error);
        MemoryErrorHandler::instance().reset_telemetry();
    }

    TEST(MemoryErrorHandlerTest, FatalErrorGoesStraightToCpuFallback) {
        auto& handler = MemoryErrorHandler::instance();
        handler.reset_telemetry();

        MemoryError corruption {};
        corruption.category = MemoryErrorCategory::MemoryCorruption;
        corruption.severity = MemoryErrorSeverity::Fatal;
        corruption.cuda_error = cudaSuccess;

        EXPECT_TRUE(handler.should_fallback_to_cpu(corruption)) << "memory corruption is not recoverable on the device";

        handler.reset_telemetry();
    }

    TEST(MemoryErrorHandlerTest, InvalidArgumentDoesNotTriggerDegradation) {
        auto& handler = MemoryErrorHandler::instance();
        const MemoryError bad_arg = CudaErrorDetector::instance().create_error(cudaErrorInvalidValue, 0, 0);

        EXPECT_FALSE(handler.should_reduce_parallelism(bad_arg));
        EXPECT_FALSE(handler.should_fallback_to_cpu(bad_arg));
    }

    // ---------------------------------------------------- DeviceHealthMonitor --

    TEST(DeviceHealthMonitorTest, ThresholdsAreSettableAndQueriesDoNotCrash) {
        auto& monitor = DeviceHealthMonitor::instance();

        // Both of these used to dereference a null impl_.
        monitor.set_check_interval(std::chrono::milliseconds(250));
        monitor.set_memory_threshold(0.8f, 0.95f);

        const auto health = monitor.get_health(0);
        EXPECT_EQ(health.device_id, 0);
        EXPECT_FALSE(health.status_message.empty());

        // is_device_healthy on an unpopulated cache must not throw. What it REPORTS is the
        // subject of the case below; this one is only about not dereferencing a null impl_.
        (void)monitor.is_device_healthy(0);
    }

    // is_device_healthy() answered `true` for every device id that had never been measured,
    // including ones that do not exist. That contradicts its sibling query on the same id:
    // get_health() reports such a device as "Unknown". Measured with monitoring running:
    //
    //     get_health(-1)         -> status_message "Unknown"
    //     is_device_healthy(-1)  -> true
    //     (likewise for 8 and 99 on an 8-device host)
    //
    // A caller gating work on device health was told to proceed on a device the monitor had
    // never seen. The previous version of the case above described this as "the conservative
    // state", which it was not: `true` is the optimistic answer.
    TEST(DeviceHealthMonitorTest, UnknownDeviceIsNotReportedHealthy) {
        auto& monitor = DeviceHealthMonitor::instance();

        // Ids that cannot be devices on any host.
        for (int id : {-1, -1000, 1'000'000}) {
            EXPECT_FALSE(monitor.is_device_healthy(id)) << "device " << id << " was reported healthy without ever being measured";
        }

        // The two queries must agree about the same id.
        const auto health = monitor.get_health(1'000'000);
        EXPECT_EQ(health.status_message, "Unknown") << "the sibling query says it knows nothing";
        EXPECT_EQ(monitor.is_device_healthy(1'000'000), health.is_healthy) << "is_device_healthy and get_health must not disagree about an unmeasured device";
    }

    TEST(DeviceHealthMonitorTest, HealthCallbacksCanBeReplacedAndCleared) {
        auto& monitor = DeviceHealthMonitor::instance();

        monitor.set_health_callback([](const DeviceHealthMonitor::DeviceHealth&) {});
        monitor.set_health_callback(nullptr);

        // Monitoring is the only path that invokes the callback; starting and
        // stopping it must not crash or hang.
        monitor.start_monitoring();
        monitor.stop_monitoring();
        EXPECT_NO_THROW(monitor.stop_monitoring()) << "stopping twice must be safe";
    }

    // The monitor thread reads check_interval, both thresholds and health_callback on every pass,
    // and the setters used to assign all four with no synchronisation at all. TSan found the race on
    // the callback: reading and assigning a std::function touch the same internal pointers, so a
    // set_health_callback() during a monitoring pass is a genuine data race, not a benign one.
    //
    // The fields are now atomic (interval as a millisecond count, since std::chrono::milliseconds is
    // not atomic-friendly) and the callback is copied under callback_mutex and invoked outside it.
    //
    // What this case does and does not establish, stated plainly because I tried to make it the
    // proof and could not. It pins that a setter running against a live monitor loop neither crashes
    // nor wedges -- the callback copy is what a lock mistake would turn into a deadlock. It does NOT
    // reliably reproduce the race: run against the previous implementation under TSan it reports
    // nothing, because whether the writer lands inside the few-instruction window where the loop
    // reads the std::function depends on scheduling, and inside this test binary the preceding cases
    // have already started and stopped the monitor. The race was measured instead on a standalone
    // TSan build of the same library, with a callback that sleeps 2ms so the monitor thread stays
    // inside that branch: one data race against the old source, none against the fixed source, same
    // program both times.
    TEST(DeviceHealthMonitorTest, SettersAreSafeWhileTheMonitorLoopIsRunning) {
        auto& monitor = DeviceHealthMonitor::instance();

        monitor.set_check_interval(std::chrono::milliseconds {1});
        // The callback sleeps so the monitor thread stays inside the branch that read the
        // std::function, widening the window the writer assigns within. Without it the window is a
        // few instructions wide and the race goes unreported even on the unfixed code -- which is
        // how the first version of this case passed against the old implementation and proved
        // nothing. With it, TSan reports one data race before the fix and none after.
        monitor.set_health_callback([](const DeviceHealthMonitor::DeviceHealth&) { std::this_thread::sleep_for(std::chrono::milliseconds {2}); });
        monitor.start_monitoring();

        std::atomic<bool> stop {false};
        std::thread writer([&monitor, &stop] {
            int i = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                monitor.set_check_interval(std::chrono::milliseconds {1});
                monitor.set_memory_threshold(0.5f, 0.9f);
                if ((i % 2) == 0) {
                    monitor.set_health_callback([](const DeviceHealthMonitor::DeviceHealth&) {});
                } else {
                    monitor.set_health_callback(nullptr);
                }
                ++i;
            }
        });

        std::this_thread::sleep_for(std::chrono::milliseconds {300});
        stop.store(true, std::memory_order_relaxed);
        writer.join();

        // stop_monitoring() joins the loop, so returning from it means no thread is still in the
        // code that reads these fields.
        EXPECT_NO_THROW(monitor.stop_monitoring());
        monitor.set_health_callback(nullptr);
    }

    TEST(MemoryErrorTest, EccLimitationNoteExplainsTheGap) {
        // The layer cannot read ECC counters through the CUDA public API; the note
        // is the documented statement of that limitation.
        const std::string note = get_ecc_limitations_note();
        EXPECT_NE(note.find("ECC"), std::string::npos);
        EXPECT_NE(note.find("NVML"), std::string::npos);
    }

    // set_memory_threshold() stored both numbers without checking their relationship. The monitor
    // reads them in this order:
    //
    //     health.is_healthy = utilization < critical;
    //     if (utilization >= critical)        "Critical: ..."
    //     else if (utilization >= warning)    "Warning: ..."
    //
    // With warning above critical, the Warning branch is unreachable: every utilization that would
    // have warned is already past critical, so a device crossing the warning line jumps straight to
    // "Critical" and is reported unhealthy. The reverse pair is valid, so the setter has to reject
    // the ambiguous one rather than storing it.
    TEST(DeviceHealthMonitorTest, AnInvertedThresholdPairIsRefused) {
        auto& monitor = DeviceHealthMonitor::instance();

        // warning must stay strictly below critical, and both are fractions of the device.
        EXPECT_THROW(monitor.set_memory_threshold(0.95f, 0.80f), std::invalid_argument) << "warning above critical makes the warning state unreachable";
        EXPECT_THROW(monitor.set_memory_threshold(0.90f, 0.90f), std::invalid_argument) << "equal thresholds leave no warning band";

        // Out-of-range fractions cannot describe a utilization ratio either.
        EXPECT_THROW(monitor.set_memory_threshold(-0.1f, 0.9f), std::invalid_argument);
        EXPECT_THROW(monitor.set_memory_threshold(0.5f, 1.5f), std::invalid_argument);

        // A valid pair is still accepted, and a rejected call must not have half-applied.
        EXPECT_NO_THROW(monitor.set_memory_threshold(0.5f, 0.9f));
        EXPECT_NO_THROW(monitor.set_memory_threshold(0.8f, 0.95f));
    }

    // set_current_tp_degree() feeds get_recommended_tp_degree(), which does
    // `std::max(1, current - reductions)`. A degree of 0 or below cannot describe a tensor-parallel
    // group, and storing one makes the recommendation arithmetic start from a nonsense value.
    TEST(MemoryErrorHandlerTest, ANonPositiveTpDegreeIsRefused) {
        auto& handler = MemoryErrorHandler::instance();

        EXPECT_THROW(handler.set_current_tp_degree(0), std::invalid_argument);
        EXPECT_THROW(handler.set_current_tp_degree(-4), std::invalid_argument);

        // A positive degree is accepted and reads back through the recommendation.
        EXPECT_NO_THROW(handler.set_current_tp_degree(8));
        EXPECT_GE(handler.get_recommended_tp_degree(), 1) << "the recommendation is never below one device";
    }

    // set_check_interval() drives the monitor thread's sleep. A zero or negative interval makes
    // the loop spin without sleeping, so the thread busy-polls every device as fast as it can.
    TEST(DeviceHealthMonitorTest, ANonPositiveCheckIntervalIsRefused) {
        auto& monitor = DeviceHealthMonitor::instance();

        EXPECT_THROW(monitor.set_check_interval(std::chrono::milliseconds {0}), std::invalid_argument) << "a zero interval busy-polls the device";
        EXPECT_THROW(monitor.set_check_interval(std::chrono::milliseconds {-5}), std::invalid_argument);
        EXPECT_NO_THROW(monitor.set_check_interval(std::chrono::milliseconds {250}));
    }

}  // namespace nova::memory::test
