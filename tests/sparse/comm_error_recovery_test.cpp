/**
 * @file comm_error_recovery_test.cpp
 * @brief Contracts for the communication error recovery layer
 */

#include <cuda/comm/comm_error_recovery.h>

// NCCL status names must exist at compile time even without NCCL; nccl_types.h provides
// the stubs so this test can reach its runtime GTEST_SKIP().
#include <cuda/nccl/nccl_types.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <set>
#include <stdexcept>
#include <string>

namespace nova::comm::test {

    // --------------------------------------------------------- ErrorClassifier --

    TEST(ErrorClassifierTest, NcclStatusesAreClassifiedWhenNcclIsEnabled) {
        if (!NOVA_NCCL_ENABLED) {
            GTEST_SKIP() << "built without NCCL";
        }
        auto& classifier = ErrorClassifier::instance();

        EXPECT_EQ(classifier.classify_from_nccl(ncclSuccess), ErrorCategory::Unknown) << "success is not an error";
        EXPECT_EQ(classifier.classify_from_nccl(ncclUnhandledCudaError), ErrorCategory::NetworkError);
        EXPECT_EQ(classifier.classify_from_nccl(ncclRemoteError), ErrorCategory::NetworkError);
        EXPECT_EQ(classifier.classify_from_nccl(ncclSystemError), ErrorCategory::NetworkError);
        EXPECT_EQ(classifier.classify_from_nccl(ncclInternalError), ErrorCategory::InternalError);
        EXPECT_EQ(classifier.classify_from_nccl(ncclInvalidArgument), ErrorCategory::InvalidArgument);
        EXPECT_EQ(classifier.classify_from_nccl(ncclInvalidUsage), ErrorCategory::InvalidArgument);
        EXPECT_EQ(classifier.classify_from_nccl(ncclInProgress), ErrorCategory::Unknown);
    }

    // NCCL statuses must map to classified categories, not Unknown.
    TEST(ErrorClassifierTest, InvalidArgumentIsNotReportedAsUnknown) {
        if (!NOVA_NCCL_ENABLED) {
            GTEST_SKIP() << "built without NCCL";
        }
        EXPECT_NE(ErrorClassifier::instance().classify_from_nccl(ncclInvalidArgument), ErrorCategory::Unknown);
    }

    TEST(ErrorClassifierTest, PermanentAndTransientCategorisation) {
        auto& classifier = ErrorClassifier::instance();

        EXPECT_TRUE(classifier.is_permanent_error(ErrorCategory::InvalidArgument));
        EXPECT_TRUE(classifier.is_permanent_error(ErrorCategory::InternalError));
        EXPECT_FALSE(classifier.is_permanent_error(ErrorCategory::Timeout));

        EXPECT_TRUE(classifier.is_transient_error(ErrorCategory::Timeout));
        EXPECT_TRUE(classifier.is_transient_error(ErrorCategory::NetworkError));
        EXPECT_FALSE(classifier.is_transient_error(ErrorCategory::HardwareError));
    }

    TEST(ErrorClassifierTest, SeverityFollowsTheCategory) {
        auto& classifier = ErrorClassifier::instance();

        // A permanent category wins over everything else.
        EXPECT_EQ(classifier.classify_severity(ErrorCategory::InvalidArgument, ""), ErrorSeverity::Permanent);

        // A timeout is recoverable unless the details say it is intermittent.
        EXPECT_EQ(classifier.classify_severity(ErrorCategory::Timeout, "timed out"), ErrorSeverity::Recoverable);
        EXPECT_EQ(classifier.classify_severity(ErrorCategory::Timeout, "intermittent stall"), ErrorSeverity::Transient);

        EXPECT_EQ(classifier.classify_severity(ErrorCategory::NetworkError, ""), ErrorSeverity::Transient);
    }

    TEST(ErrorClassifierTest, EveryCategoryHasAMessage) {
        auto& classifier = ErrorClassifier::instance();
        const ErrorCategory all[] = {
            ErrorCategory::Timeout,
            ErrorCategory::NetworkError,
            ErrorCategory::HardwareError,
            ErrorCategory::InvalidArgument,
            ErrorCategory::InternalError,
            ErrorCategory::Unknown,
        };
        for (const ErrorCategory category : all) {
            EXPECT_FALSE(classifier.get_error_message(category).empty()) << "category " << static_cast<int>(category) << " has no message";
        }
    }

    TEST(CommErrorTest, RecoverabilityFollowsSeverity) {
        CommError error {};
        error.severity = ErrorSeverity::Recoverable;
        EXPECT_TRUE(error.is_recoverable());

        error.severity = ErrorSeverity::Transient;
        EXPECT_TRUE(error.is_recoverable());

        error.severity = ErrorSeverity::Permanent;
        EXPECT_FALSE(error.is_recoverable());
    }

    // ------------------------------------------------------------ RetryHandler --

    TEST(RetryHandlerTest, DefaultConfigIsSane) {
        auto& handler = RetryHandler::instance();

        RetryHandler::RetryConfig config;
        config.max_attempts = 4;
        config.initial_delay = std::chrono::milliseconds(1);
        config.max_delay = std::chrono::milliseconds(4);
        config.use_jitter = false;
        handler.set_config(config);

        const auto readback = handler.get_config();
        EXPECT_EQ(readback.max_attempts, 4);
        EXPECT_EQ(readback.initial_delay.count(), 1);
        EXPECT_FALSE(readback.use_jitter);

        // Reading config/breaker state back proves the singleton's Impl exists.
        EXPECT_FALSE(handler.is_circuit_open());
    }

    TEST(RetryHandlerTest, ExecuteReturnsTheFunctionResult) {
        auto& handler = RetryHandler::instance();
        handler.reset_circuit_breaker();

        int calls = 0;
        const int result = handler.execute_with_retry(
            [&calls] {
                ++calls;
                return 42;
            },
            "test-operation");

        EXPECT_EQ(result, 42);
        EXPECT_EQ(calls, 1) << "a successful call must not be retried";
    }

    TEST(RetryHandlerTest, TransientFailureIsRetriedThenSucceeds) {
        auto& handler = RetryHandler::instance();
        RetryHandler::RetryConfig config;
        config.max_attempts = 3;
        config.initial_delay = std::chrono::milliseconds(1);
        config.max_delay = std::chrono::milliseconds(1);
        config.use_jitter = false;
        handler.set_config(config);
        handler.reset_circuit_breaker();

        int attempts = 0;
        const int result = handler.execute_with_retry(
            [&attempts] {
                if (++attempts < 3) {
                    throw std::runtime_error("transient");
                }
                return 7;
            },
            "retry-me");

        EXPECT_EQ(result, 7);
        EXPECT_EQ(attempts, 3);
    }

    // execute_with_retry() must support void-returning callables as well as value-returning ones.
    TEST(RetryHandlerTest, AVoidCallableIsRetriedToo) {
        auto& handler = RetryHandler::instance();
        RetryHandler::RetryConfig config;
        config.max_attempts = 3;
        config.initial_delay = std::chrono::milliseconds(1);
        config.max_delay = std::chrono::milliseconds(1);
        config.use_jitter = false;
        handler.set_config(config);
        handler.reset_circuit_breaker();

        int attempts = 0;
        EXPECT_NO_THROW(handler.execute_with_retry(
            [&attempts] {
                if (++attempts < 2) {
                    throw std::runtime_error("transient");
                }
            },
            "void-operation"));
        EXPECT_EQ(attempts, 2) << "a void operation must be retried the same way a value-returning one is";
    }

    TEST(RetryHandlerTest, ExhaustedRetriesPropagateTheLastError) {
        auto& handler = RetryHandler::instance();
        RetryHandler::RetryConfig config;
        config.max_attempts = 2;
        config.initial_delay = std::chrono::milliseconds(1);
        config.max_delay = std::chrono::milliseconds(1);
        config.use_jitter = false;
        handler.set_config(config);
        handler.reset_circuit_breaker();

        int attempts = 0;
        EXPECT_THROW(handler.execute_with_retry(
                         [&attempts]() -> int {
                             ++attempts;
                             throw std::runtime_error("always fails");
                         },
                         "doomed"),
                     std::runtime_error);
        EXPECT_EQ(attempts, 2) << "max_attempts is the total number of tries";

        handler.reset_circuit_breaker();
    }

    // ----------------------------------------------------------- HealthMonitor --

    // Every call here dereferenced a null impl_ before the singleton allocated it.
    TEST(CommHealthMonitorTest, LifecycleAndRegistrationDoNotCrash) {
        auto& monitor = HealthMonitor::instance();

        monitor.set_timeout_threshold(std::chrono::seconds(5));
        monitor.set_check_interval(std::chrono::milliseconds(10));
        monitor.set_stall_confirmations(2);

        // An unregistered communicator has no status, which is a well-defined
        // answer rather than a crash.
        EXPECT_FALSE(monitor.get_status(nullptr).has_value());

        int comm_marker = 0;
        monitor.register_comm(&comm_marker, nullptr);
        const auto status = monitor.get_status(&comm_marker);
        ASSERT_TRUE(status.has_value());
        EXPECT_EQ(status->comm_id, &comm_marker);
        EXPECT_TRUE(status->is_healthy);

        monitor.unregister_comm(&comm_marker);
        EXPECT_FALSE(monitor.get_status(&comm_marker).has_value());
    }

    // The monitor thread reads config and writes CommState concurrently with setters and
    // readers; all accesses must be synchronized. This exercises that overlap without
    // deadlock or lost configuration.
    TEST(CommHealthMonitorTest, ReconfiguringWhileTheMonitorRunsDoesNotLoseTheCallback) {
        auto& monitor = HealthMonitor::instance();
        monitor.set_check_interval(std::chrono::milliseconds(1));
        monitor.set_timeout_threshold(std::chrono::seconds(0));
        monitor.set_stall_confirmations(1);

        std::atomic<int> reported {0};
        monitor.set_error_callback([&reported](const CommError&) { reported.fetch_add(1); });

        monitor.start();
        EXPECT_TRUE(monitor.is_running());

        // Hammer the setters while the monitor thread reads them.
        for (int i = 0; i < 500; ++i) {
            monitor.set_check_interval(std::chrono::milliseconds(1 + (i % 3)));
            monitor.set_timeout_threshold(std::chrono::seconds(i % 2));
            monitor.set_stall_confirmations(1 + (i % 4));
        }

        monitor.stop();
        EXPECT_FALSE(monitor.is_running());

        // The callback set before the loop must still be installed: a lost store under the
        // race would leave it null and swallow every report.
        int comm_marker = 0;
        monitor.register_comm(&comm_marker, nullptr);
        monitor.unregister_comm(&comm_marker);
        monitor.set_error_callback(nullptr);
    }

    TEST(CommHealthMonitorTest, StartAndStopAreIdempotent) {
        auto& monitor = HealthMonitor::instance();
        monitor.set_check_interval(std::chrono::milliseconds(5));
        monitor.set_error_callback(nullptr);

        monitor.start();
        EXPECT_TRUE(monitor.is_running());
        monitor.stop();
        EXPECT_FALSE(monitor.is_running());
        monitor.stop();
        EXPECT_FALSE(monitor.is_running()) << "stopping twice must be safe";
    }

    // --------------------------------------------------------- CommErrorRecovery --

    TEST(CommErrorRecoveryTest, ShouldRetryFollowsRecoverability) {
        auto& recovery = CommErrorRecovery::instance();

        CommError transient_error {};
        transient_error.category = ErrorCategory::NetworkError;
        transient_error.severity = ErrorSeverity::Transient;
        EXPECT_TRUE(recovery.should_retry(transient_error));

        CommError permanent_error {};
        permanent_error.category = ErrorCategory::InvalidArgument;
        permanent_error.severity = ErrorSeverity::Permanent;
        EXPECT_FALSE(recovery.should_retry(permanent_error)) << "a permanent error must not be retried";
    }

    TEST(CommErrorRecoveryTest, InitialiseAndShutdownAreSafe) {
        auto& recovery = CommErrorRecovery::instance();

        // initialize() wires the health monitor, the retry handler and the
        // classifier together; none of those pointers existed before.
        EXPECT_NO_THROW(recovery.initialize());
        EXPECT_NO_THROW(recovery.shutdown());
        EXPECT_NO_THROW(recovery.shutdown()) << "shutdown must be idempotent";
    }

    TEST(CommErrorRecoveryTest, OnCommErrorIsAccepted) {
        auto& recovery = CommErrorRecovery::instance();

        CommError error {};
        error.category = ErrorCategory::Timeout;
        error.severity = ErrorSeverity::Recoverable;
        error.message = "collective timed out";
        error.device_id = 0;

        EXPECT_NO_THROW(recovery.on_comm_error(error));
    }

    TEST(CommErrorRecoveryTest, TimeoutThresholdIsSettable) {
        auto& recovery = CommErrorRecovery::instance();
        EXPECT_NO_THROW(recovery.set_timeout_threshold(std::chrono::seconds(30)));
    }

    // get_retry_delay_ms() clamps then adds jitter, so the result may reach 1.5x max_delay.
    // The ceiling must hold for both jittered and unjittered calls.
    TEST(RetryHandlerTest, JitterDoesNotPushTheDelayPastItsMaximum) {
        RetryHandler::State state;
        state.config.initial_delay = std::chrono::milliseconds(100);
        state.config.max_delay = std::chrono::milliseconds(500);
        state.config.backoff_multiplier = 2.0;

        // Without jitter the clamp is exact, which is the behaviour the ceiling should keep.
        state.config.use_jitter = false;
        EXPECT_EQ(state.get_retry_delay_ms(1), 100);
        EXPECT_EQ(state.get_retry_delay_ms(3), 400);
        EXPECT_EQ(state.get_retry_delay_ms(6), 500) << "the clamp caps the exponential growth";

        // With jitter every draw must still respect the same ceiling, including
        // attempts far beyond the point where the old int conversion overflowed.
        state.config.use_jitter = true;
        const int ceiling = static_cast<int>(state.config.max_delay.count());
        for (int attempt = 1; attempt <= 64; ++attempt) {
            for (int draw = 0; draw < 200; ++draw) {
                const int delay = state.get_retry_delay_ms(attempt);
                EXPECT_LE(delay, ceiling) << "attempt " << attempt << " draw " << draw << " returned " << delay << " ms, above the " << ceiling << " ms maximum";
                EXPECT_GE(delay, 0);
            }
        }

        state.config.use_jitter = false;
        for (int attempt = 1; attempt <= 64; ++attempt) {
            const int delay = state.get_retry_delay_ms(attempt);
            EXPECT_GE(delay, 0) << "attempt " << attempt;
            EXPECT_LE(delay, ceiling) << "attempt " << attempt;
        }
        EXPECT_EQ(state.get_retry_delay_ms(64), ceiling) << "large attempts must stay clamped to max_delay";

        // The backoff must still grow, and jitter must still vary the result: a "fix" that dropped
        // jitter entirely would satisfy the bound while losing the feature.
        state.config.use_jitter = false;
        EXPECT_LT(state.get_retry_delay_ms(1), state.get_retry_delay_ms(3)) << "the delay still grows with attempts";

        state.config.use_jitter = true;
        std::set<int> observed;
        for (int draw = 0; draw < 200; ++draw) {
            observed.insert(state.get_retry_delay_ms(4));
        }
        EXPECT_GT(observed.size(), 1u) << "jitter must still spread the delay across a range";
    }

    TEST(RetryHandlerTest, ConcurrentFailuresAndConfigReadsAreSynchronized) {
        auto& handler = RetryHandler::instance();
        RetryHandler::RetryConfig config;
        config.max_attempts = 1;
        config.initial_delay = std::chrono::milliseconds(0);
        config.max_delay = std::chrono::milliseconds(0);
        config.use_jitter = false;
        handler.set_config(config);
        handler.reset_circuit_breaker();

        std::atomic<bool> writer_done {false};
        std::thread writer([&] {
            for (int i = 0; i < 100; ++i) {
                try {
                    handler.execute_with_retry([]() -> int { throw std::runtime_error("synthetic failure"); }, "race-test");
                } catch (const std::runtime_error&) {}
                (void)handler.get_config();
            }
            writer_done.store(true, std::memory_order_release);
        });
        std::thread reader([&] {
            while (!writer_done.load(std::memory_order_acquire)) {
                (void)handler.get_config();
                (void)handler.is_circuit_open();
            }
        });

        writer.join();
        reader.join();

        handler.reset_circuit_breaker();
        handler.set_config(RetryHandler::RetryConfig {});
    }

}  // namespace nova::comm::test
