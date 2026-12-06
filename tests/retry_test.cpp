#include <gtest/gtest.h>
#include <thread>
#include "cuda/error/retry.hpp"

using namespace nova::error;

class RetryTest : public ::testing::Test {};

TEST_F(RetryTest, ExponentialBackoffCalculation) {
    auto delay = calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30});
    EXPECT_EQ(delay.count(), 100);

    delay = calculate_backoff(2, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30});
    EXPECT_EQ(delay.count(), 200);

    delay = calculate_backoff(3, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30});
    EXPECT_EQ(delay.count(), 400);
}

TEST_F(RetryTest, BackoffRespectsMaxDelay) {
    auto delay = calculate_backoff(10, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {1});
    EXPECT_EQ(delay.count(), 1000);
}

// attempt is documented as 1-indexed, and the formula is base * multiplier^(attempt-1). Nothing
// enforces that: attempt 0 computes base / multiplier and attempt -1 computes base / multiplier^2,
// so a caller passing 0 gets a SHORTER wait than the base -- the opposite of what backoff is for.
// A retry loop that counted from zero would hammer a failing service the hardest.
//
// Measured before any guard: attempt 0 -> 50ms, attempt -1 -> 25ms with base 100ms, multiplier 2.
TEST_F(RetryTest, BackoffRejectsAnAttemptBelowOne) {
    EXPECT_THROW((void)calculate_backoff(0, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}), std::invalid_argument)
        << "the formula divides by the multiplier at attempt 0, shortening the wait instead of growing it";
    EXPECT_THROW((void)calculate_backoff(-1, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}), std::invalid_argument);

    // The first legal attempt still returns exactly the base.
    EXPECT_EQ(calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}).count(), 100);
}

// The result is narrowed to int with a static_cast. A cap that does not fit would make that
// conversion undefined rather than merely wrong.
TEST_F(RetryTest, BackoffRejectsACapThatDoesNotFitTheResultType) {
    const auto huge = std::chrono::milliseconds {static_cast<int64_t>(std::numeric_limits<int>::max()) + 1};
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, huge), std::invalid_argument);
}

TEST_F(RetryTest, FullJitterReturnsValueInRange) {
    auto delay = full_jitter(std::chrono::milliseconds {100});
    EXPECT_GE(delay.count(), 0);
    EXPECT_LE(delay.count(), 100);
}

TEST_F(RetryTest, CircuitBreakerStartsClosed) {
    circuit_breaker cb({});
    EXPECT_EQ(cb.state(), circuit_state::closed);
    EXPECT_TRUE(cb.allow_request());
}

TEST_F(RetryTest, CircuitBreakerOpensAfterThresholdFailures) {
    circuit_breaker_config config;
    config.failure_threshold = 3;
    circuit_breaker cb(config);

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(cb.allow_request());
        cb.record_failure();
    }

    EXPECT_EQ(cb.state(), circuit_state::open);
    EXPECT_FALSE(cb.allow_request());
}

TEST_F(RetryTest, CircuitBreakerTransitionsToHalfOpenAfterTimeout) {
    circuit_breaker_config config;
    config.failure_threshold = 1;
    config.reset_timeout = std::chrono::milliseconds {5};
    circuit_breaker cb(config);

    cb.record_failure();
    EXPECT_EQ(cb.state(), circuit_state::open);

    std::this_thread::sleep_for(std::chrono::milliseconds {15});
    EXPECT_TRUE(cb.allow_request());
    EXPECT_EQ(cb.state(), circuit_state::half_open);
}

TEST_F(RetryTest, CircuitBreakerClosesAfterSuccessesInHalfOpen) {
    circuit_breaker_config config;
    config.failure_threshold = 1;
    config.half_open_success_threshold = 2;
    config.reset_timeout = std::chrono::milliseconds {5};
    circuit_breaker cb(config);

    cb.record_failure();
    std::this_thread::sleep_for(std::chrono::milliseconds {15});
    // allow_request() returns the decision; discarding it left the half-open probe
    // unchecked (-Wunused-result on the [[nodiscard]] method).
    EXPECT_TRUE(cb.allow_request()) << "a half-open breaker must allow a probe request";

    EXPECT_EQ(cb.state(), circuit_state::half_open);
    cb.record_success();
    cb.record_success();

    EXPECT_EQ(cb.state(), circuit_state::closed);
}

// half_open -> open on ANY failure. The probe that the timeout let through is the question "is
// the dependency back?", and one failure answers no: the breaker must re-open rather than keep
// letting requests through. The documented state machine says so --
//
//     - half_open -> open: On any failure
//
// -- and no case covered it. Measured by mutation: deleting that arm from
// circuit_breaker::record_failure() left every circuit-breaker case green, which means a
// half-open breaker could keep admitting failing requests indefinitely.
TEST_F(RetryTest, HalfOpenBreakerReopensOnTheFirstFailedProbe) {
    circuit_breaker_config config;
    config.failure_threshold = 1;
    config.half_open_success_threshold = 3;
    config.reset_timeout = std::chrono::milliseconds {5};
    circuit_breaker cb(config);

    // Trip it, wait out the reset timeout, and let one probe through.
    cb.record_failure();
    std::this_thread::sleep_for(std::chrono::milliseconds {15});
    ASSERT_TRUE(cb.allow_request());
    ASSERT_EQ(cb.state(), circuit_state::half_open);

    // The probe fails: back to open, and requests are refused again without another wait.
    cb.record_failure();
    EXPECT_EQ(cb.state(), circuit_state::open) << "a failed half-open probe must re-open the breaker, not leave it admitting requests";
    EXPECT_FALSE(cb.allow_request()) << "the breaker is open, so it must refuse until the reset timeout elapses again";
}

TEST_F(RetryTest, RetryExecutorSucceedsOnFirstAttempt) {
    retry_config config;
    config.max_attempts = 3;
    config.jitter_enabled = false;

    retry_executor executor(config);

    bool called = false;
    executor.execute([&]() {
        called = true;
        return 42;
    });

    EXPECT_TRUE(called);
    EXPECT_TRUE(executor.was_successful());
    EXPECT_EQ(executor.attempt_count(), 1);
}

TEST_F(RetryTest, RetryExecutorRetriesOnFailure) {
    retry_config config;
    config.max_attempts = 3;
    config.jitter_enabled = false;
    config.base_delay = std::chrono::milliseconds {10};

    retry_executor executor(config);

    int attempts = 0;
    executor.execute([&]() {
        ++attempts;
        if (attempts < 2) {
            throw std::runtime_error("Transient error");
        }
        return 42;
    });

    EXPECT_EQ(executor.attempt_count(), 2);
    EXPECT_TRUE(executor.was_successful());
}

// execute() declared `std::invoke_result_t<Func>` but its body was
//
//     auto result = func();
//     ...
//     return result;
//
// which is ill-formed for a callable returning void. A void lambda -- an operation being retried
// for its side effect, which is the ordinary shape for this helper -- did not compile:
//
//     error: deduced type 'void' for 'result' is incomplete
//     error: return-statement with a value, in function returning 'void'
//
// Every case in this file returned 42, so nothing exercised it. The body now branches on
// std::is_void_v so both shapes run through the same retry loop.
TEST_F(RetryTest, ExecutesAVoidCallableAndStillRetries) {
    retry_config config;
    config.max_attempts = 3;
    config.jitter_enabled = false;
    config.base_delay = std::chrono::milliseconds {1};

    retry_executor executor(config);

    int attempts = 0;
    EXPECT_NO_THROW(executor.execute([&]() {
        ++attempts;
        if (attempts < 2) {
            throw std::runtime_error("transient");
        }
    }));

    EXPECT_EQ(attempts, 2) << "a void operation must be retried the same way a value-returning one is";
    EXPECT_TRUE(executor.was_successful());
    EXPECT_EQ(executor.attempt_count(), 2);

    // And a void callable that never succeeds still reports the exhausted-retries error rather
    // than swallowing it.
    retry_executor failing(config);
    EXPECT_THROW(failing.execute([&]() { throw std::runtime_error("always"); }), std::runtime_error);
    EXPECT_FALSE(failing.was_successful());
    EXPECT_EQ(failing.attempt_count(), 3);
}
