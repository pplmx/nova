#include <gtest/gtest.h>
#include <cmath>
#include <limits>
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

// attempt is 1-indexed (base * multiplier^(attempt-1)); non-positive attempts must be rejected
// rather than producing a shorter wait than the base.
TEST_F(RetryTest, BackoffRejectsAnAttemptBelowOne) {
    EXPECT_THROW((void)calculate_backoff(0, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}), std::invalid_argument)
        << "the formula divides by the multiplier at attempt 0, shortening the wait instead of growing it";
    EXPECT_THROW((void)calculate_backoff(-1, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}), std::invalid_argument);

    // The first legal attempt still returns exactly the base.
    EXPECT_EQ(calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, std::chrono::seconds {30}).count(), 100);
}

// A cap that does not fit int would make the narrowed cast undefined.
TEST_F(RetryTest, BackoffRejectsACapThatDoesNotFitTheResultType) {
    const auto huge = std::chrono::milliseconds {static_cast<int64_t>(std::numeric_limits<int>::max()) + 1};
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, huge), std::invalid_argument);
}

TEST_F(RetryTest, BackoffRejectsInvalidBaseMaxAndMultiplier) {
    const auto too_large = std::chrono::milliseconds {static_cast<int64_t>(std::numeric_limits<int>::max()) + 1};

    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {-1}, 2.0, std::chrono::milliseconds {100}), std::invalid_argument);
    EXPECT_THROW((void)calculate_backoff(1, too_large, 2.0, std::chrono::milliseconds {100}), std::invalid_argument);
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, 2.0, std::chrono::milliseconds {-1}), std::invalid_argument);

    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, 0.0, std::chrono::milliseconds {1000}), std::invalid_argument);
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, -2.0, std::chrono::milliseconds {1000}), std::invalid_argument);
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, std::numeric_limits<double>::quiet_NaN(), std::chrono::milliseconds {1000}), std::invalid_argument);
    EXPECT_THROW((void)calculate_backoff(1, std::chrono::milliseconds {100}, std::numeric_limits<double>::infinity(), std::chrono::milliseconds {1000}), std::invalid_argument);

    // Zero base stays zero even when the power overflows, and an overflowing product caps.
    EXPECT_EQ(calculate_backoff(1, std::chrono::milliseconds {0}, 2.0, std::chrono::milliseconds {1000}).count(), 0);
    EXPECT_EQ(calculate_backoff(1000000, std::chrono::milliseconds {1}, 2.0, std::chrono::milliseconds {1000}).count(), 1000);
}

TEST_F(RetryTest, FullJitterClampsInvalidAndHugeRanges) {
    EXPECT_EQ(full_jitter(std::chrono::milliseconds {-5}).count(), 0);

    const auto huge = full_jitter(std::chrono::milliseconds {static_cast<int64_t>(std::numeric_limits<int>::max()) + 100});
    EXPECT_GE(huge.count(), 0);
    EXPECT_LE(huge.count(), std::numeric_limits<int>::max());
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
    // allow_request() returns the decision and is [[nodiscard]]; check the half-open probe.
    EXPECT_TRUE(cb.allow_request()) << "a half-open breaker must allow a probe request";

    EXPECT_EQ(cb.state(), circuit_state::half_open);
    cb.record_success();
    cb.record_success();

    EXPECT_EQ(cb.state(), circuit_state::closed);
}

// A failed probe must reopen the breaker (half_open -> open on any failure) so it does not
// keep admitting failing requests.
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

// execute() must accept void callables as well as value-returning ones.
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
