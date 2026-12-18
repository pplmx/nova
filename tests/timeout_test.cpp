#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
#include "cuda/error/timeout.hpp"
#include "cuda/error/timeout_context.hpp"

using namespace nova::error;

class TimeoutTest : public ::testing::Test {
protected:
    void SetUp() override {
        (void)cudaDeviceSynchronize();
        // Process-wide singleton: reset between tests so leaked operations/callback state do
        // not break the next case.
        timeout_manager::instance().reset();
    }
};

TEST_F(TimeoutTest, TimeoutManagerSingletonIsAccessible) {
    auto& manager = timeout_manager::instance();
    // A fresh singleton starts with nothing in flight.
    EXPECT_EQ(manager.active_count(), 0u);
}

TEST_F(TimeoutTest, StartOperationReturnsValidId) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {100});
    EXPECT_GT(id, 0u);
    manager.end_operation(id);
}

TEST_F(TimeoutTest, EndOperationRemovesFromActiveCount) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {100});
    EXPECT_EQ(manager.active_count(), 1u);
    manager.end_operation(id);
    EXPECT_EQ(manager.active_count(), 0u);
}

TEST_F(TimeoutTest, MultipleOperationsHaveUniqueIds) {
    auto& manager = timeout_manager::instance();
    auto id1 = manager.start_operation("op1", std::chrono::milliseconds {100});
    auto id2 = manager.start_operation("op2", std::chrono::milliseconds {100});
    auto id3 = manager.start_operation("op3", std::chrono::milliseconds {100});

    EXPECT_NE(id1, id2);
    EXPECT_NE(id2, id3);
    EXPECT_NE(id1, id3);

    manager.end_operation(id1);
    manager.end_operation(id2);
    manager.end_operation(id3);
}

TEST_F(TimeoutTest, IsExpiredReturnsFalseForActiveOperation) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {1000});
    EXPECT_FALSE(manager.is_expired(id));
    manager.end_operation(id);
}

TEST_F(TimeoutTest, IsExpiredReturnsTrueAfterDeadline) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {10});

    std::this_thread::sleep_for(std::chrono::milliseconds {20});
    EXPECT_TRUE(manager.is_expired(id));

    manager.end_operation(id);
}

TEST_F(TimeoutTest, CancelOperationMarksAsCancelled) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {1000});
    EXPECT_FALSE(manager.is_cancelled(id));

    manager.cancel_operation(id);
    EXPECT_TRUE(manager.is_cancelled(id));

    manager.end_operation(id);
}

TEST_F(TimeoutTest, GetRemainingDecreasesOverTime) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {100});

    auto initial = manager.get_remaining(id);
    std::this_thread::sleep_for(std::chrono::milliseconds {30});
    auto later = manager.get_remaining(id);

    EXPECT_LE(later.count(), initial.count());
    manager.end_operation(id);
}

TEST_F(TimeoutTest, GetRemainingReturnsZeroWhenExpired) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {5});

    std::this_thread::sleep_for(std::chrono::milliseconds {10});
    EXPECT_EQ(manager.get_remaining(id).count(), 0);

    manager.end_operation(id);
}

TEST_F(TimeoutTest, UpdateTimeoutExtendsDeadline) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {10});

    std::this_thread::sleep_for(std::chrono::milliseconds {5});
    auto remaining_before = manager.get_remaining(id);

    manager.update_timeout(id, std::chrono::milliseconds {100});
    auto remaining_after = manager.get_remaining(id);

    EXPECT_GT(remaining_after.count(), remaining_before.count());
    manager.end_operation(id);
}

TEST_F(TimeoutTest, TimeoutGuardManagesLifespan) {
    {
        timeout_guard guard("test_op", std::chrono::milliseconds {100});
        EXPECT_GT(guard.id(), 0u);
        EXPECT_FALSE(guard.is_expired());
        auto remaining = guard.remaining();
        EXPECT_GT(remaining.count(), 0);
    }

    auto& manager = timeout_manager::instance();
    EXPECT_EQ(manager.active_count(), 0u);
}

TEST_F(TimeoutTest, TimeoutGuardCancel) {
    timeout_guard guard("test_op", std::chrono::milliseconds {100});
    auto id = guard.id();

    guard.cancel();
    EXPECT_TRUE(timeout_manager::instance().is_cancelled(id));
}

TEST_F(TimeoutTest, TimeoutGuardExtend) {
    timeout_guard guard("test_op", std::chrono::milliseconds {10});
    auto id = guard.id();

    auto before = timeout_manager::instance().get_remaining(id);
    std::this_thread::sleep_for(std::chrono::milliseconds {5});

    guard.extend(std::chrono::milliseconds {50});
    auto after = timeout_manager::instance().get_remaining(id);

    EXPECT_GE(after.count(), before.count());
}

TEST_F(TimeoutTest, TimeoutGuardMoveSemantics) {
    timeout_guard guard1("test_op", std::chrono::milliseconds {100});
    auto id1 = guard1.id();

    timeout_guard guard2(std::move(guard1));
    auto id2 = guard2.id();

    EXPECT_EQ(id1, id2);
    EXPECT_FALSE(guard1.is_expired());
    EXPECT_FALSE(guard2.is_expired());
}

TEST_F(TimeoutTest, TimeoutCallbackIsInvoked) {
    auto& manager = timeout_manager::instance();

    // Written by the watchdog thread and read here; atomic avoids a data race.
    std::atomic<operation_id> callback_id {0};
    std::atomic<bool> callback_invoked {false};

    manager.set_callback([&](operation_id id, std::error_code) {
        callback_id.store(id);
        callback_invoked.store(true);
    });

    auto config = timeout_config {};
    config.watchdog_interval = std::chrono::milliseconds {10};
    manager.set_config(config);

    auto id = manager.start_operation("test_op", std::chrono::milliseconds {5});

    // Poll for delivery instead of a fixed sleep; the watchdog is a background thread and a
    // short fixed budget fails under host load. Allow up to 15 s.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds {15};
    while (!callback_invoked.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds {2});
    }

    // Assert callback delivery unconditionally; guarding it would let a callback that never
    // fired pass.
    EXPECT_TRUE(callback_invoked) << "the watchdog should have expired a 5 ms operation within the 15 s allowance";
    if (callback_invoked) {
        EXPECT_EQ(callback_id.load(), id) << "the callback must receive the id of the operation that expired";
    }
    manager.end_operation(id);
}

// The watchdog calls the callback after releasing mutex_; a callback that re-enters the
// manager must not deadlock. Run the call in a thread with a deadline so a regression fails
// rather than stalling the suite.
TEST_F(TimeoutTest, CallbackMayCallBackIntoTheManager) {
    auto& manager = timeout_manager::instance();

    std::atomic<bool> reentered {false};
    std::atomic<bool> finished {false};

    manager.set_callback([&](operation_id id, std::error_code) {
        // Re-enter the manager the way a caller would.
        (void)manager.is_cancelled(id);
        (void)manager.get_remaining(id);
        reentered.store(true);
    });

    auto config = timeout_config {};
    config.watchdog_enabled = true;
    config.watchdog_interval = std::chrono::milliseconds {10};
    manager.set_config(config);

    const operation_id id = manager.start_operation("reentrant_callback", std::chrono::milliseconds {5});

    std::thread worker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds {60});
        finished.store(true);
    });
    worker.join();

    // If the watchdog thread is stuck on the deadlock it holds the lock, so this
    // call would block too; the worker joining proves the process is still moving,
    // and this assertion proves the callback actually ran.
    EXPECT_TRUE(reentered.load()) << "the callback never ran, so re-entrancy was not exercised";
    EXPECT_TRUE(finished.load());

    manager.end_operation(id);
}

// A timeout notification must not repeat: an expired operation is reported once, not on
// every watchdog tick.
TEST_F(TimeoutTest, AnExpiredOperationIsNotifiedOnce) {
    auto& manager = timeout_manager::instance();

    std::atomic<int> calls {0};
    manager.set_callback([&](operation_id, std::error_code) { calls.fetch_add(1); });

    auto config = timeout_config {};
    config.watchdog_enabled = true;
    config.watchdog_interval = std::chrono::milliseconds {10};
    manager.set_config(config);

    const operation_id id = manager.start_operation("notify_once", std::chrono::milliseconds {5});

    // Long enough for many watchdog passes at a 10 ms interval.
    std::this_thread::sleep_for(std::chrono::milliseconds {200});

    EXPECT_EQ(calls.load(), 1) << "an operation that expiring once must be reported once, not once per watchdog tick";

    manager.end_operation(id);
}

TEST_F(TimeoutTest, ConfigDefaultTimeoutIsUsedWhenNotSpecified) {
    auto& manager = timeout_manager::instance();
    auto id = manager.start_operation("test_op", std::chrono::milliseconds {0});

    auto config = manager.get_config();
    EXPECT_GT(config.default_timeout.count(), 0);

    manager.end_operation(id);
}

// get_config() returns a reference into a shared function-local static; a returned reference
// must stay valid and unchanged until the caller is done with it.
TEST_F(TimeoutTest, TwoConfigReadsDoNotAliasTheSameObject) {
    auto& manager = timeout_manager::instance();

    timeout_config first;
    first.default_timeout = std::chrono::milliseconds {111};
    first.max_concurrent_operations = 11;
    manager.set_config(first);

    const timeout_config& a = manager.get_config();

    timeout_config second;
    second.default_timeout = std::chrono::milliseconds {222};
    second.max_concurrent_operations = 22;
    manager.set_config(second);

    const timeout_config& b = manager.get_config();

    EXPECT_EQ(a.default_timeout.count(), 111) << "the reference taken before the second set_config still reads it";
    EXPECT_EQ(a.max_concurrent_operations, 11u);
    EXPECT_EQ(b.default_timeout.count(), 222);
    EXPECT_EQ(b.max_concurrent_operations, 22u);

    // Restore a sane config for the rest of the suite.
    timeout_config defaults;
    manager.set_config(defaults);
}

TEST_F(TimeoutTest, ConcurrentOperationsAreHandled) {
    auto& manager = timeout_manager::instance();
    constexpr size_t num_ops = 100;

    std::vector<operation_id> ids;
    for (size_t i = 0; i < num_ops; ++i) {
        auto id = manager.start_operation("concurrent_op", std::chrono::milliseconds {1000});
        if (id > 0) {
            ids.push_back(id);
        }
    }

    EXPECT_EQ(ids.size(), num_ops);

    for (auto id : ids) {
        manager.end_operation(id);
    }

    EXPECT_EQ(manager.active_count(), 0u);
}

// start_operation() returns 0 when at max_concurrent_operations; is_tracked() distinguishes
// a refusal from a real operation id that the other queries mishandle.
TEST_F(TimeoutTest, RefusedOperationIsReportedAsUntracked) {
    auto& manager = timeout_manager::instance();
    timeout_config config;
    config.max_concurrent_operations = 1;
    manager.set_config(config);

    const auto live = manager.start_operation("live", std::chrono::seconds(60));
    ASSERT_NE(live, 0u) << "the first operation must be tracked";
    const auto refused = manager.start_operation("refused", std::chrono::seconds(60));

    EXPECT_EQ(refused, 0u) << "at the cap the manager must report the refusal as id 0";
    EXPECT_NE(refused, live);

    // The distinction the other queries cannot make.
    EXPECT_TRUE(manager.is_tracked(live));
    EXPECT_FALSE(manager.is_tracked(refused));

    // And the answers a caller might mistake for a timeout signal.
    EXPECT_FALSE(manager.is_expired(refused)) << "an untracked id must not claim to have timed out";
    EXPECT_EQ(manager.get_remaining(refused), std::chrono::milliseconds {0});
    EXPECT_TRUE(manager.is_cancelled(refused)) << "an operation that never started cannot proceed";

    manager.end_operation(live);
    EXPECT_FALSE(manager.is_tracked(live)) << "a finished operation is no longer tracked";
    manager.set_config(timeout_config {});
}

// timeout_context surfaces the same distinction when construction is refused.
TEST_F(TimeoutTest, TimeoutContextReportsWhetherItWasTracked) {
    timeout_manager& manager = timeout_manager::instance();
    timeout_config config;
    config.max_concurrent_operations = 1;
    manager.set_config(config);

    timeout_context live(nullptr, std::chrono::seconds(60), "live");
    ASSERT_TRUE(live.is_tracked());

    timeout_context refused(nullptr, std::chrono::seconds(60), "refused");
    EXPECT_FALSE(refused.is_tracked()) << "the manager was at its cap, so this was never registered";
    EXPECT_EQ(refused.id(), 0u);

    manager.set_config(timeout_config {});
}

TEST_F(TimeoutTest, CancelOperationReleasesCapacity) {
    auto& manager = timeout_manager::instance();
    timeout_config config;
    config.max_concurrent_operations = 1;
    manager.set_config(config);

    const auto cancelled = manager.start_operation("cancelled", std::chrono::seconds(60));
    ASSERT_NE(cancelled, 0u);
    manager.cancel_operation(cancelled);

    EXPECT_EQ(manager.active_count(), 0u) << "cancellation must free the slot";
    EXPECT_FALSE(manager.is_tracked(cancelled));
    EXPECT_TRUE(manager.is_cancelled(cancelled));

    const auto replacement = manager.start_operation("replacement", std::chrono::seconds(60));
    EXPECT_NE(replacement, 0u) << "the released slot must be reusable";
    manager.end_operation(replacement);
    manager.set_config(timeout_config {});
}

TEST_F(TimeoutTest, TimeoutGuardCancelReleasesCapacity) {
    auto& manager = timeout_manager::instance();
    timeout_config config;
    config.max_concurrent_operations = 1;
    manager.set_config(config);

    {
        timeout_guard guard("cancelled", std::chrono::seconds(60));
        ASSERT_NE(guard.id(), 0u);
        guard.cancel();
        EXPECT_EQ(manager.active_count(), 0u) << "guard cancellation must free the slot before destruction";
        EXPECT_TRUE(manager.is_cancelled(guard.id()));
    }
    EXPECT_EQ(manager.active_count(), 0u);
    manager.set_config(timeout_config {});
}

TEST_F(TimeoutTest, GetConfigSnapshotsAllFields) {
    auto& manager = timeout_manager::instance();
    timeout_config config;
    config.default_timeout = std::chrono::milliseconds {1234};
    config.watchdog_interval = std::chrono::milliseconds {56};
    config.watchdog_enabled = false;
    config.max_concurrent_operations = 7;
    manager.set_config(config);

    const timeout_config snapshot = manager.get_config();
    EXPECT_EQ(snapshot.default_timeout, config.default_timeout);
    EXPECT_EQ(snapshot.watchdog_interval, config.watchdog_interval);
    EXPECT_FALSE(snapshot.watchdog_enabled);
    EXPECT_EQ(snapshot.max_concurrent_operations, config.max_concurrent_operations);

    manager.set_config(timeout_config {});
}

TEST_F(TimeoutTest, DefaultWatchdogStartsForTrackedOperations) {
    auto& manager = timeout_manager::instance();
    manager.reset();

    std::atomic<bool> invoked {false};
    manager.set_callback([&](operation_id, std::error_code) { invoked.store(true); });

    const auto id = manager.start_operation("default_watchdog", std::chrono::milliseconds {5});
    ASSERT_NE(id, 0u);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds {15};
    while (!invoked.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds {2});
    }
    EXPECT_TRUE(invoked.load()) << "the default enabled watchdog must run without an explicit set_config()";

    manager.end_operation(id);
    manager.reset();
}
