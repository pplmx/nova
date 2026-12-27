#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <system_error>
#include "cuda/error/timeout_context.hpp"

using namespace nova::error;

class TimeoutPropagationTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Isolate each test from the shared singleton.
        timeout_manager::instance().reset();
    }
};

TEST_F(TimeoutPropagationTest, ChildInheritsParentDeadline) {
    // The child must be handed the parent context to inherit its deadline; a
    // zero timeout then means "use the parent's remaining budget".
    timeout_context parent(nullptr, std::chrono::milliseconds {100});

    std::this_thread::sleep_for(std::chrono::milliseconds {30});

    timeout_context child(&parent, std::chrono::milliseconds {0});
    auto remaining = child.remaining();

    EXPECT_LT(remaining.count(), 100);
    EXPECT_GT(remaining.count(), 0);
}

TEST_F(TimeoutPropagationTest, AnExplicitTimeoutIsHonouredWithoutAParent) {
    auto parent_id = timeout_manager::instance().start_operation("parent", std::chrono::milliseconds {200});

    timeout_context child(nullptr, std::chrono::milliseconds {50});
    auto remaining = child.remaining();

    EXPECT_LT(remaining.count(), 60);

    timeout_manager::instance().end_operation(parent_id);
}

// Effective deadline is min(parent_deadline, start_time + timeout); a child must not outlive
// the parent that bounds it.
TEST_F(TimeoutPropagationTest, AChildIsNeverGrantedMoreTimeThanItsParentHasLeft) {
    timeout_context parent(nullptr, std::chrono::milliseconds {100});
    timeout_context child(&parent, std::chrono::milliseconds {5000});

    EXPECT_LE(child.remaining().count(), parent.remaining().count()) << "a child asking for 5000ms under a parent with 100ms must not receive more than the parent has";
    EXPECT_LE(child.remaining().count(), 100) << "the documented effective deadline is min(parent, own)";
}

TEST_F(TimeoutPropagationTest, AChildExpiresWhenItsParentExpiresEvenWithALongerOwnTimeout) {
    timeout_context parent(nullptr, std::chrono::milliseconds {30});
    timeout_context child(&parent, std::chrono::milliseconds {5000});

    std::this_thread::sleep_for(std::chrono::milliseconds {120});

    EXPECT_TRUE(parent.is_expired()) << "the parent's 30ms must have elapsed";
    EXPECT_TRUE(child.is_expired()) << "the child must not outlive the parent that bounds it";
}

TEST_F(TimeoutPropagationTest, ExpiredParentExpiresChildEvenWithDefaultOrZeroTimeout) {
    timeout_context parent(nullptr, std::chrono::milliseconds {10});
    std::this_thread::sleep_for(std::chrono::milliseconds {30});

    timeout_context inherited(&parent, std::chrono::milliseconds {0});
    timeout_context explicit_timeout(&parent, std::chrono::milliseconds {5000});

    ASSERT_TRUE(parent.is_tracked());
    EXPECT_TRUE(parent.is_expired());
    EXPECT_TRUE(inherited.is_tracked());
    EXPECT_TRUE(inherited.is_expired());
    EXPECT_EQ(inherited.remaining().count(), 0);
    EXPECT_TRUE(explicit_timeout.is_tracked());
    EXPECT_TRUE(explicit_timeout.is_expired());
    EXPECT_EQ(explicit_timeout.remaining().count(), 0);
}

TEST_F(TimeoutPropagationTest, EmptyDeadlineCallbackDoesNotTerminateWatchdog) {
    auto& manager = timeout_manager::instance();
    auto config = timeout_config {};
    config.watchdog_interval = std::chrono::milliseconds {5};
    manager.set_config(config);

    {
        scoped_timeout guard("empty-callback", std::chrono::milliseconds {5});
        guard.context().set_deadline_callback({});
        std::this_thread::sleep_for(std::chrono::milliseconds {30});
    }

    SUCCEED() << "the watchdog must ignore an empty deadline callback";
}

TEST_F(TimeoutPropagationTest, AChildWithAShorterTimeoutStillUsesItsOwn) {
    // A shorter child timeout must not be extended to the parent's budget.
    timeout_context parent(nullptr, std::chrono::milliseconds {5000});
    timeout_context child(&parent, std::chrono::milliseconds {40});

    EXPECT_LE(child.remaining().count(), 50) << "the child's own, shorter timeout must win";
}

TEST_F(TimeoutPropagationTest, CallbackInvokedOnTimeout) {
    // Delivered on the watchdog thread and read here; atomic avoids a data race.
    std::atomic<bool> callback_invoked {false};

    auto& manager = timeout_manager::instance();
    manager.set_callback([&](operation_id, std::error_code) { callback_invoked = true; });

    // Callbacks are only delivered by the watchdog loop, so enable it.
    auto config = timeout_config {};
    config.watchdog_interval = std::chrono::milliseconds {10};
    manager.set_config(config);

    const auto id = manager.start_operation("test", std::chrono::milliseconds {5});

    // Wait for the callback condition; delivery depends on the watchdog thread being scheduled.
    const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds {5};
    while (!callback_invoked.load() && std::chrono::steady_clock::now() < wait_until) {
        std::this_thread::sleep_for(std::chrono::milliseconds {5});
    }

    EXPECT_TRUE(callback_invoked.load()) << "the registered callback should have fired for a 5 ms deadline";
    manager.end_operation(id);
}

TEST_F(TimeoutPropagationTest, ScopedTimeoutManagesLifespan) {
    {
        scoped_timeout guard("test", std::chrono::milliseconds {100});
        EXPECT_GT(guard.context().id(), 0u);
    }

    EXPECT_EQ(timeout_manager::instance().active_count(), 0u);
}

TEST_F(TimeoutPropagationTest, SetDeadlineCallbackInvokesOnTimeout) {
    // Written on the watchdog thread and read here; atomic avoids a data race.
    std::atomic<bool> callback_invoked {false};
    std::atomic<operation_id> callback_id {0};

    // Callbacks need the watchdog loop enabled.
    auto& manager = timeout_manager::instance();
    auto config = timeout_config {};
    config.watchdog_interval = std::chrono::milliseconds {10};
    manager.set_config(config);

    {
        scoped_timeout guard("test", std::chrono::milliseconds {10});
        guard.context().set_deadline_callback([&](operation_id id, std::error_code) {
            callback_invoked = true;
            callback_id = id;
        });

        EXPECT_GT(guard.context().id(), 0u);

        // Wait while the operation is still registered; a wait after the guard's scope ends
        // would never observe expiry. Poll for the callback rather than a fixed duration.
        const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds {5};
        while (!callback_invoked.load() && std::chrono::steady_clock::now() < wait_until) {
            std::this_thread::sleep_for(std::chrono::milliseconds {5});
        }
    }

    // Assert callback delivery unconditionally.
    EXPECT_TRUE(callback_invoked.load()) << "the deadline callback should have fired for a 10 ms deadline";
    EXPECT_GT(callback_id.load(), 0u);
}

TEST_F(TimeoutPropagationTest, TimeoutContextIsExpiredAfterTimeout) {
    {
        scoped_timeout guard("test", std::chrono::milliseconds {5});
        EXPECT_FALSE(guard.context().is_expired());

        std::this_thread::sleep_for(std::chrono::milliseconds {10});
        EXPECT_TRUE(guard.context().is_expired());
    }
}

TEST_F(TimeoutPropagationTest, TimeoutContextRemainingDecreases) {
    scoped_timeout guard("test", std::chrono::milliseconds {50});
    auto initial = guard.context().remaining();

    std::this_thread::sleep_for(std::chrono::milliseconds {20});
    auto later = guard.context().remaining();

    EXPECT_LE(later.count(), initial.count());
}

TEST_F(TimeoutPropagationTest, ContextIdIsValid) {
    scoped_timeout guard("test", std::chrono::milliseconds {100});
    EXPECT_GT(guard.context().id(), 0u);

    auto& manager = timeout_manager::instance();
    EXPECT_TRUE(manager.is_tracked(guard.context().id())) << "start_operation() should have registered this operation";
    EXPECT_FALSE(manager.is_expired(guard.context().id())) << "a 100 ms deadline cannot have passed yet";
    EXPECT_GT(manager.get_remaining(guard.context().id()).count(), 0) << "time is left on the deadline";
}

// Deadline callbacks are a single process-wide slot, not per context; a second
// set_deadline_callback() replaces the first. Callbacks filter by op_id so one context does
// not observe another's operation.
TEST_F(TimeoutPropagationTest, OnlyOneDeadlineCallbackCanBeLiveAtATime) {
    auto& manager = timeout_manager::instance();
    auto config = timeout_config {};
    config.watchdog_interval = std::chrono::milliseconds {5};
    config.watchdog_enabled = true;
    manager.set_config(config);

    std::atomic<int> first_calls {0};
    std::atomic<int> second_calls {0};

    {
        scoped_timeout first("first", std::chrono::milliseconds {20});
        first.context().set_deadline_callback([&](operation_id, std::error_code) { ++first_calls; });

        scoped_timeout second("second", std::chrono::milliseconds {20});
        second.context().set_deadline_callback([&](operation_id, std::error_code) { ++second_calls; });

        // Both deadlines pass while both operations are still registered.
        const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds {5};
        while (second_calls.load() == 0 && std::chrono::steady_clock::now() < wait_until) {
            std::this_thread::sleep_for(std::chrono::milliseconds {5});
        }
    }

    EXPECT_GT(second_calls.load(), 0) << "the callback registered last is the one the manager holds";
    EXPECT_EQ(first_calls.load(), 0) << "the first context's callback was replaced, so it never runs";
}
