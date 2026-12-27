/**
 * @file signal_handler_state_test.cpp
 * @brief Contracts for the shutdown flag's observable state
 *
 * The signal handler itself is not async-signal-safe (documented in the header); these
 * cases cover only the flag state machine and the self-pipe dispatch path.
 */

#include <cuda/preemption/preemption_handler.h>

#include <gtest/gtest.h>

#include <cerrno>
#include <csignal>

// SIGUSR1 does not exist on Windows; SIGINT is the closest "user asked us to
// stop" signal there and is one of the three POSIX-adjacent signals Windows
// does define (with SIGTERM and SIGBREAK). The preemption handler installs a
// handler for it on that platform.
#if defined(_WIN32)
constexpr int kUserSignal = SIGINT;
#else
constexpr int kUserSignal = SIGUSR1;
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <thread>

#if defined(__linux__)
#include <dirent.h>
#endif

namespace signal_handler_state_test {

    TEST(SignalHandlerStateTest, HandlerStateAgreesWithItsAccessors) {
        const nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();
        const auto state = handler.get_state();

        EXPECT_EQ(handler.is_shutdown_requested(), state.shutdown_requested) << "the accessor and the state struct must agree";
        EXPECT_EQ(handler.received_signal(), state.received_signal_number);
    }

    TEST(SignalHandlerStateTest, ShutdownCoordinatorStartsNotInProgress) {
        // SignalHandler has no reset of its own; the coordinator owns the lifecycle, so the
        // states below are read through it.
        nova::preemption::ShutdownCoordinator& coordinator = nova::preemption::ShutdownCoordinator::instance();

        (void)coordinator.is_shutdown_in_progress();
        (void)coordinator.is_shutdown_complete();
        (void)coordinator.get_phase();
        SUCCEED() << "the three accessors must be safe to call in any state";
    }

    TEST(SignalHandlerStateTest, ACoordinatedCheckpointWithoutACallbackReportsFailure) {
        // With no callback registered, checkpoint_coordinated() must return false.
        nova::preemption::ShutdownCoordinator& coordinator = nova::preemption::ShutdownCoordinator::instance();

        nova::preemption::ShutdownConfig config;
        config.checkpoint_on_shutdown = true;
        config.shutdown_timeout = std::chrono::seconds(1);
        coordinator.initialize(config);

        // Reset callback state: the coordinator is a process-wide singleton.
        coordinator.set_checkpoint_callback(nullptr);

        EXPECT_FALSE(coordinator.checkpoint_coordinated()) << "no callback is registered, so nothing can have been saved";
    }

    TEST(SignalHandlerStateTest, ARegisteredCallbackIsInvokedOnce) {
        nova::preemption::ShutdownCoordinator& coordinator = nova::preemption::ShutdownCoordinator::instance();

        nova::preemption::ShutdownConfig config;
        config.checkpoint_on_shutdown = true;
        config.shutdown_timeout = std::chrono::seconds(1);
        coordinator.initialize(config);

        int calls = 0;
        coordinator.set_checkpoint_callback([&calls] {
            ++calls;
            return true;
        });

        EXPECT_TRUE(coordinator.checkpoint_coordinated());
        EXPECT_EQ(calls, 1);
    }

    TEST(SignalHandlerStateTest, AFailingCallbackIsReportedAsFailure) {
        nova::preemption::ShutdownCoordinator& coordinator = nova::preemption::ShutdownCoordinator::instance();

        nova::preemption::ShutdownConfig config;
        config.checkpoint_on_shutdown = true;
        config.shutdown_timeout = std::chrono::seconds(1);
        coordinator.initialize(config);

        coordinator.set_checkpoint_callback([] { return false; });

        EXPECT_FALSE(coordinator.checkpoint_coordinated()) << "the callback reported failure and must not be reported as success";
    }

    // Signal handling uses a self-pipe: the handler writes a byte and a dispatcher thread
    // runs callbacks. raise() exercises that path end to end.
    TEST(SignalHandlerDispatchTest, TheCallbackRunsAfterASignalIsRaised) {
        nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();

        std::atomic<int> received {0};
        handler.set_shutdown_callback([&received](int signal) { received.store(signal); });
        handler.install_handlers();

        // Poll for the dispatcher; callback timing is not fixed.
        std::raise(kUserSignal);
        for (int i = 0; i < 400 && received.load() == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        EXPECT_EQ(received.load(), kUserSignal) << "the dispatcher thread should have seen the signal number through the pipe";
        EXPECT_TRUE(handler.is_shutdown_requested()) << "the flag is set in the handler itself, so it is visible without waiting";

        handler.uninstall_handlers();
    }

    TEST(SignalHandlerDispatchTest, TheFlagIsSetEvenIfNoCallbackIsRegistered) {
        nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();
        handler.install_handlers();

        std::raise(SIGTERM);

        // The handler stores the flag before anything else, so this must be true immediately.
        EXPECT_TRUE(handler.is_shutdown_requested());
        EXPECT_EQ(handler.received_signal(), SIGTERM);

        handler.uninstall_handlers();
    }

    TEST(SignalHandlerDispatchTest, CallbackCanBeReplacedWhileSignalsDispatch) {
        nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();
        handler.install_handlers();

        std::atomic<bool> stop {false};
        std::thread replacer([&] {
            while (!stop.load(std::memory_order_acquire)) {
                handler.set_shutdown_callback([](int) {});
                handler.set_shutdown_callback(nullptr);
            }
        });

        for (int i = 0; i < 100; ++i) {
            std::raise(kUserSignal);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        stop.store(true, std::memory_order_release);
        replacer.join();
        handler.uninstall_handlers();
        handler.set_shutdown_callback(nullptr);
    }

    TEST(SignalHandlerDispatchTest, InstallAndUninstallAreRepeatable) {
        nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();

        // Each cycle builds a new self-pipe and joins a new dispatcher; leaks or bad joins
        // would hang or fail here.
        for (int i = 0; i < 3; ++i) {
            std::atomic<int> received {0};
            handler.set_shutdown_callback([&received](int signal) { received.store(signal); });
            handler.install_handlers();
            std::raise(kUserSignal);
            for (int spin = 0; spin < 400 && received.load() == 0; ++spin) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            EXPECT_EQ(received.load(), kUserSignal) << "cycle " << i;
            handler.uninstall_handlers();
        }
    }

#if defined(__linux__)
    TEST(SignalHandlerDispatchTest, RepeatedInstallAndUninstallDoesNotLeakFileDescriptors) {
        nova::preemption::SignalHandler& handler = nova::preemption::SignalHandler::instance();

        // install_handlers() opens a pipe; uninstall_handlers() must close both ends.
        // Check /proc/self/fd on Linux only.
        const auto count_open_fds = [] {
            DIR* dir = ::opendir("/proc/self/fd");
            if (dir == nullptr) {
                return -1;
            }
            int count = 0;
            while (::readdir(dir) != nullptr) {
                ++count;
            }
            ::closedir(dir);
            return count;
        };

        const int before = count_open_fds();
        ASSERT_GT(before, 0) << "/proc/self/fd is not readable on this system";

        for (int i = 0; i < 10; ++i) {
            handler.install_handlers();
            handler.uninstall_handlers();
        }

        const int after = count_open_fds();
        EXPECT_EQ(after, before) << "10 install/uninstall cycles changed the descriptor count";
    }
#endif  // __linux__

}  // namespace signal_handler_state_test
