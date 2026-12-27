#include <cuda/preemption/preemption_handler.h>

#include "test_temp_paths.h"

#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace nova::preemption::test {

    namespace {

        // Wait for the detached shutdown thread to reach Complete (bounded so a bug
        // doesn't hang the suite).
        void wait_complete(ShutdownCoordinator& c) {
            for (int i = 0; i < 2000 && !c.is_shutdown_complete(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

    }  // namespace

    // ShutdownCoordinator and PreemptionManager are process singletons. The
    // coordinator's shutdown_in_progress stays true after a request_shutdown
    // completes until ::shutdown() resets it, so every test that drives
    // request_shutdown MUST finish with wait_complete + coordinator.shutdown() to
    // leave the singleton reusable for the next test.

    TEST(PreemptionHandlerTest, RemainingTimeoutReportsBudgetWhenIdle) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        // Idle: the full configured budget, not a stale decremented value.
        EXPECT_EQ(c.get_remaining_timeout(), std::chrono::seconds(5));
        EXPECT_EQ(c.is_shutdown_in_progress(), false);
    }

    TEST(PreemptionHandlerTest, RemainingTimeoutCountsDownDuringShutdown) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds(3);
        c.initialize(cfg);

        c.request_shutdown(SIGTERM);
        const auto initial = c.get_remaining_timeout().count();
        ASSERT_GE(initial, 0);
        ASSERT_LE(initial, 3);

        // The remaining budget must count down, not stay frozen.
        std::this_thread::sleep_for(std::chrono::milliseconds(2100));
        const auto later = c.get_remaining_timeout().count();
        EXPECT_LT(later, initial) << "timeout must actually count down";
        EXPECT_GE(later, 0);

        wait_complete(c);
        c.shutdown();  // leave the singleton reusable
    }

    TEST(PreemptionHandlerTest, CheckpointCoordinatedRunsCallback) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        std::atomic<bool> ran {false};
        c.set_checkpoint_callback([&]() {
            ran.store(true);
            return true;
        });

        EXPECT_TRUE(c.checkpoint_coordinated()) << "callback success must report a successful checkpoint";
        EXPECT_TRUE(ran.load());
    }

    // set_stage_callback must synchronize callback access with the worker thread (TSan
    // checks the race; an ordinary build checks phases still run).
    TEST(PreemptionHandlerTest, StageCallbackIsSafeToReplaceWhileShutdownRuns) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        std::atomic<int> fired {0};
        c.set_stage_callback([&fired](ShutdownPhase) { fired.fetch_add(1); });

        std::atomic<bool> stop {false};
        std::thread registrar([&c, &stop] {
            while (!stop.load(std::memory_order_relaxed)) {
                c.set_stage_callback([](ShutdownPhase) {});
                c.set_stage_callback(nullptr);
            }
        });

        for (int i = 0; i < 20; ++i) {
            c.begin_graceful_shutdown();
            c.finalize_shutdown();
        }

        stop.store(true, std::memory_order_relaxed);
        registrar.join();
        c.set_stage_callback(nullptr);

        // finalize_shutdown() leaves the singleton marked complete, which a later case reads. The
        // file's convention for request_shutdown() is wait_complete + shutdown(); these phases set
        // the same flag, so the same reset is owed.
        c.shutdown();

        // Reaching here means the phases ran to completion against a callback being replaced.
        SUCCEED() << "three shutdown phases survived 20 rounds against a re-registering thread";
    }

    TEST(PreemptionHandlerTest, CheckpointCoordinatedReportsMissingCallback) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        // Checkpoint-on-shutdown without a save callback must report misconfiguration.
        c.set_checkpoint_callback(nullptr);
        EXPECT_FALSE(c.checkpoint_coordinated());
    }

    TEST(PreemptionHandlerTest, CheckpointCoordinatedReportsCallbackFailure) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        std::atomic<bool> ran {false};
        c.set_checkpoint_callback([&]() {
            ran.store(true);
            return false;
        });

        EXPECT_FALSE(c.checkpoint_coordinated()) << "a failed durable save must not be reported as success";
        EXPECT_TRUE(ran.load());
    }

    TEST(PreemptionHandlerTest, CheckpointSkippedWhenDisabled) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        std::atomic<bool> ran {false};
        c.set_checkpoint_callback([&]() {
            ran.store(true);
            return true;
        });

        EXPECT_TRUE(c.checkpoint_coordinated());  // nothing requested — OK
        EXPECT_FALSE(ran.load()) << "disabled checkpointing must not invoke the save";
    }

    TEST(PreemptionHandlerTest, ShutdownRefusesResetWhileMidFlight) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(30);
        c.initialize(cfg);

        // Blocking callback parks the worker in checkpoint_coordinated for a deterministic
        // window; the worker is joined, not detached.
        c.set_checkpoint_callback([]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            return true;
        });

        c.request_shutdown(SIGTERM);

        // Wait for get_phase() != Idle, not is_shutdown_in_progress(): in_progress is published
        // before the worker starts.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (c.get_phase() == ShutdownPhase::Idle && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_NE(c.get_phase(), ShutdownPhase::Idle) << "the shutdown worker never left Idle within the allowance";

        // reset_for_testing must refuse while a shutdown is in flight.
        c.shutdown();
        EXPECT_TRUE(c.is_shutdown_in_progress()) << "reset must be refused while a shutdown thread is finalizing";
        EXPECT_NE(c.get_phase(), ShutdownPhase::Idle);

        wait_complete(c);
        c.shutdown();  // completed — the reset is now permitted
        EXPECT_FALSE(c.is_shutdown_in_progress());
    }

    TEST(PreemptionHandlerTest, ResumeValidatorReportsMissingManifest) {
        // ResumeValidator::validate_checkpoint on a nonexistent dir must return a clean
        // invalid result.
        ResumeValidator& v = ResumeValidator::instance();
        v.set_checkpoint_dir("/nonexistent/nova/ckpt");
        auto result = v.validate_checkpoint("/nonexistent/nova/ckpt");
        EXPECT_FALSE(result.is_valid);
        EXPECT_EQ(result.error_message, "Checkpoint manifest not found");
        EXPECT_FALSE(v.recover_state("/nonexistent/nova/ckpt"));
        EXPECT_EQ(v.get_latest_checkpoint_path(), "/nonexistent/nova/ckpt");
    }

    // Checkpoint validation must report malformed manifests instead of throwing from std::stoi.
    TEST(PreemptionHandlerTest, MalformedManifestIsReportedNotThrown) {
        struct Case {
            const char* label;
            const char* manifest;
        };
        const Case cases[] = {
            {"empty", ""},
            {"version only", "1\n"},
            {"non-numeric step", "1\nnot-a-number\n"},
            {"step past an int", "1\n99999999999999999999\n"},
            {"negative step", "1\n-5\n"},
            {"step then garbage", "1\n42abc\n"},
        };

        ResumeValidator& v = ResumeValidator::instance();
        const std::string root = nova::test::temp_path("nova-preemption-manifest", "");
        std::filesystem::remove_all(root);
        int index = 0;
        for (const auto& c : cases) {
            const std::string dir = root + "-case" + std::to_string(index++);
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            std::ofstream(dir + "/manifest.txt") << c.manifest;
            std::ofstream(dir + "/model.bin", std::ios::binary) << "weights";
            std::ofstream(dir + "/optimizer.bin", std::ios::binary) << "state";

            // Neither throwing nor reporting the checkpoint as usable.
            nova::preemption::ResumeValidator::ValidationResult result;
            EXPECT_NO_THROW(result = v.validate_checkpoint(dir)) << "validate_checkpoint threw on a " << c.label << " manifest";
            EXPECT_FALSE(result.is_valid) << c.label << " was accepted as a resumable checkpoint";
            EXPECT_FALSE(result.error_message.empty()) << c.label << " was rejected without saying why";
            EXPECT_EQ(result.checkpoint_step, -1) << c.label << " left a step a caller could resume from";

            // The two wrappers must inherit the rejection rather than throwing.
            EXPECT_NO_THROW({ EXPECT_FALSE(v.recover_state(dir)); }) << "recover_state threw on a " << c.label << " manifest";
            nova::preemption::ResumeValidator::RecoveryResult recovery;
            EXPECT_NO_THROW(recovery = v.attempt_recovery(dir)) << "attempt_recovery threw on a " << c.label << " manifest";
            EXPECT_FALSE(recovery.success) << c.label << " was recovered from";
        }
    }

    // A well-formed manifest must still be accepted, or the rejection above is just a wall.
    TEST(PreemptionHandlerTest, WellFormedManifestIsAccepted) {
        ResumeValidator& v = ResumeValidator::instance();
        const std::string dir = nova::test::temp_path("nova-preemption-valid", "");
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        // The layout CheckpointManager::save() writes: version, step, timestamp, counts.
        std::ofstream(dir + "/manifest.txt") << "1\n42\n1700000000000000000\n3\n2";
        std::ofstream(dir + "/model.bin", std::ios::binary) << "weights";
        std::ofstream(dir + "/optimizer.bin", std::ios::binary) << "state";

        const auto result = v.validate_checkpoint(dir);
        EXPECT_TRUE(result.is_valid);
        EXPECT_EQ(result.checkpoint_step, 42);
        EXPECT_TRUE(result.has_model_state);
        EXPECT_TRUE(result.has_optimizer_state);
        EXPECT_TRUE(v.recover_state(dir));

        const auto recovery = v.attempt_recovery(dir);
        EXPECT_TRUE(recovery.success);
        EXPECT_EQ(recovery.recovered_step, 42);
    }

    // Checkpoint files must be non-empty; zero-length model/optimizer files are invalid.
    TEST(PreemptionHandlerTest, EmptyStateFilesAreNotResumableState) {
        ResumeValidator& v = ResumeValidator::instance();
        const std::string dir = nova::test::temp_path("nova-preemption-empty-state", "");
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::ofstream(dir + "/manifest.txt") << "1\n42\n";
        std::ofstream(dir + "/model.bin", std::ios::binary);      // 0 bytes
        std::ofstream(dir + "/optimizer.bin", std::ios::binary);  // 0 bytes

        const auto result = v.validate_checkpoint(dir);
        EXPECT_FALSE(result.is_valid) << "two empty state files are not a checkpoint";
        EXPECT_FALSE(result.has_model_state);
        EXPECT_FALSE(result.has_optimizer_state);
        EXPECT_FALSE(v.recover_state(dir));

        // One non-empty side is still not a complete checkpoint.
        std::ofstream(dir + "/model.bin", std::ios::binary) << "weights";
        const auto partial = v.validate_checkpoint(dir);
        EXPECT_FALSE(partial.is_valid);
        EXPECT_TRUE(partial.has_model_state);
        EXPECT_FALSE(partial.has_optimizer_state);
    }

    // get_status() must not dereference a null signal_handler before initialize().
    TEST(PreemptionHandlerTest, GetStatusBeforeInitializeReportsUninitialized) {
        // Called before any initialize() in this process. The singleton is shared with other
        // cases, so this is only a meaningful regression probe when it has not been set up;
        // either way it must not dereference null.
        PreemptionManager& m = PreemptionManager::instance();
        nova::preemption::PreemptionManager::Status status;
        EXPECT_NO_THROW(status = m.get_status());
        EXPECT_FALSE(status.shutdown_in_progress);
        EXPECT_FALSE(status.shutdown_complete);
    }

    TEST(PreemptionHandlerTest, ManagerForwardsCheckpointCallback) {
        // End-to-end through the management seam (no real signal needed): the
        // callback registered on PreemptionManager must reach the coordinator's
        // checkpoint_on_shutdown path during a triggered shutdown.
        PreemptionManager& m = PreemptionManager::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(5);

        m.initialize(cfg);
        EXPECT_TRUE(m.get_status().preemption_handlers_installed);

        std::atomic<bool> ran {false};
        m.set_checkpoint_callback([&]() {
            ran.store(true);
            return true;
        });

        m.on_preemption_signal(SIGTERM);

        wait_complete(ShutdownCoordinator::instance());
        EXPECT_TRUE(ran.load()) << "the manager-registered save must run";
        EXPECT_TRUE(ShutdownCoordinator::instance().is_shutdown_complete());

        m.shutdown();
        ShutdownCoordinator::instance().shutdown();  // leave the singleton reusable

        // shutdown() must drop callbacks so this stack-capturing lambda is not invoked later.
        m.set_checkpoint_callback(nullptr);
    }

    TEST(PreemptionHandlerTest, ShutdownDropsCallbacksBeforeReinitialize) {
        PreemptionManager& m = PreemptionManager::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = true;
        cfg.shutdown_timeout = std::chrono::seconds(5);

        m.initialize(cfg);
        std::atomic<int> preemption_calls {0};
        std::atomic<int> checkpoint_calls {0};
        m.set_preemption_callback([&](int) { preemption_calls.fetch_add(1); });
        m.set_checkpoint_callback([&] {
            checkpoint_calls.fetch_add(1);
            return true;
        });
        m.shutdown();

        m.initialize(cfg);
        m.on_preemption_signal(SIGTERM);
        wait_complete(ShutdownCoordinator::instance());
        EXPECT_EQ(preemption_calls.load(), 0) << "shutdown must drop the previous preemption callback";
        EXPECT_EQ(checkpoint_calls.load(), 0) << "reinitialize must not resurrect a stale checkpoint callback";

        m.shutdown();
        ShutdownCoordinator::instance().shutdown();
    }

    // The shutdown worker is a joined member; the singleton must support repeated shutdown
    // rounds (request, complete, reset, request again).
    TEST(PreemptionHandlerTest, ConsecutiveShutdownRoundsDoNotTerminate) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds {5};
        c.initialize(cfg);

        for (int round = 0; round < 3; ++round) {
            EXPECT_NO_THROW(c.request_shutdown(15)) << "round " << round << " terminated instead of starting a worker";
            wait_complete(c);
            EXPECT_TRUE(c.is_shutdown_complete()) << "round " << round << " never reached Complete";
            c.shutdown();  // reset so the next round can start
        }
    }

    // The stage callback sequence must match Signaling -> Checkpointing -> Finalizing -> Complete.
    TEST(PreemptionHandlerTest, ShutdownWalksEveryPhaseInOrder) {
        auto& coordinator = ShutdownCoordinator::instance();
        coordinator.shutdown();  // start from Idle in case another case left it mid-flight

        std::mutex seen_mutex;
        std::vector<ShutdownPhase> seen;
        coordinator.set_stage_callback([&](ShutdownPhase phase) {
            std::lock_guard lock(seen_mutex);
            seen.push_back(phase);
        });

        ShutdownConfig config;
        config.coordinated_checkpoint = false;
        coordinator.initialize(config);
        coordinator.request_shutdown(0);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (coordinator.get_phase() != ShutdownPhase::Complete && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_EQ(coordinator.get_phase(), ShutdownPhase::Complete) << "the shutdown worker did not reach Complete";

        std::lock_guard lock(seen_mutex);
        const std::vector<ShutdownPhase> expected {ShutdownPhase::Signaling, ShutdownPhase::Checkpointing, ShutdownPhase::Finalizing};
        EXPECT_EQ(seen, expected) << "the worker skipped a phase or ran them out of order";

        coordinator.set_stage_callback(nullptr);
        coordinator.shutdown();
    }

    TEST(PreemptionHandlerTest, ConcurrentShutdownRequestsStartOnlyOneWorker) {
        ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();
        coordinator.shutdown();

        ShutdownConfig config;
        config.checkpoint_on_shutdown = false;
        config.shutdown_timeout = std::chrono::seconds {5};

        for (int round = 0; round < 20; ++round) {
            coordinator.initialize(config);
            std::atomic<int> signaling_calls {0};
            coordinator.set_stage_callback([&signaling_calls](ShutdownPhase phase) {
                if (phase == ShutdownPhase::Signaling) {
                    signaling_calls.fetch_add(1, std::memory_order_relaxed);
                }
            });

            std::atomic<int> ready {0};
            auto request = [&]() {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (ready.load(std::memory_order_acquire) < 2) {
                    std::this_thread::yield();
                }
                coordinator.request_shutdown(SIGTERM);
            };
            std::thread first(request);
            std::thread second(request);
            first.join();
            second.join();

            wait_complete(coordinator);
            ASSERT_TRUE(coordinator.is_shutdown_complete()) << "round " << round << " did not reach Complete";
            EXPECT_EQ(signaling_calls.load(std::memory_order_relaxed), 1) << "round " << round << " started more than one shutdown worker";
            coordinator.shutdown();
        }
        coordinator.set_stage_callback(nullptr);
    }

    TEST(PreemptionHandlerTest, PreemptionCallbacksSurviveConcurrentReplacementAndDispatch) {
        PreemptionManager& manager = PreemptionManager::instance();
        manager.shutdown();
        ShutdownCoordinator::instance().shutdown();

        ShutdownConfig config;
        config.checkpoint_on_shutdown = false;
        config.shutdown_timeout = std::chrono::seconds {5};
        manager.initialize(config);

        std::atomic<bool> stop {false};
        std::thread replacer([&] {
            while (!stop.load(std::memory_order_acquire)) {
                manager.set_preemption_callback([](int) {});
                manager.set_checkpoint_callback(nullptr);
                manager.set_checkpoint_callback([] { return true; });
            }
        });

        for (int i = 0; i < 200; ++i) {
            manager.on_preemption_signal(SIGTERM);
        }

        wait_complete(ShutdownCoordinator::instance());
        stop.store(true, std::memory_order_release);
        replacer.join();

        manager.set_preemption_callback(nullptr);
        manager.set_checkpoint_callback(nullptr);
        manager.shutdown();
        ShutdownCoordinator::instance().shutdown();
    }

    // extend_timeout() must reject negative values rather than shrinking the budget, and report
    // whether the budget changed.
    TEST(PreemptionHandlerTest, ExtendTimeoutOnlyGrowsTheBudget) {
        ShutdownCoordinator& c = ShutdownCoordinator::instance();
        ShutdownConfig cfg;
        cfg.checkpoint_on_shutdown = false;
        cfg.shutdown_timeout = std::chrono::seconds(5);
        c.initialize(cfg);

        // extend_timeout() only has an effect during a shutdown: request_shutdown() resets the
        // budget to the configured value, discarding calls made while idle.
        c.request_shutdown(SIGTERM);
        EXPECT_TRUE(c.extend_timeout(std::chrono::seconds(10)));
        EXPECT_GT(c.get_remaining_timeout().count(), 5) << "10s were added to a 5s budget mid-shutdown";

        const auto remaining = c.get_remaining_timeout();
        EXPECT_FALSE(c.extend_timeout(std::chrono::seconds(1) - remaining)) << "a negative extension must be refused, not applied";
        EXPECT_GE(c.get_remaining_timeout().count(), remaining.count() - 1) << "a refused extension must not shrink the budget";
        EXPECT_FALSE(c.extend_timeout(std::chrono::seconds(0)));

        wait_complete(c);
        c.shutdown();
    }

}  // namespace nova::preemption::test
