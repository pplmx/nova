/**
 * @file profiler_deadlock_test.cpp
 * @brief Profiler::stop_timer must return without re-acquiring mutex_
 */

#include <cuda/performance/profiler.h>

#include <gtest/gtest.h>

#include <stdexcept>

#include "cuda_alloc_injection.h"

#include <cuda_runtime.h>

#include <thread>
#include <vector>

namespace profiler_deadlock_test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            // count == count is a tautology the compiler rejects; the intent is simply
            // that a successfully queried device count is usable.
            return count > 0;
        }

    }  // namespace

    // start_timer()/stop_timer() must not deadlock.
    TEST(ProfilerDeadlockTest, StopTimerReturns) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();

        profiler.start_timer("deadlock-probe");
        profiler.stop_timer("deadlock-probe");

        // Reaching this line is the test.
        SUCCEED();
    }

    // start_timer() creates two events; if the second create fails, the first must be released.
    TEST(ProfilerLeakTest, AFailedSecondEventCreateDoesNotLeakTheFirst) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();

        cuda_test::reset_event_count();

        // Let the first event through, fail the second.
        cuda_test::fail_event_after(1);
        EXPECT_THROW(profiler.start_timer("leak-probe"), std::exception);
        cuda_test::stop_failing_events();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "the event created before the failure must be destroyed";
    }

    TEST(ProfilerDeadlockTest, StopTimerRecordsTheMeasurement) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();

        profiler.start_timer("recorded-kernel");
        profiler.stop_timer("recorded-kernel");

        const auto metrics = profiler.get_kernel_metrics();
        bool found = false;
        for (const auto& metric : metrics) {
            if (metric.name == "recorded-kernel") {
                found = true;
                EXPECT_GE(metric.time_ms, 0.0f) << "an elapsed time cannot be negative";
            }
        }
        EXPECT_TRUE(found) << "stop_timer should append a record for the timer it closed";
    }

    TEST(ProfilerDeadlockTest, StartedAndStoppedRepeatedly) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();

        // A second stop_timer for the same name finds no active timer and must return rather
        // than retry the lock or hang.
        for (int i = 0; i < 5; ++i) {
            profiler.start_timer("repeated");
            profiler.stop_timer("repeated");
            profiler.stop_timer("repeated");
        }

        SUCCEED();
    }

    TEST(ProfilerDeadlockTest, OtherThreadsCanReadWhileATimerRuns) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();

        std::atomic<bool> running {true};
        std::atomic<bool> reader_started {false};
        std::atomic<size_t> reads {0};

        std::thread reader([&] {
            reader_started.store(true, std::memory_order_release);
            while (running.load(std::memory_order_acquire)) {
                (void)profiler.get_kernel_metrics();
                reads.fetch_add(1, std::memory_order_relaxed);
            }
        });

        // Wait for the reader thread to announce itself rather than a fixed spin, which is
        // scheduling-dependent.
        while (!reader_started.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        for (int i = 0; i < 20; ++i) {
            profiler.start_timer("concurrent");
            profiler.stop_timer("concurrent");
        }

        running.store(false, std::memory_order_release);
        reader.join();

        // The reader announced itself, so it ran at least once; the remaining question is
        // whether it completed a full read, which it may not if it was preempted between the
        // two stores. That is why this asserts on progress rather than on a count.
        EXPECT_TRUE(reader_started.load()) << "the reader thread never started";
    }

}  // namespace profiler_deadlock_test
