#define NOVA_PROFILING_ENABLED 1
#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include "cuda/performance/profiler.h"

#include "cuda_alloc_injection.h"
#include "test_temp_paths.h"

namespace cuda::performance {

    class ProfilerTest : public ::testing::Test {
    protected:
        void SetUp() override {
            Profiler::instance().reset();
            Profiler::instance().enable();
        }

        void TearDown() override {
            Profiler::instance().disable();
            Profiler::instance().reset();
        }
    };

    // ScopedTimer creates two events before marking valid_; a failure on the second create
    // must release the first because the destructor returns early when !valid_.
    TEST_F(ProfilerTest, ScopedTimerReleasesTheEventItCreatedWhenConstructionFails) {
        // In sanitizer builds no device is visible; skip leak injection.
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        // Verify --wrap injection reaches this code before asserting on it.
        cuda_test::reset_event_count();
        cuda_test::fail_event_after(0);
        cudaEvent_t probe = nullptr;
        const bool injection_works = cudaEventCreate(&probe) != cudaSuccess;
        cuda_test::stop_failing_events();
        if (probe != nullptr) {
            cudaEventDestroy(probe);
        }
        if (!injection_works) {
            GTEST_SKIP() << "cudaEventCreate injection does not reach this translation unit";
        }

        // Under -O3 or sanitizer builds the library call may bypass --wrap, so restrict this
        // check to unoptimised builds.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__) || defined(__OPTIMIZE__)
        GTEST_SKIP() << "cudaEventCreate injection does not reach library-internal calls in this build "
                        "(sanitizer instrumentation or optimisation resolves the symbol past --wrap)";
#endif

        cuda_test::reset_event_count();

        // Let the first create through, fail the second.
        cuda_test::fail_event_after(1);
        EXPECT_THROW(ScopedTimer("kernel", Profiler::instance()), std::exception) << "the second event creation was expected to fail";
        cuda_test::stop_failing_events();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "the first event must be destroyed when the second cannot be created";
    }

    namespace {
        void profile_scoped_two_timers() {
            PROFILE_SCOPED("first");
            PROFILE_SCOPED("second");
        }
    }  // namespace

    TEST_F(ProfilerTest, ProfileScopedMacroSupportsMultipleTimersInOneScope) {
        EXPECT_NO_THROW(profile_scoped_two_timers());
    }

    // record_copy must ignore zero-duration samples instead of accumulating infinity.
    TEST_F(ProfilerTest, BandwidthTrackerIgnoresAZeroDuration) {
        cuda::performance::MemoryBandwidthTracker tracker;

        tracker.record_copy(1000000000, 1.0f);  // 1 GB in 1 ms -> 1000 GB/s
        const float after_real = tracker.get_average_bandwidth();
        EXPECT_TRUE(std::isfinite(after_real));
        EXPECT_NEAR(after_real, 1000.0f, 1.0f);

        // A zero-duration copy must not poison the accumulator. The average halves because the copy
        // still counts towards num_copies_ while contributing no bytes -- the point is that it stays
        // finite and does not add an infinite sample.
        tracker.record_copy(1000000000, 0.0f);
        const float after_zero = tracker.get_average_bandwidth();
        EXPECT_TRUE(std::isfinite(after_zero)) << "a zero-duration copy made the average infinite";
        EXPECT_NEAR(after_zero, 500.0f, 1.0f) << "the zero-duration copy contributed a bandwidth instead of nothing";
    }

    TEST_F(ProfilerTest, EnableDisable) {
        EXPECT_TRUE(Profiler::instance().is_enabled());

        Profiler::instance().disable();
        EXPECT_FALSE(Profiler::instance().is_enabled());

        Profiler::instance().enable();
        EXPECT_TRUE(Profiler::instance().is_enabled());
    }

    TEST_F(ProfilerTest, RecordKernel) {
        Profiler::instance().record_kernel("test_kernel", 1.5f);
        Profiler::instance().record_kernel("test_kernel2", 2.5f);

        auto metrics = Profiler::instance().get_kernel_metrics();
        EXPECT_EQ(metrics.size(), 2);
        EXPECT_EQ(metrics[0].name, "test_kernel");
        EXPECT_EQ(metrics[0].time_ms, 1.5f);
        EXPECT_EQ(metrics[1].name, "test_kernel2");
        EXPECT_EQ(metrics[1].time_ms, 2.5f);
    }

    TEST_F(ProfilerTest, RecordMemoryOp) {
        Profiler::instance().record_memory_op("memcpy_h2d", 1024, 0.5f);

        auto metrics = Profiler::instance().get_kernel_metrics();
        EXPECT_EQ(metrics.size(), 1);
        EXPECT_EQ(metrics[0].name, "memcpy_h2d");
        EXPECT_EQ(metrics[0].bytes_transferred, 1024);
        EXPECT_GT(metrics[0].bandwidth_gbps, 0.0f);
    }

    TEST_F(ProfilerTest, TotalMemoryBandwidthIsInGigabytesPerSecond) {
        auto& profiler = Profiler::instance();
        profiler.reset();
        profiler.record_memory_op("one_gb", 1'000'000'000ULL, 1.0f);
        EXPECT_NEAR(profiler.get_total_memory_bandwidth(), 1000.0f, 1e-3f);

        profiler.record_memory_op("another_gb", 1'000'000'000ULL, 3.0f);
        EXPECT_NEAR(profiler.get_total_memory_bandwidth(), 500.0f, 1e-3f) << "two GB over four ms is 500 GB/s";
    }

    TEST_F(ProfilerTest, RecordCollective) {
        Profiler::instance().record_collective("all_reduce", "NCCL", 2.0f, 4);

        auto metrics = Profiler::instance().get_collective_metrics();
        EXPECT_EQ(metrics.size(), 1);
        EXPECT_EQ(metrics[0].name, "all_reduce");
        EXPECT_EQ(metrics[0].op_type, "NCCL");
        EXPECT_EQ(metrics[0].time_ms, 2.0f);
        EXPECT_EQ(metrics[0].num_ranks, 4);
    }

    TEST_F(ProfilerTest, TotalTime) {
        Profiler::instance().record_kernel("kernel1", 1.0f);
        Profiler::instance().record_kernel("kernel2", 2.0f);
        Profiler::instance().record_kernel("kernel3", 3.0f);

        EXPECT_FLOAT_EQ(Profiler::instance().get_total_kernel_time(), 6.0f);
    }

    TEST_F(ProfilerTest, Reset) {
        Profiler::instance().record_kernel("test", 1.0f);
        EXPECT_EQ(Profiler::instance().get_kernel_metrics().size(), 1);

        Profiler::instance().reset();
        EXPECT_EQ(Profiler::instance().get_kernel_metrics().size(), 0);
        EXPECT_EQ(Profiler::instance().get_collective_metrics().size(), 0);
    }

    TEST_F(ProfilerTest, ExportJson) {
        Profiler::instance().record_kernel("kernel1", 1.5f);
        Profiler::instance().record_collective("allreduce", "NCCL", 2.0f, 2);

        EXPECT_NO_THROW(Profiler::instance().export_json("/tmp/profiler_test.json"));
    }

    // export_json must escape caller-supplied metric names and op_type.
    TEST_F(ProfilerTest, ExportJsonEscapesAMetricNameWithAQuote) {
        auto& profiler = Profiler::instance();
        profiler.reset();

        profiler.record_kernel("matmul\"quoted", 1.5f);
        profiler.record_collective("allreduce\"quoted", "sum\"type", 2.5f, 4);

        const std::string path = nova::test::temp_path("nova_profiler_escape_", ".json");
        ASSERT_NO_THROW(profiler.export_json(path));

        std::ifstream in(path);
        ASSERT_TRUE(in.good()) << "export_json did not create " << path;
        std::ostringstream buffer;
        buffer << in.rdbuf();
        const std::string json = buffer.str();
        in.close();
        std::remove(path.c_str());

        ASSERT_FALSE(json.empty());
        EXPECT_NE(json.find("matmul\\\"quoted"), std::string::npos) << "the kernel name is not escaped:\n" << json;
        EXPECT_NE(json.find("allreduce\\\"quoted"), std::string::npos) << "the collective name is not escaped:\n" << json;
        EXPECT_NE(json.find("sum\\\"type"), std::string::npos) << "the op_type is not escaped:\n" << json;
        EXPECT_EQ(json.find("matmul\"quoted"), std::string::npos) << "an unescaped quote survives:\n" << json;

        std::ifstream file("/tmp/profiler_test.json");
        if (file.good()) {
            std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            file.close();

            EXPECT_TRUE(content.find("\"kernel_metrics\"") != std::string::npos);
            EXPECT_TRUE(content.find("\"collective_metrics\"") != std::string::npos);
        }
    }

}  // namespace cuda::performance
