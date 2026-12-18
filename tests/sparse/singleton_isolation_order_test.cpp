/**
 * @file singleton_isolation_order_test.cpp
 * @brief The isolated state must not depend on the order tests run in
 *
 * Whatever a test does to a registered singleton, resetting puts it back.
 */

#include <cuda/testing/test_isolation.h>
#include <cuda/testing/fp_determinism.h>
#include <cuda/testing/layer_error_injection.h>
#include <cuda/testing/memory_safety.h>
#include <cuda/memory_opt/memory_optimizer.h>
#include <cuda/observability/timeline.h>
#include <cuda/performance/profiler.h>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <cuda_runtime.h>

#include "test_temp_paths.h"

namespace singleton_isolation_order_test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

    }  // namespace

    TEST(SingletonIsolationOrderTest, ResettingRestoresTheProcessIdAnOverrideChanged) {
        // Override the pid, reset through the registry, and require the real one back on the
        // next event.
        cuda::observability::TimelineExporter& exporter = cuda::observability::TimelineExporter::instance();

        exporter.clear();
        exporter.set_process_id(1);

        cuda::testing::reset_all_singletons();

        exporter.record_event("order-probe", "cat", 1);
        const std::string path = nova::test::temp_path("nova_order_probe_", ".json");
        ASSERT_TRUE(exporter.export_to_file(path));

        std::ifstream file(path);
        const std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        file.close();
        std::remove(path.c_str());

        EXPECT_NE(json.find("\"pid\": " + std::to_string(nova::test::process_id()) + ","), std::string::npos) << "the reset should have restored the real pid:\n" << json;
    }

    TEST(SingletonIsolationOrderTest, EveryRegisteredSingletonIsDistinctlyNamed) {
        // Duplicate names replace rather than grow the registry; a distinct name must grow it.
        const size_t before = cuda::testing::registered_singleton_count();
        cuda::testing::register_singleton_resetter("order-probe-unique", [] {});
        EXPECT_EQ(cuda::testing::registered_singleton_count(), before + 1);

        cuda::testing::register_singleton_resetter("order-probe-unique", [] {});
        EXPECT_EQ(cuda::testing::registered_singleton_count(), before + 1) << "the same name twice must not add a second entry";

        // Unregister because the registry outlives this test.
        cuda::testing::unregister_singleton_resetter("order-probe-unique");
        EXPECT_EQ(cuda::testing::registered_singleton_count(), before);
    }

    TEST(SingletonIsolationOrderTest, TheProfilerIsRestoredEvenAfterRepeatedUse) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        for (int i = 0; i < 10; ++i) {
            profiler.record_kernel("order-repeat", static_cast<float>(i));
        }
        ASSERT_FALSE(profiler.get_kernel_metrics().empty());

        cuda::testing::reset_all_singletons();
        EXPECT_TRUE(profiler.get_kernel_metrics().empty());
    }

    // ScopedTestIsolation must be defined and linkable.
    TEST(ScopedTestIsolationTest, ConstructsAndReportsTheActiveGuard) {
        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error) << "with no guard in scope, current() must report rather than construct one as a side effect";

        {
            cuda::testing::ScopedTestIsolation guard;
            EXPECT_EQ(&cuda::testing::ScopedTestIsolation::current(), &guard) << "inside the scope, current() must be the live guard";
        }

        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error) << "after the scope closes, current() must report again";
    }

    TEST(SingletonIsolationOrderTest, ResettingRestoresTestingAndMemoryOptSingletons) {
        auto& fp = cuda::testing::FPDeterminismControl::instance();
        fp.set_level(cuda::testing::DeterminismLevel::GpuToGpu);
        fp.enable_flush_to_zero();
        fp.enable_denormals_are_zero();

        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.enable();
        (void)validator.validate_allocation(nullptr);
        ASSERT_GT(validator.error_count(), 0u);
        validator.disable();

        auto& layer = cuda::testing::LayerAwareErrorInjector::instance();
        layer.disable_layer(cuda::testing::LayerBoundary::Algorithm);

        auto& optimizer = cuda::memory_opt::MemoryOptimizationManager::instance();
        optimizer.enable_checkpoint_compression(false);
        optimizer.enable_defragmentation(false);
        optimizer.set_gradient_accumulation_steps(7);
        optimizer.record_checkpoint_size(100, 50);
        optimizer.record_defragmentation();

        auto& tuner = cuda::memory_opt::AdaptiveMemoryPoolTuner::instance();
        cuda::memory_opt::PoolTuningConfig custom;
        custom.initial_pool_size = 12345;
        tuner.set_config(custom);
        tuner.disable_adaptive_tuning();
        tuner.record_allocation(123);
        tuner.record_allocation_failure();

        auto& compressor = cuda::memory_opt::CheckpointCompressor::instance();
        cuda::memory_opt::CompressionConfig compression;
        compression.enable_compression = false;
        compressor.set_config(compression);

        cuda::testing::reset_all_singletons();

        EXPECT_EQ(fp.level(), cuda::testing::DeterminismLevel::NotGuaranteed);
        EXPECT_FALSE(fp.is_flush_to_zero_enabled());
        EXPECT_FALSE(fp.is_denormals_are_zero_enabled());

        EXPECT_TRUE(validator.is_enabled());
        EXPECT_EQ(validator.tool(), cuda::testing::MemorySafetyTool::PoisonPattern);
        EXPECT_EQ(validator.error_count(), 0u);
        EXPECT_EQ(validator.validation_count(), 0u);

        layer.inject_at_layer(cuda::testing::LayerBoundary::Algorithm, cuda::production::ErrorTarget::Launch, cudaErrorLaunchFailure);
        EXPECT_TRUE(layer.should_inject_at_layer(cuda::testing::LayerBoundary::Algorithm, cuda::production::ErrorTarget::Launch))
            << "reset_all_singletons must restore disabled layers";
        layer.reset_all();

        const auto opt_stats = optimizer.get_stats();
        EXPECT_EQ(opt_stats.original_bytes, 0u);
        EXPECT_EQ(opt_stats.compressed_bytes, 0u);
        EXPECT_EQ(opt_stats.num_defragmentations, 0);
        EXPECT_EQ(opt_stats.gradient_accumulation_buffers, 1u);
        EXPECT_TRUE(opt_stats.compression_enabled);
        EXPECT_TRUE(opt_stats.defragmentation_enabled);

        EXPECT_TRUE(tuner.is_adaptive_enabled());
        const cuda::memory_opt::PoolTuningConfig default_tuning;
        EXPECT_EQ(tuner.suggest_pool_size(), default_tuning.initial_pool_size);
        const auto tuner_stats = tuner.get_stats();
        EXPECT_EQ(tuner_stats.total_allocations, 0u);
        EXPECT_EQ(tuner_stats.num_failures, 0u);

        EXPECT_TRUE(compressor.get_config().enable_compression);
    }

    TEST(ScopedTestIsolationTest, ActiveGuardIsThreadLocal) {
        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error);

        std::mutex mutex;
        std::condition_variable cv;
        bool worker_has_guard = false;
        bool release_worker = false;
        bool worker_saw_itself = false;

        std::thread worker([&] {
            cuda::testing::ScopedTestIsolation guard;
            const bool matched = &cuda::testing::ScopedTestIsolation::current() == &guard;
            {
                std::lock_guard<std::mutex> lock(mutex);
                worker_saw_itself = matched;
                worker_has_guard = true;
            }
            cv.notify_all();
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return release_worker; });
        });

        {
            std::unique_lock<std::mutex> lock(mutex);
            ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds {5}, [&] { return worker_has_guard; }));
        }

        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error) << "a guard active on another thread must not be visible here";

        {
            std::lock_guard<std::mutex> lock(mutex);
            release_worker = true;
        }
        cv.notify_all();
        worker.join();

        EXPECT_TRUE(worker_saw_itself);
        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error);
    }

    TEST(ScopedTestIsolationTest, NestedGuardsRestoreTheOuterGuard) {
        {
            cuda::testing::ScopedTestIsolation outer;
            EXPECT_EQ(&cuda::testing::ScopedTestIsolation::current(), &outer);
            {
                cuda::testing::ScopedTestIsolation inner;
                EXPECT_EQ(&cuda::testing::ScopedTestIsolation::current(), &inner);
            }
            EXPECT_EQ(&cuda::testing::ScopedTestIsolation::current(), &outer) << "destroying the inner guard must restore the outer one";
        }
        EXPECT_THROW(cuda::testing::ScopedTestIsolation::current(), std::logic_error);
    }

}  // namespace singleton_isolation_order_test
