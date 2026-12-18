/**
 * @file singleton_isolation_order_test.cpp
 * @brief The isolated state must not depend on the order tests run in
 *
 * Whatever a test does to a registered singleton, resetting puts it back.
 */

#include <cuda/testing/test_isolation.h>
#include <cuda/observability/timeline.h>
#include <cuda/performance/profiler.h>

#include <gtest/gtest.h>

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
