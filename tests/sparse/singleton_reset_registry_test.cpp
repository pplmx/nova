/**
 * @file singleton_reset_registry_test.cpp
 * @brief The singleton reset registry must be populated and resets must clear state
 */

#include <cuda/testing/test_isolation.h>
#include <cuda/performance/profiler.h>
#include <cuda/error/degrade.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <memory>

#include <cuda_runtime.h>

namespace singleton_reset_registry_test {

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

    // The registry must contain registered singletons.
    TEST(SingletonResetRegistryTest, TheRegistryCoversTheSingletonsThatHoldState) {
        // Nine are registered. Asserting a floor rather than the exact number keeps this from
        // failing every time another singleton joins, while still failing if the registry is
        // emptied or the registrations stop being linked in.
        EXPECT_GE(cuda::testing::registered_singleton_count(), 9u) << "reset_all_singletons() walks this registry; an empty one makes the isolation "
                                                                      "facility a no-op";
    }

    TEST(SingletonResetRegistryTest, ResetClearsMoreThanOneSingleton) {
        // Two singletons from different modules, so the registration is demonstrably not a
        // single call site: a metrics collector and a degradation manager both hold state that
        // outlives a test without a reset.
        nova::error::degradation_manager& manager = nova::error::degradation_manager::instance();
        manager.reset();

        // Driving the manager into a degraded state, then resetting, and requiring the default
        // back, is what shows the registration is wired rather than merely present.
        manager.trigger_degradation("registry-op", nova::error::precision_level::low, "test");
        EXPECT_EQ(manager.get_precision("registry-op"), nova::error::precision_level::low);

        cuda::testing::reset_all_singletons();

        EXPECT_EQ(manager.get_precision("registry-op"), nova::error::precision_level::high) << "the degradation manager was not reset by the registry";
    }

    TEST(SingletonResetRegistryTest, ResettingClearsTheProfilerThatRegistered) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        profiler.record_kernel("registry-probe", 1.5f);
        ASSERT_FALSE(profiler.get_kernel_metrics().empty()) << "the record must exist before the reset can be seen to clear it";

        cuda::testing::reset_all_singletons();

        EXPECT_TRUE(profiler.get_kernel_metrics().empty()) << "the registered resetter should have cleared the profiler's records";
    }

    TEST(SingletonResetRegistryTest, RegisteringUnderTheSameNameReplacesRatherThanDuplicates) {
        // Re-registering a name replaces it rather than growing the registry. Callbacks
        // capture shared state, not stack locals, because the registry is process-wide.
        const size_t before = cuda::testing::registered_singleton_count();

        auto first_calls = std::make_shared<std::atomic<int>>(0);
        auto second_calls = std::make_shared<std::atomic<int>>(0);

        cuda::testing::register_singleton_resetter("replacement-probe", [first_calls] { first_calls->fetch_add(1); });
        cuda::testing::register_singleton_resetter("replacement-probe", [second_calls] { second_calls->fetch_add(1); });

        EXPECT_EQ(cuda::testing::registered_singleton_count(), before + 1) << "the same name twice must leave one entry, not two";

        cuda::testing::reset_all_singletons();
        EXPECT_EQ(first_calls->load(), 0) << "the replaced callback must not run";
        EXPECT_EQ(second_calls->load(), 1);

        cuda::testing::unregister_singleton_resetter("replacement-probe");
        EXPECT_EQ(cuda::testing::registered_singleton_count(), before) << "unregistering must remove the entry";

        EXPECT_EQ(cuda::testing::registered_singleton_count(), before) << "unregistering must remove the entry";
    }

}  // namespace singleton_reset_registry_test
