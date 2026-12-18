/**
 * @file pool_tuner_zero_size_test.cpp
 * @brief The adaptive pool tuner must not divide by a zero initial_pool_size
 */

#include <cuda/memory_opt/memory_optimizer.h>

#include <gtest/gtest.h>

namespace pool_tuner_zero_size_test {

    using cuda::memory_opt::AdaptiveMemoryPoolTuner;
    using cuda::memory_opt::PoolTuningConfig;

    namespace {

        PoolTuningConfig zero_sized_config() {
            PoolTuningConfig config;
            config.initial_pool_size = 0;
            return config;
        }

    }  // namespace

    TEST(PoolTunerZeroSizeTest, ShouldGrowDoesNotClaimGrowthFromAnUndefinedUsage) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();
        tuner.set_config(zero_sized_config());
        tuner.enable_adaptive_tuning();

        // Record enough allocation that a real pool would be considered over-utilised.
        tuner.record_allocation(1024);

        // With zero configured size, utilization is undefined; the tuner must not grow.
        EXPECT_FALSE(tuner.should_grow()) << "there is no utilisation to compare against a zero-sized pool";
    }

    TEST(PoolTunerZeroSizeTest, ShouldShrinkDoesNotDecideFromAnUndefinedUsage) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();
        tuner.set_config(zero_sized_config());
        tuner.enable_adaptive_tuning();

        // should_shrink() also requires total_allocations_ >= 10 before it looks at the ratio.
        for (int i = 0; i < 12; ++i) {
            tuner.record_allocation(16);
        }

        // Assert the intended answer rather than relying on inf comparison.
        EXPECT_FALSE(tuner.should_shrink()) << "a zero-sized pool has no utilisation to shrink from";
    }

    TEST(PoolTunerZeroSizeTest, AConfiguredSizeStillDrivesBothDecisions) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();
        PoolTuningConfig config;
        config.initial_pool_size = 1024;
        tuner.set_config(config);
        tuner.enable_adaptive_tuning();

        // The guard must not disable the tuner for ordinary configurations: filling the pool past
        // 80% still asks for growth.
        tuner.record_allocation(900);
        EXPECT_TRUE(tuner.should_grow()) << "900 of 1024 bytes is 88% and should request growth";
    }

}  // namespace pool_tuner_zero_size_test
