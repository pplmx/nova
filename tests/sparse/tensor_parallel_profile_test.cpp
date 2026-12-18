/**
 * @file tensor_parallel_profile_test.cpp
 * @brief Contracts for tensor-parallel sizing and memory queries
 */

#include <cuda/neural/tensor_parallel_profile.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cstddef>

namespace cuda::neural::test {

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

    // peak_memory_usage() must report current usage, not device capacity. Device-wide
    // snapshots can be shifted by concurrent allocations between reads.
    TEST(TensorParallelSerialTest, PeakMemoryUsageReportsUsageNotCapacity) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        size_t free_mem = 0;
        size_t total_mem = 0;
        ASSERT_EQ(cudaMemGetInfo(&free_mem, &total_mem), cudaSuccess);

        const size_t reported = TensorParallelProfiler::peak_memory_usage();

        // Pinned property is current usage, not ~100% capacity; exact equality with
        // total-free cannot be required under concurrent allocations.
        EXPECT_NE(reported, total_mem) << "reporting the device capacity makes the number independent of what "
                                          "was allocated";

        if (total_mem > free_mem) {
            const size_t expected_usage = total_mem - free_mem;
            // A little more than the whole device allows for a snapshot that moved
            // in either direction without letting a capacity-sized answer through.
            const size_t slack = total_mem / 20;  // 5%
            EXPECT_LE(reported, expected_usage + slack) << "usage cannot exceed what the snapshots accounted for";
            EXPECT_GE(reported + slack, expected_usage) << "usage must not read as near-zero when memory is held";
        }
    }

    // available_memory() must report free memory, not device capacity. Device-wide
    // snapshots can drift under parallel tests, so allow generous slack.
    TEST(TensorParallelSerialTest, AvailableMemoryIsFreeMemory) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        size_t free_mem = 0;
        size_t total_mem = 0;
        ASSERT_EQ(cudaMemGetInfo(&free_mem, &total_mem), cudaSuccess);

        const size_t available = TensorParallelProfiler::available_memory(0);

        // Allow drift from concurrent GPU tests; returning total capacity would miss by
        // the whole allocation.
        ASSERT_LE(available, total_mem);
        // Symmetric slack around free_mem tolerates drift in either direction while still
        // rejecting device capacity.
        const size_t slack = total_mem / 5;  // 20%
        EXPECT_GE(available + slack, free_mem) << "available_memory reported far less than the device has free";
        EXPECT_LE(available, free_mem + slack) << "available_memory reported far more than the device has free";
    }

    TEST(TensorParallelProfilerTest, ProfileSizesTheShardAndActivation) {
        const int batch = 1, seq = 128, hidden = 512, tp = 2;

        const auto profile = TensorParallelProfiler::profile(batch, seq, hidden, tp);

        // Weight shard: (3 + 8) * hidden^2 * 4 bytes / tp.
        const size_t expected_weight = static_cast<size_t>(hidden) * hidden * 11 * sizeof(float) / tp;
        EXPECT_EQ(profile.weight_shard_bytes, expected_weight);

        // Activation: batch * seq * hidden * 4 bytes, not divided by tp.
        const size_t expected_activation = static_cast<size_t>(batch) * seq * hidden * sizeof(float);
        EXPECT_EQ(profile.activation_bytes, expected_activation);

        // Gradients are twice the activation in this model.
        EXPECT_EQ(profile.gradient_bytes, expected_activation * 2);

        EXPECT_EQ(profile.total_bytes, profile.weight_shard_bytes + profile.activation_bytes + profile.gradient_bytes);
    }

    TEST(TensorParallelProfilerTest, HigherDegreeShrinksTheWeightShard) {
        const auto two = TensorParallelProfiler::profile(1, 128, 512, 2);
        const auto four = TensorParallelProfiler::profile(1, 128, 512, 4);

        EXPECT_LT(four.weight_shard_bytes, two.weight_shard_bytes) << "splitting across more devices must shrink each shard";
        EXPECT_EQ(four.weight_shard_bytes * 2, two.weight_shard_bytes) << "a doubled degree halves the shard";

        // Activations are replicated, not sharded.
        EXPECT_EQ(four.activation_bytes, two.activation_bytes);
    }

    TEST(TensorParallelProfilerTest, RecommendedDegreeIsAtLeastOne) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        EXPECT_GE(TensorParallelProfiler::recommend_tp_degree(1, 128, 512), 1) << "the recommendation must describe a usable configuration";
    }

    TEST(TensorParallelProfilerTest, RecommendedDegreeFitsTheDevice) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        int device_count = 0;
        ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
        if (device_count < 1) {
            GTEST_SKIP() << "no devices";
        }

        const int recommended = TensorParallelProfiler::recommend_tp_degree(1, 128, 512);

        EXPECT_LE(recommended, device_count) << "cannot recommend more shards than there are devices";
    }

    TEST(TensorParallelProfilerTest, MaxTpForBudgetRespectsTheLimit) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // max_tp_for_budget takes (hidden_dim, memory_budget_bytes). A budget of a
        // single byte can only support one device.
        const auto tiny = TensorParallelProfiler::max_tp_for_budget(512, 1);
        EXPECT_GE(tiny, 1) << "a budget must still yield a usable configuration";
        EXPECT_EQ(tiny, 1) << "1 byte cannot support more than one shard";
    }

    TEST(TensorParallelProfilerTest, MaxTpForHugeBudgetIsPositive) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        const auto generous = TensorParallelProfiler::max_tp_for_budget(512, static_cast<size_t>(1) << 40);
        EXPECT_GE(generous, 1);
    }

}  // namespace cuda::neural::test
