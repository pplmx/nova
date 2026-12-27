#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda/memory_opt/memory_optimizer.h>

namespace cuda::memory_opt::test {

    class MemoryOptimizerTest : public ::testing::Test {
    protected:
        void SetUp() override {}
        void TearDown() override {}
    };

    TEST_F(MemoryOptimizerTest, CheckpointCompressorBasic) {
        auto& compressor = CheckpointCompressor::instance();

        CompressionConfig config;
        config.enable_compression = true;
        config.compression_level = 3;
        config.min_size_for_compression = 64;
        compressor.set_config(config);

        std::vector<float> input(1024, 1.0f);
        std::vector<float> compressed(1024);
        std::vector<float> decompressed(1024);

        size_t compressed_size = compressor.compress(input.data(), input.size() * sizeof(float), compressed.data(), compressed.size() * sizeof(float));

        EXPECT_GT(compressed_size, 0);

        size_t decompressed_size = compressor.decompress(compressed.data(), compressed_size, decompressed.data(), decompressed.size() * sizeof(float));

        EXPECT_EQ(decompressed_size, input.size() * sizeof(float));
    }

    // max_accumulation_steps must be positive; otherwise is_ready_to_apply() is true after the
    // first add_gradient(), disabling accumulation.
    TEST_F(MemoryOptimizerTest, GradientAccumulatorRejectsNonPositiveAccumulationCount) {
        EXPECT_THROW(GradientAccumulator(0), std::invalid_argument);
        EXPECT_THROW(GradientAccumulator(-3), std::invalid_argument);
    }

    // add_gradient() must accumulate gradients across increasing step values, not reset to the
    // last microbatch only; use a different gradient at each step to detect it.
    TEST_F(MemoryOptimizerTest, GradientAccumulatorSumsEveryMicrobatchNotJustTheLast) {
        GradientAccumulator accumulator(4);
        std::vector<float> out(1, -1.0f);

        for (int step = 0; step < 4; ++step) {
            const float gradient = static_cast<float>(step + 1);  // 1, 2, 3, 4
            accumulator.add_gradient(step, &gradient, 1);
        }

        accumulator.get_accumulated_gradient(out.data());
        EXPECT_NEAR(out[0], 10.0f, 1e-6f) << "1+2+3+4; keeping only the last microbatch gives 4";
        EXPECT_TRUE(accumulator.is_ready_to_apply());

        // Two microbatches of the same step also accumulate.
        GradientAccumulator same_step(2);
        const float a = 1.5f, b = 2.5f;
        std::vector<float> o2(1, -1.0f);
        same_step.add_gradient(0, &a, 1);
        same_step.add_gradient(0, &b, 1);
        same_step.get_accumulated_gradient(o2.data());
        EXPECT_NEAR(o2[0], 4.0f, 1e-6f) << "re-using a step accumulates rather than restarts";

        // reset() still clears, and the next accumulation starts from zero.
        accumulator.reset();
        const float after = 7.0f;
        accumulator.add_gradient(0, &after, 1);
        accumulator.get_accumulated_gradient(out.data());
        EXPECT_NEAR(out[0], 7.0f, 1e-6f) << "reset then one add must not carry the old sum";
    }

    TEST_F(MemoryOptimizerTest, GradientAccumulatorBecomesReadyOnlyOnTheLastMicrobatch) {
        GradientAccumulator accumulator(4);
        const float gradient[2] = {1.0f, 2.0f};

        for (int step = 0; step < 3; ++step) {
            accumulator.add_gradient(step, gradient, 2);
            EXPECT_FALSE(accumulator.is_ready_to_apply()) << "ready too early at step " << step << " of 4";
        }
        accumulator.add_gradient(3, gradient, 2);
        EXPECT_TRUE(accumulator.is_ready_to_apply()) << "must be ready on the fourth microbatch";
    }

    // Free-space accounting must not treat an address above prev_end as free space; prev_end
    // starts at the first block rather than 0.
    TEST_F(MemoryOptimizerTest, FragmentationCountsOnlyTheGapsBetweenLiveBlocks) {
        MemoryDefragmenter defragmenter(0);
        // One slab, two registered sub-ranges with a deliberate hole of exactly 1000 bytes between.
        std::vector<char> slab(3000);
        defragmenter.register_allocation(slab.data(), 1000);
        defragmenter.register_allocation(slab.data() + 2000, 1000);

        EXPECT_EQ(defragmenter.get_total_fragmentation(), 1000u) << "only the gap between the two blocks is free";
        EXPECT_EQ(defragmenter.get_largest_free_block(), 1000u);
    }

    TEST_F(MemoryOptimizerTest, AdjacentBlocksReportNoFragmentation) {
        MemoryDefragmenter defragmenter(0);
        // Two blocks that touch: no gap, so no fragmentation regardless of where the slab lives.
        std::vector<char> slab(2000);
        defragmenter.register_allocation(slab.data(), 1000);
        defragmenter.register_allocation(slab.data() + 1000, 1000);

        EXPECT_EQ(defragmenter.get_total_fragmentation(), 0u) << "the address of the first block is not free space";
        EXPECT_EQ(defragmenter.get_largest_free_block(), 0u);
        EXPECT_EQ(defragmenter.get_fragment_count(), 0);
    }

    TEST_F(MemoryOptimizerTest, FragmentCountHandlesNonZeroStartUnsortedAndOverlappingBlocks) {
        std::vector<char> slab(4000);
        MemoryDefragmenter defragmenter(0);

        defragmenter.register_allocation(slab.data() + 2000, 1000);
        defragmenter.register_allocation(slab.data(), 1000);
        defragmenter.register_allocation(slab.data() + 500, 200);

        EXPECT_EQ(defragmenter.get_fragment_count(), 1);
        EXPECT_EQ(defragmenter.get_total_fragmentation(), 1000u);
    }

    TEST_F(MemoryOptimizerTest, CheckpointCompressorStats) {
        auto& compressor = CheckpointCompressor::instance();

        std::vector<float> input(1024, 0.5f);
        std::vector<float> buffer(1024);

        compressor.compress(input.data(), input.size() * sizeof(float), buffer.data(), buffer.size() * sizeof(float));

        EXPECT_GT(compressor.get_total_original_bytes(), 0);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerBasic) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        tuner.record_allocation(1024 * 1024);
        tuner.record_allocation(2048 * 1024);
        tuner.record_deallocation(512 * 1024);

        EXPECT_TRUE(tuner.is_adaptive_enabled());

        tuner.disable_adaptive_tuning();
        EXPECT_FALSE(tuner.is_adaptive_enabled());

        tuner.enable_adaptive_tuning();
        EXPECT_TRUE(tuner.is_adaptive_enabled());
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerSuggestSize) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        PoolTuningConfig config;
        config.initial_pool_size = 256 * 1024 * 1024;
        config.max_pool_size = 2ULL * 1024 * 1024 * 1024;
        tuner.set_config(config);

        for (int i = 0; i < 10; ++i) {
            tuner.record_allocation((i + 1) * 1024 * 1024);
        }

        size_t suggested = tuner.suggest_pool_size();
        EXPECT_GE(suggested, config.initial_pool_size);
        EXPECT_LE(suggested, config.max_pool_size);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerDefaultMaxPoolCapIsFinite) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        // Default max_pool_size (2 GiB) must remain a finite cap that throttles the suggested
        // pool size under pressure.
        PoolTuningConfig config;
        EXPECT_EQ(config.max_pool_size, 2ULL * 1024 * 1024 * 1024);
        tuner.set_config(config);

        // Sustained pressure would grow the suggestion past the cap; it must be clamped.
        for (int i = 0; i < 100; ++i) {
            tuner.record_allocation(256ULL * 1024 * 1024);
        }
        tuner.record_allocation_failure();  // force the grow path

        size_t suggested = tuner.suggest_pool_size();
        EXPECT_LE(suggested, config.max_pool_size);
        EXPECT_LE(suggested, 2ULL * 1024 * 1024 * 1024);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerShouldGrow) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        EXPECT_FALSE(tuner.should_grow());

        tuner.record_allocation_failure();
        EXPECT_TRUE(tuner.should_grow());
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerProfileDetection) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        tuner.record_allocation(5 * 1024 * 1024);
        auto profile = tuner.detect_workload_profile();

        // 5 MiB sits below the 10 MiB threshold, so it must classify as Inference.
        EXPECT_EQ(profile, WorkloadProfile::Inference);

        tuner.set_workload_profile(WorkloadProfile::Training);
        auto config = tuner.get_config();
        EXPECT_EQ(config.profile, WorkloadProfile::Training);

        tuner.set_workload_profile(WorkloadProfile::Inference);
        config = tuner.get_config();
        EXPECT_EQ(config.profile, WorkloadProfile::Inference);
    }

    // detect_workload_profile thresholds: no samples -> Training, < 10 MiB -> Inference,
    // <= 100 MiB -> SmallBatch, > 100 MiB -> LargeBatch (upper bounds exclusive).
    TEST_F(MemoryOptimizerTest, EveryProfileBandIsReachable) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();

        const auto profile_for = [&](size_t bytes) {
            tuner.reset_stats();
            tuner.record_allocation(bytes);
            return tuner.detect_workload_profile();
        };

        // No samples at all: this is the documented default, and it is Training rather than any
        // of the three bands.
        tuner.reset_stats();
        EXPECT_EQ(tuner.detect_workload_profile(), WorkloadProfile::Training) << "with nothing measured there is no profile to infer";

        // The three bands, each from a single sample at its own average.
        EXPECT_EQ(profile_for(5 * 1024 * 1024), WorkloadProfile::Inference) << "5 MiB is below the 10 MiB divide";
        EXPECT_EQ(profile_for(50 * 1024 * 1024), WorkloadProfile::SmallBatch) << "50 MiB is the middle band, which no case reached";
        EXPECT_EQ(profile_for(200 * 1024 * 1024), WorkloadProfile::LargeBatch) << "200 MiB is above the 100 MiB divide";

        // The thresholds themselves. Both are exclusive on their upper side, so each boundary
        // value belongs to the lower band.
        EXPECT_EQ(profile_for(10 * 1024 * 1024), WorkloadProfile::SmallBatch) << "10 MiB exactly is not below the divide";
        EXPECT_EQ(profile_for(100 * 1024 * 1024), WorkloadProfile::SmallBatch) << "100 MiB exactly is not above the divide";
    }

    // Classification uses the average of samples, not the latest; order does not matter.
    TEST_F(MemoryOptimizerTest, TheProfileFollowsTheAverageNotTheLatestSample) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        tuner.record_allocation(4 * 1024 * 1024);
        tuner.record_allocation(200 * 1024 * 1024);

        // (4 + 200) / 2 = 102 MiB.
        EXPECT_EQ(tuner.detect_workload_profile(), WorkloadProfile::LargeBatch) << "the mean is what the thresholds are applied to";

        // Order does not matter: the profile is a property of the set, not of arrival order.
        tuner.reset_stats();
        tuner.record_allocation(200 * 1024 * 1024);
        tuner.record_allocation(4 * 1024 * 1024);
        EXPECT_EQ(tuner.detect_workload_profile(), WorkloadProfile::LargeBatch);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveMemoryPoolTunerStats) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();

        // Verify get_stats() reflects all three recorded calls.
        const auto after_reset = tuner.get_stats();
        EXPECT_EQ(after_reset.total_allocations, 0u) << "reset_stats must zero the counters";
        EXPECT_EQ(after_reset.current_usage, 0u);

        tuner.record_allocation(1024);
        tuner.record_allocation(2048);
        tuner.record_deallocation(512);

        const auto stats = tuner.get_stats();
        EXPECT_EQ(stats.total_allocations, 2u) << "two allocations were recorded";
        EXPECT_EQ(stats.total_deallocations, 1u) << "one deallocation was recorded";
        EXPECT_GE(stats.peak_usage, 3072u) << "peak usage should have reached the sum of both allocations";
        // 1024 + 2048 - 512. The deallocation releases bytes from the running total.
        EXPECT_EQ(stats.current_usage, 2560u) << "current usage should be the allocations minus the release";

        // Toggling the tuner must not disturb what has been measured.
        tuner.enable_adaptive_tuning();
        const auto enabled = tuner.get_stats();
        EXPECT_EQ(enabled.current_usage, stats.current_usage) << "toggling the tuner must not change the recorded usage";
        tuner.disable_adaptive_tuning();
        tuner.enable_adaptive_tuning();
    }

    TEST_F(MemoryOptimizerTest, MemoryOptimizationManager) {
        auto& manager = MemoryOptimizationManager::instance();

        manager.enable_checkpoint_compression(true);
        manager.set_gradient_accumulation_steps(4);
        manager.enable_defragmentation(true);

        manager.record_checkpoint_size(1024 * 1024, 512 * 1024);
        manager.record_defragmentation();

        auto stats = manager.get_stats();
        EXPECT_EQ(stats.compressed_bytes, 512 * 1024);
        EXPECT_EQ(stats.original_bytes, 1024 * 1024);
        EXPECT_GT(stats.compression_ratio, 0);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveTunerEmptyStatsHaveZeroAverage) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();
        const auto stats = tuner.get_stats();
        EXPECT_EQ(stats.average_allocation_size, 0.0f);
        EXPECT_EQ(stats.total_allocations, 0u);
        EXPECT_EQ(stats.total_deallocations, 0u);
        EXPECT_EQ(stats.peak_usage, 0u);
        EXPECT_EQ(stats.current_usage, 0u);
        EXPECT_EQ(stats.num_failures, 0u);
    }

    TEST_F(MemoryOptimizerTest, GradientAccumulationStepsRejectNonPositiveValues) {
        auto& manager = MemoryOptimizationManager::instance();
        manager.set_gradient_accumulation_steps(3);
        EXPECT_THROW(manager.set_gradient_accumulation_steps(0), std::invalid_argument);
        EXPECT_THROW(manager.set_gradient_accumulation_steps(-2), std::invalid_argument);
        EXPECT_EQ(manager.get_stats().gradient_accumulation_buffers, 3u);
    }

    TEST_F(MemoryOptimizerTest, AdaptiveTunerClampsOverflowingAndNegativeSampleConfig) {
        auto& tuner = AdaptiveMemoryPoolTuner::instance();
        const PoolTuningConfig saved = tuner.get_config();
        PoolTuningConfig config;
        config.initial_pool_size = 1024;
        config.max_pool_size = 8192;
        config.samples_for_adaptation = -4;
        tuner.set_config(config);
        tuner.reset_stats();
        tuner.enable_adaptive_tuning();

        tuner.record_allocation(2048);
        const size_t suggested = tuner.suggest_pool_size();
        EXPECT_LE(suggested, config.max_pool_size);
        EXPECT_GE(suggested, config.initial_pool_size);

        tuner.record_allocation(std::numeric_limits<size_t>::max());
        EXPECT_LE(tuner.suggest_pool_size(), config.max_pool_size);

        tuner.reset_stats();
        tuner.set_config(saved);
    }

    TEST_F(MemoryOptimizerTest, WorkloadProfileEnum) {
        EXPECT_EQ(static_cast<int>(WorkloadProfile::SmallBatch), 0);
        EXPECT_EQ(static_cast<int>(WorkloadProfile::LargeBatch), 1);
        EXPECT_EQ(static_cast<int>(WorkloadProfile::Inference), 2);
        EXPECT_EQ(static_cast<int>(WorkloadProfile::Training), 3);
    }

    // get_stats() ratio must guard compressed_bytes (the denominator), not
    // total_original_bytes; zero compressed bytes must yield a finite ratio, not +inf.
    TEST_F(MemoryOptimizerTest, ZeroCompressedBytesDoesNotProduceAnInfiniteRatio) {
        auto& manager = MemoryOptimizationManager::instance();
        manager.reset_stats();
        manager.record_checkpoint_size(/*original=*/1000, /*compressed=*/0);

        const auto stats = manager.get_stats();
        EXPECT_EQ(stats.original_bytes, 1000u);
        EXPECT_EQ(stats.compressed_bytes, 0u);
        EXPECT_TRUE(std::isfinite(stats.compression_ratio)) << "ratio was " << stats.compression_ratio << " with zero compressed bytes";
        // Nothing was compressed, so the ratio has to say so rather than being +inf.
        EXPECT_FLOAT_EQ(stats.compression_ratio, 1.0f);
        manager.reset_stats();
    }

    // enable_* setters must be observable through configuration accessors.
    TEST_F(MemoryOptimizerTest, EnablingFlagsIsVisibleInTheStats) {
        auto& manager = MemoryOptimizationManager::instance();
        manager.reset_stats();

        manager.enable_checkpoint_compression(false);
        manager.enable_defragmentation(false);
        auto stats = manager.get_stats();
        EXPECT_FALSE(stats.compression_enabled);
        EXPECT_FALSE(stats.defragmentation_enabled);

        manager.enable_checkpoint_compression(true);
        manager.enable_defragmentation(true);
        stats = manager.get_stats();
        EXPECT_TRUE(stats.compression_enabled);
        EXPECT_TRUE(stats.defragmentation_enabled);

        manager.reset_stats();
    }

    // compress() must reject a buffer smaller than its input on every path (compression off,
    // below min_size, codec/copy), not memcpy a truncated prefix and report success.
    TEST_F(MemoryOptimizerTest, CompressRefusesAnOutputBufferItCannotFill) {
        auto& compressor = CheckpointCompressor::instance();

        struct Path {
            const char* label;
            bool enable;
            size_t min_size;
        };
        const Path paths[] = {
            {"compression disabled", false, 64},
            {"below min_size", true, 1u << 20},
            {"codec or copy path", true, 64},
        };

        std::vector<char> input(4096, 'A');
        std::vector<char> too_small(100, 0);
        std::vector<char> big_enough(8192, 0);

        for (const auto& path : paths) {
            CompressionConfig config;
            config.enable_compression = path.enable;
            config.min_size_for_compression = path.min_size;
            compressor.set_config(config);

            EXPECT_EQ(compressor.compress(input.data(), input.size(), too_small.data(), too_small.size()), 0u)
                << path.label << " reported success for a buffer smaller than the input";

            const size_t written = compressor.compress(input.data(), input.size(), big_enough.data(), big_enough.size());
            ASSERT_GT(written, 0u) << path.label << " failed to store into a large enough buffer";
            ASSERT_LE(written, big_enough.size());

            // Whatever the path did, the bytes must round-trip.
            std::vector<char> recovered(input.size(), 0);
            const size_t back = compressor.decompress(big_enough.data(), written, recovered.data(), recovered.size());
            EXPECT_EQ(back, input.size()) << path.label << " did not round-trip";
            EXPECT_EQ(std::memcmp(recovered.data(), input.data(), input.size()), 0) << path.label << " changed the data";
        }
    }

    // With no codec compiled in, compress() is a copy and every ratio is exactly 1.0. The
    // public accessor exists so a caller can find that out instead of inferring compression
    // from a return value that a copy satisfies. This case asserts the pair is consistent: a
    // backend present means the flag is true, and no backend means the copy is what runs.
    TEST_F(MemoryOptimizerTest, CompressionBackendFlagMatchesWhatTheBuildCompiled) {
        auto& compressor = CheckpointCompressor::instance();

        CompressionConfig config;
        config.enable_compression = true;
        config.min_size_for_compression = 1;
        compressor.set_config(config);

        // Highly compressible: 64 KiB of a repeating 4-byte pattern.
        std::vector<char> input(64 * 1024);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<char>(i % 4);
        }
        std::vector<char> output(input.size() * 2, 0);
        const size_t written = compressor.compress(input.data(), input.size(), output.data(), output.size());

        ASSERT_GT(written, 0u);
        if (CheckpointCompressor::has_compression_backend()) {
            // A real codec may or may not beat the input on this data; it must at least be
            // bounded by the input, since compress() falls back to a copy when it cannot win.
            EXPECT_LE(written, input.size());
        } else {
            EXPECT_EQ(written, input.size()) << "without a backend the input is stored verbatim";
            EXPECT_EQ(std::memcmp(output.data(), input.data(), input.size()), 0) << "the copy path must not alter the bytes";
        }
    }

    // has_compression_backend() must agree with NOVA_USE_ZSTD / NOVA_USE_LZ4 so CMake options
    // are verifiable.
    TEST_F(MemoryOptimizerTest, CompressionBackendFlagAgreesWithTheSelectedCodec) {
#if defined(NOVA_USE_ZSTD) || defined(NOVA_USE_LZ4)
        EXPECT_TRUE(CheckpointCompressor::has_compression_backend()) << "a codec macro is defined but the class reports no backend";
#else
        EXPECT_FALSE(CheckpointCompressor::has_compression_backend()) << "no codec macro is defined yet the class claims one";
#endif
    }

    // MemoryDefragmenter must synchronize access to blocks_; exercise accessors concurrently
    // with registrations that force vector reallocation.
    TEST_F(MemoryOptimizerTest, AccessorsAndRegistrationCanRunAtTheSameTime) {
        MemoryDefragmenter defragmenter(0);
        std::vector<char> slab(64 * 1024);

        std::atomic<bool> stop {false};
        std::atomic<long> reads {0};
        std::thread reader([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)defragmenter.get_fragment_count();
                (void)defragmenter.get_total_fragmentation();
                (void)defragmenter.get_largest_free_block();
                ++reads;
            }
        });

        // Wait for a snapshot so the reader is live before the writer starts.
        const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds {5};
        while (reads.load() == 0 && std::chrono::steady_clock::now() < wait_until) {
            std::this_thread::yield();
        }
        EXPECT_GT(reads.load(), 0L) << "the reader must be able to complete a snapshot at all";

        // Enough registrations to force blocks_ to reallocate several times while the reader walks it.
        for (size_t i = 0; i < 2000; ++i) {
            defragmenter.register_allocation(slab.data() + (i * 32) % (slab.size() - 32), 8);
        }
        stop = true;
        reader.join();

        EXPECT_EQ(defragmenter.get_fragment_count() > 0, true) << "the registrations must be visible afterwards";
    }

    // defragment() runs a user callback, so it must not hold the mutex across it; the callback
    // re-enters get_fragment_count() and would deadlock otherwise.
    TEST_F(MemoryOptimizerTest, TheReallocateCallbackRunsOutsideTheLock) {
        MemoryDefragmenter defragmenter(0);
        std::vector<char> slab(3000);
        defragmenter.register_allocation(slab.data(), 1000);
        defragmenter.register_allocation(slab.data() + 2000, 1000);

        int callback_calls = 0;
        int reentrant_reads = 0;
        defragmenter.set_reallocate_callback([&](void* old_ptr, size_t old_size, void*& new_ptr, size_t& new_size) {
            ++callback_calls;
            // Re-entering while defragment() holds the lock would hang here.
            reentrant_reads += defragmenter.get_fragment_count();
            new_ptr = old_ptr;
            new_size = old_size;
        });

        EXPECT_NO_THROW(defragmenter.defragment()) << "a callback that re-enters the class must not deadlock";
        EXPECT_EQ(callback_calls, 2) << "both registered blocks are in use and must be visited";
        EXPECT_GE(reentrant_reads, 0);
    }

    // A callback may move one block onto another block's original address. All result indexes
    // must be resolved against the pre-update snapshot before any pointer is overwritten.
    TEST_F(MemoryOptimizerTest, DefragmentWritesBackWithoutAliasingMovedBlocks) {
        MemoryDefragmenter defragmenter(0);
        std::vector<char> slab(10000);
        void* const p0 = slab.data();
        void* const p1 = slab.data() + 4000;
        void* const p2 = slab.data() + 8000;
        defragmenter.register_allocation(p0, 100);
        defragmenter.register_allocation(p1, 100);

        defragmenter.set_reallocate_callback([&](void* old_ptr, size_t old_size, void*& new_ptr, size_t& new_size) {
            (void)old_size;
            if (old_ptr == p0) {
                new_ptr = p1;
                new_size = 1000;
            } else if (old_ptr == p1) {
                new_ptr = p2;
                new_size = 100;
            }
        });

        defragmenter.defragment();

        EXPECT_EQ(defragmenter.get_fragment_count(), 1);
        EXPECT_EQ(defragmenter.get_total_fragmentation(), 3000u) << "blocks must land at p1[1000] and p2[100]";
        EXPECT_EQ(defragmenter.get_largest_free_block(), 3000u);
    }

}  // namespace cuda::memory_opt::test
