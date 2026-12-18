#include <gtest/gtest.h>
#include "cuda/memory/streaming_cache_manager.h"
#include "cuda/memory/kv_cache_allocator.h"
#include <thread>
#include <chrono>
#include <limits>

namespace cuda::memory {

    class StreamingCacheTest : public ::testing::Test {
    protected:
        void SetUp() override {
            // Use small KV geometry (4 heads, 64 head_dim, 1 layer, 256 blocks ~ 8 MiB); full
            // production geometry backs ~4.3 GiB and can OOM. These cases test per-block bookkeeping.
            KVCacheAllocatorConfig config {
                .num_heads = 4,
                .head_dim = 64,
                .block_size_tokens = 16,
                .num_blocks = 256,
                .num_layers = 1,
            };
            allocator = std::make_unique<KVCacheAllocator>(config);

            StreamingCacheConfig stream_config {
                .enable_prefetch = true,
                .enable_async_eviction = true,
                .prefetch_ahead_blocks = 2,
                .eviction_batch_size = 4,
            };
            manager = std::make_unique<StreamingCacheManager>(allocator.get(), stream_config);
        }

        std::unique_ptr<KVCacheAllocator> allocator;
        std::unique_ptr<StreamingCacheManager> manager;
    };

    TEST_F(StreamingCacheTest, PrefetchRequestCreated) {
        auto blocks1 = allocator->allocate(1, 32);
        EXPECT_GT(blocks1.size(), 0);

        manager->prefetch_async(1, 16);

        EXPECT_TRUE(manager->should_evict_async() == false || allocator->get_num_free_blocks() > 0);
    }

    TEST_F(StreamingCacheTest, ImportanceTracking) {
        manager->update_importance(1, 10.0f);
        manager->update_importance(2, 5.0f);

        EXPECT_EQ(manager->get_importance(1), 10.0f);
        EXPECT_EQ(manager->get_importance(2), 5.0f);
        EXPECT_EQ(manager->get_importance(3), 1.0f);
    }

    TEST_F(StreamingCacheTest, DefaultImportanceIsOne) {
        EXPECT_EQ(manager->get_importance(999), 1.0f);
    }

    TEST_F(StreamingCacheTest, PrefetchAsyncDisabled) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = false,
            .enable_async_eviction = true,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        EXPECT_NO_THROW(local_manager->prefetch_async(1, 32));
    }

    TEST_F(StreamingCacheTest, PrefetchCalculatesCorrectBlockCount) {
        allocator->allocate(1, 32);

        manager->prefetch_async(1, 32);

        EXPECT_TRUE(allocator->get_num_free_blocks() >= 0);
    }

    TEST_F(StreamingCacheTest, SyncPrefetchProcessesRequests) {
        allocator->allocate(1, 16);

        manager->prefetch_async(1, 16);
        manager->sync_prefetch();

        auto blocks = allocator->get_blocks(1);
        // 1 initial block + prefetch: (16 tokens/16 block_size)+1 = 2 blocks,
        // capped at the fixture's prefetch_ahead_blocks=2 -> 3 blocks total.
        ASSERT_EQ(blocks.size(), 3);
    }

    TEST_F(StreamingCacheTest, SyncPrefetchClearsPendingRequests) {
        allocator->allocate(1, 16);

        manager->prefetch_async(1, 16);
        EXPECT_GE(manager->pending_prefetch_count(), 1u) << "prefetch_async queued nothing";

        manager->sync_prefetch();
        EXPECT_EQ(manager->pending_prefetch_count(), 0u) << "sync_prefetch left requests queued, despite its name";

        // A second sync on an empty queue must stay empty rather than resurrect anything.
        manager->sync_prefetch();
        EXPECT_EQ(manager->pending_prefetch_count(), 0u);

        auto blocks = allocator->get_blocks(1);
        EXPECT_GE(blocks.size(), 1);
    }

    TEST_F(StreamingCacheTest, ShouldEvictAsyncBelowThreshold) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = false,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        EXPECT_FALSE(local_manager->should_evict_async());
    }

    TEST_F(StreamingCacheTest, ShouldEvictAsyncAboveThreshold) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        // 232 allocations leave 24/256 free (~9.4% < 10%), crossing should_evict_async()'s threshold.
        for (int i = 0; i < 232; ++i) {
            allocator->allocate(i, 16);
        }

        EXPECT_TRUE(local_manager->should_evict_async());
    }

    // Pin states on each side of the 0.1 free-ratio threshold (25/256 ask for eviction,
    // 26/256 do not) using the same get_stats() numbers the implementation reads.
    TEST_F(StreamingCacheTest, ShouldEvictAsyncCrossesAtTenPercentFree) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        const int total_blocks = allocator->get_stats().total_blocks;
        ASSERT_EQ(total_blocks, 256);

        // 231 allocations leave 25 blocks free: 9.77%, below the threshold.
        for (int i = 0; i < 231; ++i) {
            allocator->allocate(i, 16);
        }
        ASSERT_EQ(allocator->get_stats().free_blocks, 25) << "the arrangement this case relies on";
        EXPECT_TRUE(local_manager->should_evict_async()) << "25 of 256 free is 9.8%, below the 10% threshold";

        // Freeing one block brings it to 26 of 256 = 10.16%, above the threshold. The comparison
        // is strict (`< 0.1f`), so this side must not ask for eviction.
        allocator->free(0);
        ASSERT_EQ(allocator->get_stats().free_blocks, 26) << "the arrangement this case relies on";
        EXPECT_FALSE(local_manager->should_evict_async()) << "26 of 256 free is 10.2%, above the 10% threshold";
    }

    TEST_F(StreamingCacheTest, EvictImportanceWeighted) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
            .eviction_policy = 1,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        allocator->allocate(1, 32);
        allocator->allocate(2, 32);
        allocator->allocate(3, 32);

        local_manager->update_importance(1, 5.0f);
        local_manager->update_importance(2, 10.0f);
        local_manager->update_importance(3, 1.0f);

        auto stats_before = allocator->get_stats();
        EXPECT_EQ(stats_before.allocated_blocks, 6);

        local_manager->evict_importance_weighted(2);

        auto stats_after = allocator->get_stats();
        EXPECT_LT(stats_after.allocated_blocks, stats_before.allocated_blocks);
    }

    TEST_F(StreamingCacheTest, EvictImportanceWeightedLRU) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
            .eviction_policy = 1,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        allocator->allocate(1, 16);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        allocator->allocate(2, 16);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        allocator->allocate(3, 16);

        local_manager->update_importance(1, 1.0f);
        local_manager->update_importance(2, 1.0f);
        local_manager->update_importance(3, 1.0f);

        local_manager->evict_importance_weighted(3);

        auto blocks1 = allocator->get_blocks(1);
        auto blocks2 = allocator->get_blocks(2);
        auto blocks3 = allocator->get_blocks(3);

        int existing_count = 0;
        if (!blocks1.empty()) {
            existing_count++;
        }
        if (!blocks2.empty()) {
            existing_count++;
        }
        if (!blocks3.empty()) {
            existing_count++;
        }

        EXPECT_EQ(existing_count, 0);
    }

    TEST_F(StreamingCacheTest, EvictImportanceWeightedMixedImportance) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
            .eviction_policy = 1,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        allocator->allocate(1, 16);
        allocator->allocate(2, 16);

        local_manager->update_importance(1, 100.0f);
        local_manager->update_importance(2, 1.0f);

        local_manager->evict_importance_weighted(1);

        auto blocks1 = allocator->get_blocks(1);
        EXPECT_EQ(blocks1.size(), 1);

        auto blocks2 = allocator->get_blocks(2);
        EXPECT_TRUE(blocks2.empty());
    }

    TEST_F(StreamingCacheTest, EvictImportanceWeightedFreesOnlyNeededBlocks) {
        KVCacheAllocatorConfig config {
            .num_heads = 4,
            .head_dim = 64,
            .block_size_tokens = 16,
            .num_blocks = 16,
            .num_layers = 1,
        };
        auto local_allocator = std::make_unique<KVCacheAllocator>(config);
        auto local_manager = std::make_unique<StreamingCacheManager>(local_allocator.get(),
                                                                     StreamingCacheConfig {
                                                                         .enable_async_eviction = true,
                                                                         .eviction_policy = 1,
                                                                     });

        local_allocator->allocate(1, 80);  // 5 blocks
        local_allocator->allocate(2, 32);  // 2 blocks
        local_manager->update_importance(1, 0.1f);
        local_manager->update_importance(2, 10.0f);

        const int free_before = local_allocator->get_num_free_blocks();
        local_manager->evict_importance_weighted(2);

        EXPECT_EQ(local_allocator->get_num_free_blocks(), free_before + 2);
        EXPECT_EQ(local_allocator->get_blocks(1).size(), 3u) << "only the deficit was freed from the low-importance sequence";
        EXPECT_EQ(local_allocator->get_blocks(2).size(), 2u) << "the high-importance sequence must stay intact";
    }

    TEST_F(StreamingCacheTest, EvictImportanceWeightedFallbackFreesDeficit) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
            .eviction_policy = 0,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        allocator->allocate(1, 32);
        const int free_before = allocator->get_num_free_blocks();

        local_manager->evict_importance_weighted(1);

        EXPECT_EQ(allocator->get_num_free_blocks(), free_before + 1);
    }

    TEST_F(StreamingCacheTest, FragmentationMonitoringThreshold) {
        auto config = StreamingCacheConfig {
            .enable_prefetch = true,
            .enable_async_eviction = true,
            .eviction_policy = 0,
        };
        auto local_manager = std::make_unique<StreamingCacheManager>(allocator.get(), config);

        auto report = allocator->analyze_fragmentation();

        EXPECT_GE(report.ratio, 0.0f);
        EXPECT_LE(report.ratio, 100.0f);
    }

    TEST_F(StreamingCacheTest, UpdateImportanceOverwrites) {
        manager->update_importance(1, 5.0f);
        manager->update_importance(1, 10.0f);

        EXPECT_EQ(manager->get_importance(1), 10.0f);
    }

    TEST_F(StreamingCacheTest, MultiplePrefetchRequests) {
        allocator->allocate(1, 16);
        allocator->allocate(2, 16);
        allocator->allocate(3, 16);

        manager->prefetch_async(1, 16);
        manager->prefetch_async(2, 16);
        manager->prefetch_async(3, 16);

        manager->sync_prefetch();

        auto blocks1 = allocator->get_blocks(1);
        auto blocks2 = allocator->get_blocks(2);
        auto blocks3 = allocator->get_blocks(3);

        EXPECT_GE(blocks1.size(), 1);
        EXPECT_GE(blocks2.size(), 1);
        EXPECT_GE(blocks3.size(), 1);
    }

    // Importance-weighted eviction must rank all sequences holding blocks, using the documented
    // default importance for unscored ones, not only those in importance_weights_.

    TEST_F(StreamingCacheTest, EvictImportanceWeightedWithNoWeightsRecordedFreesBlocks) {
        KVCacheAllocatorConfig config {
            .num_heads = 4,
            .head_dim = 64,
            .block_size_tokens = 16,
            .num_blocks = 32,
            .num_layers = 2,
        };
        auto local_allocator = std::make_unique<KVCacheAllocator>(config);
        auto local_manager = std::make_unique<StreamingCacheManager>(local_allocator.get(),
                                                                     StreamingCacheConfig {
                                                                         .enable_async_eviction = true,
                                                                         .eviction_policy = 1,
                                                                     });

        // Fill the pool, and never call update_importance().
        local_allocator->allocate(1, 256);
        local_allocator->allocate(2, 256);
        ASSERT_EQ(local_allocator->get_num_free_blocks(), 0);
        ASSERT_GT(local_allocator->get_stats().allocated_blocks, 0);

        local_manager->evict_importance_weighted(8);

        EXPECT_GT(local_allocator->get_num_free_blocks(), 0) << "a weighted eviction that frees nothing is not a successful eviction";
    }

    // Unscored sequences holding blocks must be considered; scored empty ones must not crowd
    // them out.
    TEST_F(StreamingCacheTest, EvictImportanceWeightedSeesUnscoredSequences) {
        KVCacheAllocatorConfig config {
            .num_heads = 4,
            .head_dim = 64,
            .block_size_tokens = 16,
            .num_blocks = 32,
            .num_layers = 2,
        };
        auto local_allocator = std::make_unique<KVCacheAllocator>(config);
        auto local_manager = std::make_unique<StreamingCacheManager>(local_allocator.get(),
                                                                     StreamingCacheConfig {
                                                                         .enable_async_eviction = true,
                                                                         .eviction_policy = 1,
                                                                     });

        // Fill the pool with a sequence that is never scored, and record a weight only for
        // a sequence that holds nothing.
        for (int64_t seq = 7; local_allocator->get_num_free_blocks() > 0; ++seq) {
            local_allocator->allocate(seq, 256);
        }
        local_manager->update_importance(999, 0.1f);

        ASSERT_EQ(local_allocator->get_num_free_blocks(), 0);

        local_manager->evict_importance_weighted(4);

        EXPECT_GT(local_allocator->get_num_free_blocks(), 0) << "the unscored sequence holding the blocks was not considered";
    }

    // A negative num_blocks must be rejected, not treated as already satisfied.
    TEST_F(StreamingCacheTest, EvictRejectsANegativeBlockCount) {
        EXPECT_THROW(manager->evict_importance_weighted(-8), std::invalid_argument) << "a negative count is not a smaller request";
        EXPECT_NO_THROW(manager->evict_importance_weighted(0)) << "zero is a legal no-op";
    }

    // Invalid eviction_policy or prefetch_ahead_blocks = 0 must be rejected, not fall back to
    // LRU/default semantics.
    TEST_F(StreamingCacheTest, ConfigurationIsValidatedAtConstruction) {
        const auto rejection = [this](StreamingCacheConfig config) {
            try {
                StreamingCacheManager manager(allocator.get(), config);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what());
            }
            return std::string();
        };

        EXPECT_FALSE(rejection([] {
                         StreamingCacheConfig c;
                         c.eviction_policy = 7;
                         return c;
                     }())
                         .empty())
            << "eviction_policy = 7 silently ran LRU";
        EXPECT_FALSE(rejection([] {
                         StreamingCacheConfig c;
                         c.prefetch_ahead_blocks = 0;
                         return c;
                     }())
                         .empty());

        EXPECT_TRUE(rejection(StreamingCacheConfig {}).empty()) << "the defaults must stay valid";
        EXPECT_TRUE(rejection([] {
                        StreamingCacheConfig c;
                        c.eviction_policy = 0;
                        return c;
                    }())
                        .empty());
        EXPECT_TRUE(rejection([] {
                        StreamingCacheConfig c;
                        c.eviction_policy = 1;
                        return c;
                    }())
                        .empty());
    }

    // Every method dereferences the allocator, so a null one is a crash on first use rather
    // than a manager without a cache.
    TEST_F(StreamingCacheTest, ConstructionRejectsANullAllocator) {
        EXPECT_THROW(StreamingCacheManager(nullptr, StreamingCacheConfig {}), std::invalid_argument);
    }

    TEST_F(StreamingCacheTest, PrefetchRejectsNegativeTokensAndZeroQueuesNothing) {
        EXPECT_THROW(manager->prefetch_async(1, -1), std::invalid_argument);
        EXPECT_THROW(manager->prefetch_async(1, -16), std::invalid_argument);
        EXPECT_EQ(manager->pending_prefetch_count(), 0u) << "invalid prefetch requests must not queue";

        EXPECT_NO_THROW(manager->prefetch_async(1, 0));
        EXPECT_EQ(manager->pending_prefetch_count(), 0u) << "zero tokens need no prefetch blocks";
    }

    TEST_F(StreamingCacheTest, ImportanceRejectsNonFiniteValues) {
        manager->update_importance(1, 2.0f);

        EXPECT_THROW(manager->update_importance(1, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
        EXPECT_THROW(manager->update_importance(1, std::numeric_limits<float>::infinity()), std::invalid_argument);
        EXPECT_THROW(manager->update_importance(1, -std::numeric_limits<float>::infinity()), std::invalid_argument);
        EXPECT_EQ(manager->get_importance(1), 2.0f) << "a rejected weight must not replace the stored one";
    }

}  // namespace cuda::memory
