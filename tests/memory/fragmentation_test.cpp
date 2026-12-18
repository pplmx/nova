#include <gtest/gtest.h>
#include "cuda/memory/kv_cache_allocator.h"

namespace cuda::memory {

    class FragmentationTest : public ::testing::Test {
    protected:
        void SetUp() override {
            // 32 heads x 128 head_dim x 32 layers over 256 blocks takes ~4.3 GiB up front and
            // can OOM on saturated hosts; fragmentation depends on the free list, not head
            // geometry, so shrink heads/head_dim/layers.
            KVCacheAllocatorConfig config {
                .num_heads = 4,
                .head_dim = 64,
                .block_size_tokens = 16,
                .num_blocks = 256,
                .num_layers = 1,
            };
            allocator = std::make_unique<KVCacheAllocator>(config);
        }

        std::unique_ptr<KVCacheAllocator> allocator;
    };

    TEST_F(FragmentationTest, AnalyzeFragmentation) {
        auto report = allocator->analyze_fragmentation();

        // The fixture has 256 free blocks and no allocations; check exact values, not
        // tautological >= 0 bounds.
        EXPECT_EQ(report.num_free_blocks, 256) << "every block is free in a fresh allocator";
        EXPECT_FLOAT_EQ(report.ratio, 100.0f) << "all 256 blocks free is 100% fragmentation by this report's definition";
        // The report measures free space in block_size_tokens units, not bytes (see
        // analyze_fragmentation: total_free is config_.block_size_tokens per free block).
        EXPECT_FLOAT_EQ(report.avg_free_block_size, 16.0f) << "one free run of uniform blocks, measured in tokens";
        // largest_free_block reports the longest contiguous run (here the whole pool), not the
        // size of one block. See LargestFreeBlockIsTheLongestRunNotOneBlock.
        EXPECT_FLOAT_EQ(report.largest_free_block_size, 256.0f * 16.0f) << "every block is free, so the longest run is all 256 of them";
    }

    TEST_F(FragmentationTest, NeedsCompactionThreshold) {
        // ratio is free percentage; needs_compaction(t) triggers when free% > t, so a fresh
        // allocator (100% free) needs compaction for any threshold below 100.
        EXPECT_TRUE(allocator->needs_compaction(30.0f));

        EXPECT_TRUE(allocator->needs_compaction(0.0f));
    }

    TEST_F(FragmentationTest, FragmentationAfterAllocations) {
        for (int i = 0; i < 10; ++i) {
            allocator->allocate(i, 32);
        }

        auto report_before = allocator->analyze_fragmentation();
        EXPECT_LT(report_before.num_free_blocks, 256);

        for (int i = 0; i < 5; ++i) {
            allocator->free(i);
        }

        auto report_after = allocator->analyze_fragmentation();
        EXPECT_GT(report_after.num_free_blocks, report_before.num_free_blocks);
    }

    TEST_F(FragmentationTest, CompactReducesHoles) {
        for (int i = 0; i < 50; ++i) {
            allocator->allocate(i, 16);
        }

        for (int i = 0; i < 25; ++i) {
            allocator->free(i);
        }

        auto report_before = allocator->analyze_fragmentation();

        allocator->compact();

        auto report_after = allocator->analyze_fragmentation();

        EXPECT_LE(report_after.num_free_blocks, report_before.num_free_blocks);
    }

    // largest_free_block_size must report the largest contiguous free run, not one block.
    // Each state uses its own allocator so freed blocks from earlier states cannot merge.
    TEST_F(FragmentationTest, LargestFreeBlockIsTheLongestRunNotOneBlock) {
        const int block_tokens = allocator->get_block_size_tokens();
        const KVCacheAllocatorConfig config {
            .num_heads = 4,
            .head_dim = 64,
            .block_size_tokens = 16,
            .num_blocks = 256,
            .num_layers = 1,
        };

        // Fresh allocator: every block free, one contiguous run.
        auto fresh = allocator->analyze_fragmentation();
        EXPECT_FLOAT_EQ(fresh.largest_free_block_size, static_cast<float>(256 * block_tokens)) << "a fresh pool is one unbroken run of every block";

        // Fill everything, then free a contiguous span in the middle: 32 free blocks, one run.
        {
            auto pooled = std::make_unique<KVCacheAllocator>(config);
            for (int i = 0; i < 256; ++i) {
                pooled->allocate(i, 16);
            }
            for (int i = 100; i < 132; ++i) {
                pooled->free(i);
            }

            auto report = pooled->analyze_fragmentation();
            ASSERT_EQ(report.num_free_blocks, 32);
            EXPECT_FLOAT_EQ(report.largest_free_block_size, static_cast<float>(32 * block_tokens)) << "32 free blocks in a row are one run of 32";
        }

        // Free every other block: no two free blocks touch, so the longest run is one block even
        // though 128 are free.
        {
            auto pooled = std::make_unique<KVCacheAllocator>(config);
            for (int i = 0; i < 256; ++i) {
                pooled->allocate(i, 16);
            }
            for (int i = 0; i < 256; i += 2) {
                pooled->free(i);
            }

            auto report = pooled->analyze_fragmentation();
            ASSERT_EQ(report.num_free_blocks, 128);
            EXPECT_FLOAT_EQ(report.largest_free_block_size, static_cast<float>(block_tokens))
                << "with every other block in use the longest run is a single block, however many are free";
        }
    }

}  // namespace cuda::memory
