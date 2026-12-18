#include <gtest/gtest.h>
#include "cuda/memory/kv_cache_allocator.h"

namespace cuda::memory {

    class AttentionSinkTest : public ::testing::Test {
    protected:
        void SetUp() override {
            KVCacheAllocatorConfig config {
                // 32 heads x 128 head_dim x 32 layers over 256 blocks takes ~4.3 GiB up front,
                // which can OOM on saturated hosts; these cases test block bookkeeping.
                .num_heads = 4,
                .head_dim = 64,
                .block_size_tokens = 16,
                .num_blocks = 256,
                .num_layers = 1,
                .enable_sink_separation = true,
                .num_sink_positions = 4,
                .sink_eviction_bonus = 1000,
            };
            allocator = std::make_unique<KVCacheAllocator>(config);
        }

        std::unique_ptr<KVCacheAllocator> allocator;
    };

    TEST_F(AttentionSinkTest, PromoteToSink) {
        auto blocks = allocator->allocate(1, 64);
        ASSERT_GT(blocks.size(), 0);

        EXPECT_FALSE(blocks[0]->is_attention_sink);

        allocator->promote_to_sink(blocks[0]->block_id, 0);

        EXPECT_TRUE(blocks[0]->is_attention_sink);
        EXPECT_EQ(blocks[0]->sink_position, 0);
    }

    TEST_F(AttentionSinkTest, SinkBlocksTrackedSeparately) {
        auto blocks = allocator->allocate(1, 64);
        ASSERT_GT(blocks.size(), 1);

        allocator->promote_to_sink(blocks[0]->block_id, 0);
        allocator->promote_to_sink(blocks[1]->block_id, 1);

        EXPECT_EQ(allocator->get_sink_blocks().size(), 2);
    }

    TEST_F(AttentionSinkTest, IsSinkBlock) {
        auto blocks = allocator->allocate(1, 32);
        ASSERT_GT(blocks.size(), 0);

        EXPECT_FALSE(allocator->is_sink_block(blocks[0]->block_id));

        allocator->promote_to_sink(blocks[0]->block_id, 0);

        EXPECT_TRUE(allocator->is_sink_block(blocks[0]->block_id));
    }

    TEST_F(AttentionSinkTest, DemoteFromSink) {
        auto blocks = allocator->allocate(1, 32);
        ASSERT_GT(blocks.size(), 0);

        allocator->promote_to_sink(blocks[0]->block_id, 0);
        EXPECT_EQ(allocator->get_sink_blocks().size(), 1);

        allocator->demote_from_sink(blocks[0]->block_id);
        EXPECT_EQ(allocator->get_sink_blocks().size(), 0);
        EXPECT_FALSE(blocks[0]->is_attention_sink);
    }

    TEST_F(AttentionSinkTest, SinkHelpersRejectOutOfRangeBlockIds) {
        auto blocks = allocator->allocate(1, 32);
        ASSERT_GT(blocks.size(), 0);

        const int out_of_range = allocator->get_stats().total_blocks;
        EXPECT_NO_THROW(allocator->promote_to_sink(-1, 0));
        EXPECT_NO_THROW(allocator->promote_to_sink(out_of_range, 0));
        EXPECT_NO_THROW(allocator->demote_from_sink(-1));
        EXPECT_NO_THROW(allocator->demote_from_sink(out_of_range));
        EXPECT_FALSE(allocator->is_sink_block(-1));
        EXPECT_FALSE(allocator->is_sink_block(out_of_range));
        EXPECT_TRUE(allocator->get_sink_blocks().empty());
        EXPECT_FALSE(blocks[0]->is_attention_sink);
    }

    TEST_F(AttentionSinkTest, PromoteRejectsFreeBlockAndReuseDoesNotLeaveStaleSink) {
        auto blocks = allocator->allocate(1, 16);
        ASSERT_EQ(blocks.size(), 1u);
        const int block_id = blocks[0]->block_id;

        allocator->promote_to_sink(block_id, 0);
        ASSERT_TRUE(allocator->is_sink_block(block_id));
        allocator->free(1);
        EXPECT_TRUE(allocator->get_sink_blocks().empty());

        allocator->promote_to_sink(block_id, 0);
        EXPECT_FALSE(allocator->is_sink_block(block_id)) << "a free block cannot be an attention sink";
        EXPECT_TRUE(allocator->get_sink_blocks().empty());

        auto reused = allocator->allocate(2, 16);
        ASSERT_EQ(reused.size(), 1u);
        EXPECT_EQ(reused[0]->block_id, block_id);
        EXPECT_FALSE(reused[0]->is_attention_sink);
        EXPECT_TRUE(allocator->get_sink_blocks().empty()) << "reusing a block must not leave a stale sink pointer";
    }

}  // namespace cuda::memory
