#include <gtest/gtest.h>
#include "cuda/memory/kv_cache_allocator.h"

namespace cuda::memory {

    class PrefixSharingTest : public ::testing::Test {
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
                .enable_prefix_caching = true,
            };
            config_ = config;
            allocator = std::make_unique<KVCacheAllocator>(config);
        }

        std::unique_ptr<KVCacheAllocator> allocator;
        KVCacheAllocatorConfig config_;
    };

    TEST_F(PrefixSharingTest, ForkPrefixBlocks) {
        auto blocks1 = allocator->allocate(1, 32);
        ASSERT_GT(blocks1.size(), 0);

        EXPECT_EQ(blocks1[0]->ref_count, 1);
        EXPECT_TRUE(blocks1[0]->shared_by.empty());

        auto forked_blocks = allocator->fork_prefix_blocks(1, 2, 1);

        ASSERT_EQ(forked_blocks.size(), 1);
        EXPECT_EQ(forked_blocks[0]->ref_count, 2);
        EXPECT_EQ(forked_blocks[0]->block_id, blocks1[0]->block_id);
    }

    TEST_F(PrefixSharingTest, ReferenceCountDecrement) {
        auto blocks1 = allocator->allocate(1, 32);
        ASSERT_GT(blocks1.size(), 0);

        allocator->fork_prefix_blocks(1, 2, 1);
        EXPECT_EQ(blocks1[0]->ref_count, 2);

        allocator->merge_prefix_blocks(2);
        EXPECT_EQ(blocks1[0]->ref_count, 1);
    }

    TEST_F(PrefixSharingTest, FindSequencesWithPrefix) {
        auto blocks1 = allocator->allocate(1, 32);
        ASSERT_GT(blocks1.size(), 0);

        allocator->fork_prefix_blocks(1, 2, 1);

        auto sharing = allocator->find_sequences_with_prefix(1);
        EXPECT_EQ(sharing.size(), 1);
        EXPECT_EQ(sharing[0], 2);
    }

    // compute_content_hash reads num_tokens * num_heads * head_dim floats; size feature
    // buffers from that formula to avoid over-reading.
    TEST_F(PrefixSharingTest, ContentHashConsistency) {
        const auto& cfg = config_;
        std::vector<float> tokens(static_cast<size_t>(32) * cfg.num_heads * cfg.head_dim, 1.0f);

        uint64_t hash1 = allocator->compute_content_hash(tokens.data(), 32);
        uint64_t hash2 = allocator->compute_content_hash(tokens.data(), 32);

        EXPECT_EQ(hash1, hash2);
    }

    TEST(KVCacheContentHashTest, SmallGeometryAndTrailingFloatsParticipate) {
        KVCacheAllocatorConfig small_config {
            .num_heads = 1,
            .head_dim = 1,
            .block_size_tokens = 16,
            .num_blocks = 2,
            .num_layers = 1,
            .enable_prefix_caching = true,
        };
        KVCacheAllocator small_allocator(small_config);
        const float one = 1.0f;
        const float two = 2.0f;
        EXPECT_NE(small_allocator.compute_content_hash(&one, 1), small_allocator.compute_content_hash(&two, 1)) << "a single-float geometry must hash its only float";

        KVCacheAllocatorConfig five_config = small_config;
        five_config.head_dim = 5;
        KVCacheAllocator five_allocator(five_config);
        const float data_a[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        const float data_b[5] = {1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
        EXPECT_NE(five_allocator.compute_content_hash(data_a, 1), five_allocator.compute_content_hash(data_b, 1))
            << "the sampled final float must affect the hash when the span is not a multiple of four";
    }

    TEST_F(PrefixSharingTest, ContentHashDifferentForDifferentTokens) {
        const auto& cfg = config_;
        const size_t floats = static_cast<size_t>(32) * cfg.num_heads * cfg.head_dim;
        std::vector<float> tokens1(floats, 1.0f);
        std::vector<float> tokens2(floats, 2.0f);

        uint64_t hash1 = allocator->compute_content_hash(tokens1.data(), 32);
        uint64_t hash2 = allocator->compute_content_hash(tokens2.data(), 32);

        EXPECT_NE(hash1, hash2);
    }

}  // namespace cuda::memory
