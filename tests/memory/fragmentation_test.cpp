#include <gtest/gtest.h>
#include "cuda/memory/kv_cache_allocator.h"

namespace cuda::memory {

    class FragmentationTest : public ::testing::Test {
    protected:
        void SetUp() override {
            // Unit-test-sized geometry, not the production shape: 32 heads x head_dim 128 x 32
            // layers over 256 blocks backs 256 * 16 * 32 * 128 * 32 * 2 * 4B = 4.3 GiB, which the
            // allocator takes up front. On a host where another process holds most of each card
            // that throws "CUDA error: out of memory" from buffer-inl.h in SetUp() and every case
            // here fails before reaching its subject.
            //
            // Fragmentation is a property of the free list, not of the per-block geometry, so
            // shrinking heads/head_dim/layers changes nothing these cases measure. Same reduction
            // as streaming_cache_test.cpp, block_manager_edge_test.cpp and
            // speculative_decoding_test.cpp.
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

        // Both assertions used to be `>= 0` on a freshly built allocator: num_free_blocks is an int
        // and ratio a float, so the pair held for every value the implementation could return --
        // including the all-zero report produced by a ratio branch that never runs or fields that
        // are never filled. That is the same shape as the defect that makes needs_compaction()
        // permanently false, so the case was blind to the failure it most needed to catch.
        //
        // The fixture builds 256 blocks and allocates none, so the answers are exact.
        EXPECT_EQ(report.num_free_blocks, 256) << "every block is free in a fresh allocator";
        EXPECT_FLOAT_EQ(report.ratio, 100.0f) << "all 256 blocks free is 100% fragmentation by this report's definition";
        // The report measures free space in block_size_tokens units, not bytes (see
        // analyze_fragmentation: total_free is config_.block_size_tokens per free block).
        EXPECT_FLOAT_EQ(report.avg_free_block_size, 16.0f) << "one free run of uniform blocks, measured in tokens";
        // The largest free BLOCK is one block; the largest free RUN is the whole pool, and this
        // field reports the run. It said 16.0 here before, which was the size of a single block --
        // the same constant it returned in every arrangement, so this assertion was holding the
        // defect in place. See LargestFreeBlockIsTheLongestRunNotOneBlock.
        EXPECT_FLOAT_EQ(report.largest_free_block_size, 256.0f * 16.0f) << "every block is free, so the longest run is all 256 of them";
    }

    TEST_F(FragmentationTest, NeedsCompactionThreshold) {
        // analyze_fragmentation().ratio is the FREE percentage (pinned by
        // FragmentationReportEmptyPool/FullPool), and needs_compaction(t) triggers
        // when free% > t (pinned by NeedsCompactionBelowThreshold/AboveThreshold and
        // NeedsCompactionEdgeCases). A fresh allocator is 100% free, so it reports
        // "needs compaction" for any threshold below 100.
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

    // largest_free_block_size answered "how big is one block", not "how big is the largest run".
    //
    // The loop took max() of config_.block_size_tokens on every iteration, so the field was
    // constant: measured 16.0 tokens for a pool with one contiguous run of 64 free blocks, for a
    // pool with 32 contiguous free blocks in the middle, and for a pool with 32 isolated
    // single-block holes. The value exists to tell those three apart -- a caller sizing a request
    // reads it to learn the largest extent it can satisfy in one allocation, and a constant says
    // every request fits.
    //
    // Each state below is set up in its own allocator. Sharing one allocator would let freed
    // blocks from an earlier state sit next to the blocks the next state frees, so a case meant to
    // produce isolated holes could end up with a long run instead.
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

        // Fill everything, then free every other block: no two free blocks touch, so the longest
        // run is one block even though 128 are free -- twice as many as the contiguous case.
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

    // KVCacheStats carries four fragmentation fields that nothing ever writes. This pins the
    // current contract so that filling them later is a deliberate change, and so a reader of the
    // struct can see which figures are real.
    //
    // A genuinely fragmented pool is the case that would have exposed them: 32 of 64 blocks
    // allocated, so a fragmentation figure computed from arrangement could not be the initialiser.
    TEST_F(FragmentationTest, TheUnwrittenStatsFieldsStayAtTheirInitialisers) {
        const KVCacheAllocatorConfig config {
            .num_heads = 4,
            .head_dim = 64,
            .block_size_tokens = 16,
            .num_blocks = 64,
            .num_layers = 1,
        };
        auto pooled = std::make_unique<KVCacheAllocator>(config);

        for (int i = 0; i < 32; ++i) {
            pooled->allocate(i, 16);
        }

        const auto stats = pooled->get_stats();

        // The fields get_stats() does maintain, for contrast: if these were zero too, the case
        // would pass for the wrong reason.
        EXPECT_EQ(stats.allocated_blocks, 32);
        EXPECT_EQ(stats.free_blocks, 32);
        EXPECT_FLOAT_EQ(stats.fragmentation_percent, 50.0f);

        EXPECT_FLOAT_EQ(stats.fragmentation_ratio, 0.0f) << "no writer exists for this field";
        EXPECT_FLOAT_EQ(stats.avg_free_block_size, 0.0f) << "no writer exists for this field";
        EXPECT_EQ(stats.num_free_holes, 0) << "no writer exists for this field";
        EXPECT_FLOAT_EQ(stats.largest_free_hole_tokens, 0.0f) << "no writer exists for this field";

        // The computed report answers the same questions, which is where a caller should look.
        const auto report = pooled->analyze_fragmentation();
        EXPECT_FLOAT_EQ(report.avg_free_block_size, 16.0f) << "FragmentationReport does compute this";
        EXPECT_FLOAT_EQ(report.largest_free_block_size, 16.0f * 32.0f) << "32 contiguous free blocks";
    }

}  // namespace cuda::memory
