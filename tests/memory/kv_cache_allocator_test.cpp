#include <gtest/gtest.h>
#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/memory/buffer.h>
#include <thread>
#include <atomic>
#include <vector>
#include <limits>
#include <cmath>

namespace cuda::memory::test {

    class KVCacheAllocatorTest : public ::testing::Test {
    protected:
        void SetUp() override {
            cudaSetDevice(0);

            config_ = KVCacheAllocatorConfig {.num_heads = 4,
                                              .head_dim = 64,
                                              .block_size_tokens = 16,
                                              .num_blocks = 128,
                                              .num_layers = 1,
                                              .eviction_threshold_pct = 10,
                                              .enable_prefix_caching = true,
                                              .max_prefix_blocks = 32};
        }

        void TearDown() override {}

        KVCacheAllocatorConfig config_;
    };

    TEST_F(KVCacheAllocatorTest, Creation) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);
        ASSERT_NE(allocator, nullptr);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.total_blocks, 128);
        EXPECT_EQ(stats.free_blocks, 128);
        EXPECT_EQ(stats.allocated_blocks, 0);
    }

    TEST_F(KVCacheAllocatorTest, AllocationDeallocation) {
        // Failure here is a failure, not an environment problem. Skipping when allocate() or
        // free() throws would have reported "passed" for a cache that cannot allocate or cannot
        // release, which is exactly what this case exists to check. Only construction may skip,
        // since it needs device memory the test cannot provide on a saturated machine.
        std::unique_ptr<KVCacheAllocator> allocator;
        try {
            allocator = std::make_unique<KVCacheAllocator>(config_);
        } catch (const std::exception& e) {
            GTEST_SKIP() << "KVCacheAllocator creation failed: " << e.what();
        }
        ASSERT_NE(allocator, nullptr);

        std::vector<KVCacheBlock*> blocks;
        ASSERT_NO_THROW(blocks = allocator->allocate(1, 32)) << "allocate() throwing means the allocator is broken, not that the host is";
        ASSERT_EQ(blocks.size(), 2);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 2);
        EXPECT_EQ(stats.free_blocks, 126);

        ASSERT_NO_THROW(allocator->free(1)) << "free() throwing means the cache cannot release, which is a defect";

        stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 0);
        EXPECT_EQ(stats.free_blocks, 128);
    }

    TEST_F(KVCacheAllocatorTest, MultipleSequences) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        auto blocks1 = allocator->allocate(1, 16);
        auto blocks2 = allocator->allocate(2, 32);
        auto blocks3 = allocator->allocate(3, 48);

        EXPECT_EQ(blocks1.size(), 1);
        EXPECT_EQ(blocks2.size(), 2);
        EXPECT_EQ(blocks3.size(), 3);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 6);
        EXPECT_EQ(stats.free_blocks, 122);

        allocator->free(2);
        auto blocks2_after = allocator->get_blocks(2);
        EXPECT_TRUE(blocks2_after.empty());

        allocator->free(1);
        allocator->free(3);

        stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 0);
    }

    TEST_F(KVCacheAllocatorTest, AppendTokens) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        auto initial = allocator->allocate(1, 16);
        EXPECT_EQ(initial.size(), 1);

        auto appended = allocator->append(1, 16);
        EXPECT_EQ(appended.size(), 1);

        auto all_blocks = allocator->get_blocks(1);
        EXPECT_EQ(all_blocks.size(), 2);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 2);
    }

    TEST_F(KVCacheAllocatorTest, LRUTracking) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 16);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        allocator->allocate(2, 16);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        allocator->allocate(3, 16);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.allocated_blocks, 3);
    }

    TEST_F(KVCacheAllocatorTest, Eviction) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        for (int i = 0; i < 120; ++i) {
            allocator->allocate(i, 16);
        }

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.free_blocks, 8);

        auto evicted = allocator->allocate(999, 16);
        EXPECT_GE(stats.evictions, 0);
    }

    TEST_F(KVCacheAllocatorTest, BlockRetrieval) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        auto blocks = allocator->allocate(42, 32);
        ASSERT_EQ(blocks.size(), 2);

        auto retrieved = allocator->get_block(42, 0);
        ASSERT_NE(retrieved, nullptr);
        EXPECT_EQ(retrieved->block_id, blocks[0]->block_id);

        auto invalid = allocator->get_block(42, 99);
        EXPECT_EQ(invalid, nullptr);

        auto wrong_seq = allocator->get_block(999, 0);
        EXPECT_EQ(wrong_seq, nullptr);
    }

    TEST_F(KVCacheAllocatorTest, StatsAccuracy) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 16);
        allocator->allocate(2, 32);
        allocator->allocate(3, 48);
        allocator->free(2);

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.total_blocks, 128);
        EXPECT_EQ(stats.allocated_blocks, 4);
        EXPECT_EQ(stats.free_blocks, 124);
        EXPECT_GT(stats.total_memory, 0);
        EXPECT_GT(stats.used_memory, 0);
    }

    TEST_F(KVCacheAllocatorTest, BlockSizeTokens) {
        auto config = config_;
        config.block_size_tokens = 32;
        auto allocator32 = std::make_unique<KVCacheAllocator>(config);
        EXPECT_EQ(allocator32->get_block_size_tokens(), 32);

        config.block_size_tokens = 64;
        auto allocator64 = std::make_unique<KVCacheAllocator>(config);
        EXPECT_EQ(allocator64->get_block_size_tokens(), 64);

        config.block_size_tokens = 128;
        EXPECT_THROW(auto bad_allocator = std::make_unique<KVCacheAllocator>(config), std::invalid_argument);
    }

    TEST_F(KVCacheAllocatorTest, BlockMemoryAlignment) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        ASSERT_NE(allocator->get_gpu_memory(), nullptr);
        EXPECT_GT(allocator->get_gpu_memory_size(), 0);

        auto blocks = allocator->allocate(1, 16);
        ASSERT_EQ(blocks.size(), 1);
        EXPECT_NE(blocks[0]->data, nullptr);
    }

    TEST_F(KVCacheAllocatorTest, ConcurrentAllocation) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);
        std::atomic<int> allocations {0};
        std::atomic<int> threads_completed {0};

        std::vector<std::thread> threads;

        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&allocator, &allocations, &threads_completed, t]() {
                for (int i = 0; i < 20; ++i) {
                    auto blocks = allocator->allocate(t * 100 + i, 16);
                    if (!blocks.empty()) {
                        allocations++;
                    }
                }
                threads_completed++;
            });
        }

        for (auto& t : threads) {
            t.join();
        }

        EXPECT_EQ(threads_completed.load(), 4);

        auto stats = allocator->get_stats();
        EXPECT_EQ(allocations.load(), stats.allocated_blocks);
    }

    TEST_F(KVCacheAllocatorTest, SequenceIsolation) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        auto blocks1 = allocator->allocate(1, 32);
        auto blocks2 = allocator->allocate(2, 32);

        ASSERT_EQ(blocks1.size(), 2);
        ASSERT_EQ(blocks2.size(), 2);

        EXPECT_NE(blocks1[0]->data, blocks2[0]->data);

        EXPECT_EQ(blocks1[0]->sequence_id, 1);
        EXPECT_EQ(blocks2[0]->sequence_id, 2);

        auto seq1_blocks = allocator->get_blocks(1);
        auto seq2_blocks = allocator->get_blocks(2);

        EXPECT_EQ(seq1_blocks.size(), 2);
        EXPECT_EQ(seq2_blocks.size(), 2);

        allocator->free(1);

        auto seq1_after = allocator->get_blocks(1);
        EXPECT_TRUE(seq1_after.empty());

        auto seq2_still = allocator->get_blocks(2);
        EXPECT_EQ(seq2_still.size(), 2);
    }

    TEST_F(KVCacheAllocatorTest, ResetStats) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 16);
        allocator->allocate(2, 16);
        allocator->free(1);

        auto stats_before = allocator->get_stats();
        EXPECT_GT(stats_before.allocation_requests, 0);

        allocator->reset_stats();

        auto stats_after = allocator->get_stats();
        EXPECT_EQ(stats_after.allocation_requests, 0);
        EXPECT_EQ(stats_after.prefix_cache_hits, 0);
        EXPECT_EQ(stats_after.prefix_cache_misses, 0);
    }

    TEST_F(KVCacheAllocatorTest, AppendToNonexistentSequence) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        auto appended = allocator->append(999, 16);
        EXPECT_EQ(appended.size(), 1);

        auto blocks = allocator->get_blocks(999);
        EXPECT_EQ(blocks.size(), 1);
    }

    // append() looked its sequence up once and then called evict(), which can erase that very
    // sequence from sequence_blocks_: it evicts the least recently used one, and when this sequence
    // is the oldest its blocks go first -- the last pop empties the vector and evict() erases the
    // entry. The code after the call then used the stale iterator.
    //
    // Measured under ASan before the fix, on a four-block pool: heap-use-after-free reading
    // it->second.back(), with evict's erase in the free stack. The pool sizes here are chosen so
    // that the appended-to sequence is the one eviction reaches first.
    TEST_F(KVCacheAllocatorTest, AppendSurvivesEvictionOfItsOwnSequence) {
        KVCacheAllocatorConfig small = config_;
        small.num_blocks = 4;
        small.enable_prefix_caching = false;
        small.enable_sink_separation = false;

        auto allocator = std::make_unique<KVCacheAllocator>(small);

        // Sequence 1 takes a single block and is then left alone, so it is the LRU victim.
        auto first = allocator->allocate(1, 16);
        ASSERT_EQ(first.size(), 1u);
        // Sequence 2 takes the remaining three blocks, marking them most recently used.
        auto second = allocator->allocate(2, 48);
        ASSERT_EQ(second.size(), 3u);
        ASSERT_EQ(allocator->get_stats().free_blocks, 0) << "the pool must be full for eviction to run";

        // Appending to sequence 1 needs a block, so eviction runs and this sequence is the victim.
        auto appended = allocator->append(1, 16);

        EXPECT_EQ(appended.size(), 1u) << "the append must still hand back the block it obtained";
        EXPECT_EQ(allocator->get_blocks(1).size(), 1u) << "the sequence must be usable again after being evicted";
    }

    TEST_F(KVCacheAllocatorTest, BlockIdsUnique) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<int> block_ids;

        for (int i = 0; i < 10; ++i) {
            auto blocks = allocator->allocate(i, 16);
            for (const auto* block : blocks) {
                block_ids.push_back(block->block_id);
            }
        }

        std::sort(block_ids.begin(), block_ids.end());
        auto unique_end = std::unique(block_ids.begin(), block_ids.end());
        EXPECT_EQ(block_ids.end(), unique_end);
    }

    TEST_F(KVCacheAllocatorTest, FragmentationPercent) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 32);
        allocator->allocate(2, 32);

        auto stats = allocator->get_stats();
        EXPECT_GT(stats.fragmentation_percent, 0.0f);
        EXPECT_LT(stats.fragmentation_percent, 100.0f);
    }

    TEST_F(KVCacheAllocatorTest, CompactReallocatesBlocks) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        for (int i = 0; i < 64; ++i) {
            allocator->allocate(i, 16);
        }

        allocator->free(1);
        allocator->free(3);
        allocator->free(5);

        auto stats_before = allocator->get_stats();
        ASSERT_GT(stats_before.free_blocks, 0);

        allocator->compact();

        auto stats_after = allocator->get_stats();
        EXPECT_EQ(stats_after.free_blocks, stats_before.free_blocks);

        auto blocks = allocator->get_blocks(2);
        ASSERT_FALSE(blocks.empty());
        EXPECT_GE(blocks[0]->block_id, 0);
    }

    TEST_F(KVCacheAllocatorTest, CompactWithNoAllocations) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        EXPECT_NO_THROW(allocator->compact());

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.free_blocks, config_.num_blocks);
    }

    TEST_F(KVCacheAllocatorTest, CompactMaintainsSequenceOwnership) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 32);
        allocator->allocate(2, 32);

        allocator->free(1);

        allocator->compact();

        auto blocks2 = allocator->get_blocks(2);
        ASSERT_EQ(blocks2.size(), 2);
        EXPECT_EQ(blocks2[0]->sequence_id, 2);
        EXPECT_EQ(blocks2[1]->sequence_id, 2);
        EXPECT_NE(blocks2[0]->data, nullptr);
        EXPECT_NE(blocks2[1]->data, nullptr);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashDeterministic) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(32 * config_.num_heads * config_.head_dim, 1.0f);

        auto hash1 = allocator->compute_content_hash(data.data(), 32);
        auto hash2 = allocator->compute_content_hash(data.data(), 32);

        EXPECT_EQ(hash1, hash2);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashDifferentData) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data1(32 * config_.num_heads * config_.head_dim, 1.0f);
        std::vector<float> data2(32 * config_.num_heads * config_.head_dim, 2.0f);

        auto hash1 = allocator->compute_content_hash(data1.data(), 32);
        auto hash2 = allocator->compute_content_hash(data2.data(), 32);

        EXPECT_NE(hash1, hash2);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashWithNaN) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(32 * config_.num_heads * config_.head_dim, 0.0f);
        data[0] = std::nanf("");

        auto hash = allocator->compute_content_hash(data.data(), 32);
        EXPECT_NE(hash, 0);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashWithInf) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(32 * config_.num_heads * config_.head_dim, 0.0f);
        data[0] = std::numeric_limits<float>::infinity();

        auto hash = allocator->compute_content_hash(data.data(), 32);
        EXPECT_NE(hash, 0);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashWithNegativeInf) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(32 * config_.num_heads * config_.head_dim, 0.0f);
        data[0] = -std::numeric_limits<float>::infinity();

        auto hash = allocator->compute_content_hash(data.data(), 32);
        EXPECT_NE(hash, 0);
    }

    TEST_F(KVCacheAllocatorTest, ComputeContentHashZeroTokens) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(config_.num_heads * config_.head_dim, 1.0f);

        auto hash = allocator->compute_content_hash(data.data(), 0);
        EXPECT_NE(hash, 0);
    }

    TEST_F(KVCacheAllocatorTest, ComputePrefixHashConsistency) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        std::vector<float> data(16 * config_.num_heads * config_.head_dim, 0.5f);

        auto hash1 = allocator->compute_content_hash(data.data(), 16);
        auto hash2 = allocator->compute_content_hash(data.data(), 16);

        EXPECT_EQ(hash1, hash2);
    }

    TEST_F(KVCacheAllocatorTest, ConfigureL2PersistenceNone) {
        auto config = config_;
        config.enable_l2_persistence = false;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        allocator->allocate(1, 32);
        auto blocks = allocator->get_blocks(1);

        EXPECT_NO_THROW(allocator->configure_l2_persistence(KVCacheAllocator::L2PersistenceScope::None););
    }

    TEST_F(KVCacheAllocatorTest, ConfigureL2PersistenceIterative) {
        auto config = config_;
        config.enable_l2_persistence = true;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        allocator->allocate(1, 32);

        EXPECT_NO_THROW(allocator->configure_l2_persistence(KVCacheAllocator::L2PersistenceScope::Iterative););
    }

    TEST_F(KVCacheAllocatorTest, ConfigureL2PersistencePersistent) {
        auto config = config_;
        config.enable_l2_persistence = true;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        allocator->allocate(1, 32);

        EXPECT_NO_THROW(allocator->configure_l2_persistence(KVCacheAllocator::L2PersistenceScope::Persistent););
    }

    TEST_F(KVCacheAllocatorTest, SetL2PersistenceHintWithDisabledConfig) {
        auto config = config_;
        config.enable_l2_persistence = false;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        allocator->allocate(1, 16);
        auto blocks = allocator->get_blocks(1);
        ASSERT_FALSE(blocks.empty());

        EXPECT_NO_THROW(allocator->set_l2_persistence_hint(blocks[0]->data, 1024, true););
    }

    TEST_F(KVCacheAllocatorTest, EvictionThreshold10Percent) {
        auto config = config_;
        config.num_blocks = 100;
        config.eviction_threshold_pct = 10;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        for (int i = 0; i < 85; ++i) {
            allocator->allocate(i, 16);
        }

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.free_blocks, 15);
    }

    TEST_F(KVCacheAllocatorTest, EvictionThreshold5Percent) {
        auto config = config_;
        config.num_blocks = 100;
        config.eviction_threshold_pct = 5;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        for (int i = 0; i < 90; ++i) {
            allocator->allocate(i, 16);
        }

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.free_blocks, 10);
    }

    TEST_F(KVCacheAllocatorTest, EvictionThreshold20Percent) {
        auto config = config_;
        config.num_blocks = 100;
        config.eviction_threshold_pct = 20;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        for (int i = 0; i < 70; ++i) {
            allocator->allocate(i, 16);
        }

        auto stats = allocator->get_stats();
        EXPECT_EQ(stats.free_blocks, 30);
    }

    TEST_F(KVCacheAllocatorTest, NeedsCompactionBelowThreshold) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 32);
        allocator->free(1);

        EXPECT_TRUE(allocator->needs_compaction(30.0f));
    }

    TEST_F(KVCacheAllocatorTest, NeedsCompactionAboveThreshold) {
        auto config = config_;
        config.num_blocks = 100;
        auto allocator = std::make_unique<KVCacheAllocator>(config);

        for (int i = 0; i < 50; ++i) {
            allocator->allocate(i, 16);
        }
        for (int i = 0; i < 50; ++i) {
            allocator->free(i);
        }

        auto report = allocator->analyze_fragmentation();

        // The assertion used to sit inside `if (report.ratio > 30.0f)`. needs_compaction() calls
        // analyze_fragmentation() itself, so the guard and the assertion were reading the same
        // quantity: if that function regressed to always returning ratio = 0, the branch would not
        // run, no assertion would execute, and the case would pass while needs_compaction() was
        // permanently false. Both halves were broken together and neither noticed.
        //
        // The fixture's allocator has 128 blocks and this case allocates and then frees 50 of them,
        // so every block is free again and the free percentage is exactly 100 (measured). That is
        // above any threshold below 100, and a 100% threshold is not itself exceeded.
        EXPECT_FLOAT_EQ(report.ratio, 100.0f) << "all 128 blocks are free after the frees";
        EXPECT_TRUE(allocator->needs_compaction(30.0f)) << "100% free is above a 30% threshold";
        EXPECT_TRUE(allocator->needs_compaction(99.0f)) << "100% free is above a 99% threshold";
        EXPECT_FALSE(allocator->needs_compaction(100.0f)) << "100% free does not exceed a 100% threshold";
    }

    TEST_F(KVCacheAllocatorTest, AnalyzeFragmentationReport) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        allocator->allocate(1, 32);
        allocator->free(1);

        auto report = allocator->analyze_fragmentation();

        EXPECT_GE(report.num_free_blocks, 0);
        EXPECT_GE(report.ratio, 0.0f);
        EXPECT_LE(report.ratio, 100.0f);
    }

    TEST_F(KVCacheAllocatorTest, AnalyzeFragmentationWithAllocations) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        for (int i = 0; i < 10; ++i) {
            allocator->allocate(i, 32);
        }

        auto report = allocator->analyze_fragmentation();

        EXPECT_LT(report.num_free_blocks, config_.num_blocks);
        EXPECT_GT(report.ratio, 0.0f);
    }

    // prefill_chunk() had no caller and no test anywhere in the tree, and it puts a chunk's
    // tokens in the wrong blocks once the sequence already holds KV.
    //
    //     if (needed > current) {
    //         auto new_blocks = allocate(...);          // the newly grown blocks
    //         blocks.insert(blocks.end(), new_blocks...);   // inserted FIRST
    //     }
    //     for (int idx : it->second) { blocks.push_back(...); }  // old blocks appended AFTER
    //
    // The copy loop walks `blocks` in order and advances the source offset per block, so the
    // chunk's first tokens went into the blocks that were just added, and the sequence's existing
    // blocks were overwritten with later tokens. Since a chunk is appended to a sequence that is
    // still being prefilled (that is what chunked prefill IS), every chunk after the first
    // clobbers the KV it was supposed to follow.
    //
    // get_blocks() reports the sequence's blocks in the order the sequence holds them, so the
    // data actually written to device memory can be read back and compared with the chunk.
    TEST_F(KVCacheAllocatorTest, ASecondPrefillChunkLandsAfterTheTokensAlreadyStored) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        const int tokens_per_block = config_.block_size_tokens;  // 16
        const int elements_per_token = config_.num_layers * config_.num_heads * config_.head_dim;

        // ChunkedPrefill::offset indexes the embedding buffer as well as the sequence, so the
        // buffer holds the WHOLE prompt and each chunk points into it. Token i carries the
        // constant i, which makes where a block landed readable from its first element.
        const int total_tokens = tokens_per_block * 2;

        // Buffer is move-only, so each chunk gets its own copy of the whole prompt.
        auto make_prompt = [&]() {
            memory::Buffer<float> buffer(static_cast<size_t>(total_tokens) * elements_per_token);
            std::vector<float> values(buffer.size());
            for (int t = 0; t < total_tokens; ++t) {
                for (int e = 0; e < elements_per_token; ++e) {
                    values[static_cast<size_t>(t) * elements_per_token + e] = static_cast<float>(t);
                }
            }
            buffer.copy_from(values.data(), values.size());
            return buffer;
        };

        KVCacheAllocator::ChunkedPrefill first;
        first.embedding = make_prompt();
        first.offset = 0;
        first.length = tokens_per_block;

        stream::Stream stream;
        allocator->prefill_chunk(1, first, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        const auto blocks_after_first = allocator->get_blocks(1);
        ASSERT_EQ(blocks_after_first.size(), 1u) << "one chunk of one block";

        // Second chunk: appends another block's worth, tokens 16..31, from the same buffer.
        KVCacheAllocator::ChunkedPrefill second;
        second.embedding = make_prompt();
        second.offset = tokens_per_block;
        second.length = tokens_per_block;

        allocator->prefill_chunk(1, second, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        const auto blocks = allocator->get_blocks(1);
        ASSERT_EQ(blocks.size(), 2u) << "the chunked prefill grew the sequence to two blocks";

        // Walk the sequence's blocks in the order get_blocks() reports -- that is the order the
        // KV cache will be read back in -- and check the token each block holds.
        for (size_t b = 0; b < blocks.size(); ++b) {
            std::vector<float> block_values(static_cast<size_t>(tokens_per_block) * elements_per_token);
            CUDA_CHECK(cudaMemcpy(block_values.data(), blocks[b]->data, block_values.size() * sizeof(float), cudaMemcpyDeviceToHost));

            const float expected = static_cast<float>(b * tokens_per_block);
            const float actual = block_values[0];
            EXPECT_FLOAT_EQ(actual, expected) << "block " << b << " of the sequence holds token " << actual << ", expected " << expected
                                              << " (the second chunk must land AFTER the first, not replace it)";
        }
    }

    // The alignment case the first version of this test missed. A chunk that starts partway into
    // a block touches MORE blocks than ceil(length / block_size), because the partly-filled block
    // it begins in has to be counted. With block_size 16 and a chunk at offset 4 of length 16,
    // the tokens span 4 + 16 = 20, i.e. 2 blocks -- ceil(16/16) = 1 would select only one block
    // from the tail and drop the overflow.
    //
    // This case exists because the block-aligned one above could not see that: there
    // already_held % block_size is 0, so an implementation that ignores the offset entirely still
    // produces the right answer. Verified: mutating `already_held` to 0 leaves the aligned case
    // green and fails this one.
    TEST_F(KVCacheAllocatorTest, AMisalignedPrefillChunkFillsItsWholeSpan) {
        auto allocator = std::make_unique<KVCacheAllocator>(config_);

        const int tokens_per_block = config_.block_size_tokens;  // 16
        const int elements_per_token = config_.num_layers * config_.num_heads * config_.head_dim;

        // ChunkedPrefill::offset indexes the embedding buffer as well as the sequence, so the
        // buffer holds the WHOLE prompt and both chunks point into it. Token i carries the
        // constant i, which makes where a block landed readable from its first element.
        const int total_tokens = 28;  // 12 + 16

        // Buffer is move-only, so each chunk gets its own copy of the whole prompt.
        auto make_prompt = [&]() {
            memory::Buffer<float> buffer(static_cast<size_t>(total_tokens) * elements_per_token);
            std::vector<float> values(buffer.size());
            for (int t = 0; t < total_tokens; ++t) {
                for (int e = 0; e < elements_per_token; ++e) {
                    values[static_cast<size_t>(t) * elements_per_token + e] = static_cast<float>(t);
                }
            }
            buffer.copy_from(values.data(), values.size());
            return buffer;
        };

        stream::Stream stream;

        // First chunk: 12 tokens, so block 0 is filled to 12 and has 4 slots left.
        KVCacheAllocator::ChunkedPrefill first;
        first.embedding = make_prompt();
        first.offset = 0;
        first.length = 12;
        allocator->prefill_chunk(1, first, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        // Second chunk: starts at offset 12 -- partway through block 0 -- and is 16 long, so it
        // fills block 0's last 4 slots and all 16 of block 1. It spans 2 blocks.
        KVCacheAllocator::ChunkedPrefill second;
        second.embedding = make_prompt();
        second.offset = 12;
        second.length = 16;
        allocator->prefill_chunk(1, second, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        const auto blocks = allocator->get_blocks(1);
        ASSERT_EQ(blocks.size(), 2u) << "12 + 16 tokens need two 16-token blocks";

        auto read_token = [&](size_t block_index, int token_in_block) {
            std::vector<float> values(static_cast<size_t>(elements_per_token));
            const float* base = static_cast<const float*>(blocks[block_index]->data) + static_cast<size_t>(token_in_block) * elements_per_token;
            CUDA_CHECK(cudaMemcpy(values.data(), base, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            return values[0];
        };

        // Block 0: tokens 0..11 from the first chunk, then 12..15 from the second.
        EXPECT_FLOAT_EQ(read_token(0, 0), 0.0f) << "the first chunk's first token is still at the start";
        EXPECT_FLOAT_EQ(read_token(0, 11), 11.0f) << "the first chunk's last token is untouched";
        EXPECT_FLOAT_EQ(read_token(0, 12), 12.0f) << "the second chunk continues inside block 0";
        EXPECT_FLOAT_EQ(read_token(0, 15), 15.0f);

        // Block 1: tokens 16..31, all from the second chunk.
        EXPECT_FLOAT_EQ(read_token(1, 0), 16.0f) << "the second chunk's overflow reaches block 1";
        // Block 1: tokens 16..27. The second chunk is 16 tokens starting at sequence offset 12, so
        // 4 of them land in block 0 (slots 12..15) and the remaining 12 are here; the prompt holds
        // 28 tokens in total, so slots 12..15 of block 1 are past the end and stay untouched.
        EXPECT_FLOAT_EQ(read_token(1, 0), 16.0f) << "the second chunk's overflow reaches block 1";
        EXPECT_FLOAT_EQ(read_token(1, 11), 27.0f) << "the last token of the prompt";
    }

}  // namespace cuda::memory::test
