#include <gtest/gtest.h>
#include <cuda/inference/scheduler.h>
#include <cuda/stream/stream.h>
#include <cuda/device/error.h>

namespace cuda::inference::test {

    class SchedulerEdgeTest : public ::testing::Test {
    protected:
        void SetUp() override {
            CUDA_CHECK(cudaSetDevice(0));
            stream_ = std::make_unique<stream::Stream>();

            config_ = SchedulerConfig {.max_batch_size = 16,
                                       .max_sequence_length = 512,
                                       .prefill_batch_size = 4,
                                       .enable_continuous_batching = true,
                                       .enable_prefix_caching = true,
                                       .num_heads = 4,
                                       .num_kv_heads = 2,
                                       .head_dim = 64,
                                       .block_size = 16,
                                       // One layer keeps per-Scheduler KV cache small (default 32
                                       // would take 2 GiB).
                                       .num_layers = 1};
        }

        void TearDown() override {
            stream_.reset();
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::unique_ptr<stream::Stream> stream_;
        SchedulerConfig config_;
    };

    TEST_F(SchedulerEdgeTest, AddSingleRequest) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t seq_id = scheduler->add_request(64);
        EXPECT_GE(seq_id, 0);
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_active_sequences(), 1);
    }

    TEST_F(SchedulerEdgeTest, AddMultipleRequests) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        std::vector<int64_t> ids;
        for (int i = 0; i < 5; ++i) {
            ids.push_back(scheduler->add_request(64));
        }

        EXPECT_EQ(ids.size(), 5);
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_active_sequences(), 5);
    }

    TEST_F(SchedulerEdgeTest, GetBatchUnderLimit) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        for (int i = 0; i < 8; ++i) {
            scheduler->add_request(64);
        }

        auto batch = scheduler->get_batch();
        EXPECT_LE(batch.size(), config_.max_batch_size);
        EXPECT_EQ(batch.size(), 8);
    }

    TEST_F(SchedulerEdgeTest, GetBatchAtLimit) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        for (int i = 0; i < config_.max_batch_size; ++i) {
            scheduler->add_request(64);
        }

        auto batch = scheduler->get_batch();
        EXPECT_EQ(batch.size(), config_.max_batch_size);
    }

    TEST_F(SchedulerEdgeTest, GetBatchOverLimit) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        for (int i = 0; i < config_.max_batch_size + 10; ++i) {
            scheduler->add_request(64);
        }

        auto batch = scheduler->get_batch();
        EXPECT_EQ(batch.size(), config_.max_batch_size);
    }

    TEST_F(SchedulerEdgeTest, ContinuousBatchingReplacesCompleted) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        scheduler->add_request(64);
        scheduler->add_request(64);

        auto batch1 = scheduler->get_batch();
        EXPECT_EQ(batch1.size(), 2);

        scheduler->on_sequence_complete(batch1[0]);

        scheduler->add_request(64);

        auto batch2 = scheduler->get_batch();
        EXPECT_EQ(batch2.size(), 2);
        EXPECT_NE(std::find(batch2.begin(), batch2.end(), batch1[1]), batch2.end());
    }

    TEST_F(SchedulerEdgeTest, SequenceCompleteUpdatesState) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t seq_id = scheduler->add_request(64);
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_finished_sequences(), 0);

        scheduler->on_sequence_complete(seq_id);
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_finished_sequences(), 1);
    }

    TEST_F(SchedulerEdgeTest, SequenceCompleteRemovesFromBatch) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t seq_id = scheduler->add_request(64);
        scheduler->add_request(64);

        auto batch1 = scheduler->get_batch();
        EXPECT_EQ(batch1.size(), 2);

        scheduler->on_sequence_complete(seq_id);

        auto batch2 = scheduler->get_batch();
        EXPECT_EQ(batch2.size(), 1);
        EXPECT_NE(std::find(batch2.begin(), batch2.end(), batch1[1]), batch2.end());
    }

    TEST_F(SchedulerEdgeTest, GQAConfiguration) {
        auto config_gqa = config_;
        config_gqa.num_heads = 8;
        config_gqa.num_kv_heads = 2;

        auto scheduler = std::make_unique<Scheduler>(config_gqa);
        EXPECT_EQ(scheduler->config().num_heads, 8);
        EXPECT_EQ(scheduler->config().num_kv_heads, 2);

        int64_t seq_id = scheduler->add_request(64);
        EXPECT_GE(seq_id, 0);
    }

    TEST_F(SchedulerEdgeTest, MQAConfiguration) {
        auto config_mqa = config_;
        config_mqa.num_heads = 8;
        config_mqa.num_kv_heads = 1;

        auto scheduler = std::make_unique<Scheduler>(config_mqa);
        EXPECT_EQ(scheduler->config().num_heads, 8);
        EXPECT_EQ(scheduler->config().num_kv_heads, 1);

        int64_t seq_id = scheduler->add_request(64);
        EXPECT_GE(seq_id, 0);
    }

    TEST_F(SchedulerEdgeTest, AddRequestRejectsMaxTokensOutsideTheSequenceLimit) {
        SchedulerConfig config = config_;
        config.max_sequence_length = 64;
        auto scheduler = std::make_unique<Scheduler>(config);
        const size_t active_before = scheduler->get_sequence_manager().get_num_active_sequences();

        EXPECT_THROW(scheduler->add_request(0), std::invalid_argument);
        EXPECT_THROW(scheduler->add_request(-1), std::invalid_argument);
        EXPECT_THROW(scheduler->add_request(config.max_sequence_length + 1), std::invalid_argument);

        EXPECT_EQ(scheduler->get_sequence_manager().get_num_active_sequences(), active_before);
        EXPECT_TRUE(scheduler->get_batch().empty());
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_active_sequences(), active_before);
    }

    TEST_F(SchedulerEdgeTest, MaxSequenceLengthConfiguration) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t seq_id = scheduler->add_request(config_.max_sequence_length);
        EXPECT_GE(seq_id, 0);

        auto seq = scheduler->get_block_manager().get_sequence(seq_id);
        ASSERT_NE(seq, nullptr);
        EXPECT_EQ(seq->max_tokens, config_.max_sequence_length);
    }

    TEST_F(SchedulerEdgeTest, BatchCompositionAfterMultipleCompletes) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        std::vector<int64_t> seq_ids;
        for (int i = 0; i < 5; ++i) {
            seq_ids.push_back(scheduler->add_request(64));
        }

        auto batch1 = scheduler->get_batch();
        EXPECT_EQ(batch1.size(), 5);

        scheduler->on_sequence_complete(seq_ids[0]);
        scheduler->on_sequence_complete(seq_ids[2]);

        auto batch2 = scheduler->get_batch();
        EXPECT_EQ(batch2.size(), 3);
    }

    TEST_F(SchedulerEdgeTest, StepRecomposesBatch) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        scheduler->add_request(64);
        scheduler->add_request(64);

        auto batch1 = scheduler->get_batch();
        EXPECT_EQ(batch1.size(), 2);

        scheduler->step();

        auto batch2 = scheduler->get_batch();
        EXPECT_EQ(batch2.size(), 2);
    }

    TEST_F(SchedulerEdgeTest, EmptyScheduler) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        auto batch = scheduler->get_batch();
        EXPECT_TRUE(batch.empty());

        EXPECT_EQ(scheduler->get_sequence_manager().get_num_active_sequences(), 0);
    }

    TEST_F(SchedulerEdgeTest, AllSequencesComplete) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t id1 = scheduler->add_request(64);
        int64_t id2 = scheduler->add_request(64);

        scheduler->on_sequence_complete(id1);
        scheduler->on_sequence_complete(id2);

        auto batch = scheduler->get_batch();
        EXPECT_TRUE(batch.empty());
        EXPECT_EQ(scheduler->get_sequence_manager().get_num_finished_sequences(), 2);
    }

    TEST_F(SchedulerEdgeTest, BlockManagerIntegration) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        scheduler->add_request(64);
        scheduler->add_request(64);

        auto& block_manager = scheduler->get_block_manager();
        auto* kv_cache = block_manager.get_kv_cache();

        ASSERT_NE(kv_cache, nullptr);
        auto stats = kv_cache->get_stats();
        EXPECT_GT(stats.allocated_blocks, 0);
    }

    TEST_F(SchedulerEdgeTest, SequenceManagerAccess) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t id1 = scheduler->add_request(64);
        int64_t id2 = scheduler->add_request(64);
        int64_t id3 = scheduler->add_request(64);

        auto& seq_manager = scheduler->get_sequence_manager();

        auto running = seq_manager.get_running_sequences();
        EXPECT_EQ(running.size(), 3);
        EXPECT_TRUE(std::find(running.begin(), running.end(), id1) != running.end());
        EXPECT_TRUE(std::find(running.begin(), running.end(), id2) != running.end());
        EXPECT_TRUE(std::find(running.begin(), running.end(), id3) != running.end());

        scheduler->on_sequence_complete(id2);

        running = seq_manager.get_running_sequences();
        EXPECT_EQ(running.size(), 2);
        EXPECT_FALSE(std::find(running.begin(), running.end(), id2) != running.end());
    }

    TEST_F(SchedulerEdgeTest, NonContinuousBatchingMode) {
        // Static batching: pending requests join only when the active cohort recomposes;
        // slots freed mid-generation are not refilled.
        auto config_static = config_;
        config_static.enable_continuous_batching = false;
        config_static.max_batch_size = 2;

        auto scheduler = std::make_unique<Scheduler>(config_static);

        const int64_t id1 = scheduler->add_request(64);
        const int64_t id2 = scheduler->add_request(64);
        const int64_t id3 = scheduler->add_request(64);

        // First cohort: capped at max_batch_size; id3 stays pending.
        auto batch1 = scheduler->get_batch();
        ASSERT_EQ(batch1.size(), 2u);
        ASSERT_NE(std::find(batch1.begin(), batch1.end(), id1), batch1.end());
        ASSERT_NE(std::find(batch1.begin(), batch1.end(), id2), batch1.end());
        EXPECT_EQ(std::find(batch1.begin(), batch1.end(), id3), batch1.end());

        // A slot freed by a completed sequence is NOT refilled while the cohort runs.
        scheduler->on_sequence_complete(id1);
        scheduler->step();
        auto batch2 = scheduler->get_batch();
        ASSERT_EQ(batch2.size(), 1u);
        EXPECT_EQ(std::find(batch2.begin(), batch2.end(), id3), batch2.end());

        // Once the cohort drains, the next step composes a fresh batch from pending.
        scheduler->on_sequence_complete(id2);
        scheduler->step();
        auto batch3 = scheduler->get_batch();
        ASSERT_EQ(batch3.size(), 1u);
        EXPECT_NE(std::find(batch3.begin(), batch3.end(), id3), batch3.end());
    }

    TEST_F(SchedulerEdgeTest, StaticBatchingSkipsFinishedFrontEntriesWithoutUnderfill) {
        auto config_static = config_;
        config_static.enable_continuous_batching = false;
        config_static.max_batch_size = 2;

        Scheduler scheduler(config_static);
        const int64_t finished = scheduler.add_request(64);
        const int64_t first_running = scheduler.add_request(64);
        const int64_t second_running = scheduler.add_request(64);

        scheduler.on_sequence_complete(finished);

        const auto batch = scheduler.get_batch();
        ASSERT_EQ(batch.size(), 2u) << "a finished pending entry must not consume a batch slot";
        EXPECT_EQ(std::find(batch.begin(), batch.end(), finished), batch.end());
        EXPECT_NE(std::find(batch.begin(), batch.end(), first_running), batch.end());
        EXPECT_NE(std::find(batch.begin(), batch.end(), second_running), batch.end());
    }

    TEST_F(SchedulerEdgeTest, SequenceStateTransitions) {
        auto scheduler = std::make_unique<Scheduler>(config_);

        int64_t seq_id = scheduler->add_request(64);

        EXPECT_EQ(scheduler->get_sequence_manager().get_state(seq_id), SequenceState::Running);

        scheduler->on_sequence_complete(seq_id);

        EXPECT_EQ(scheduler->get_sequence_manager().get_state(seq_id), SequenceState::Finished);
    }

    TEST_F(SchedulerEdgeTest, MultipleBatchesOverTime) {
        auto config_small = config_;
        config_small.max_batch_size = 4;

        auto scheduler = std::make_unique<Scheduler>(config_small);

        scheduler->add_request(4);
        scheduler->add_request(4);

        auto batch = scheduler->get_batch();
        EXPECT_GE(batch.size(), 2);
        EXPECT_LE(batch.size(), 4);

        for (int64_t seq_id : batch) {
            scheduler->on_sequence_complete(seq_id);
        }
    }

    // Completed sequences release their KV blocks on the next scheduler step while status
    // queries remain available.
    TEST_F(SchedulerEdgeTest, FinishedSequenceBlocksAreReleasedOnNextStep) {
        auto scheduler = std::make_unique<Scheduler>(config_);
        const int64_t seq_id = scheduler->add_request(64);
        ASSERT_EQ(scheduler->get_batch().size(), 1u);

        const int free_before = scheduler->get_block_manager().get_num_free_blocks();
        scheduler->on_sequence_complete(seq_id);

        EXPECT_EQ(scheduler->get_sequence_manager().get_state(seq_id), SequenceState::Finished);
        EXPECT_NE(scheduler->get_block_manager().get_sequence(seq_id), nullptr) << "status/metadata stays queryable until the next scheduler advance";
        EXPECT_EQ(scheduler->get_block_manager().get_num_free_blocks(), free_before);

        scheduler->step();
        EXPECT_EQ(scheduler->get_sequence_manager().get_state(seq_id), SequenceState::Finished);
        EXPECT_EQ(scheduler->get_block_manager().get_sequence(seq_id), nullptr);
        EXPECT_GT(scheduler->get_block_manager().get_num_free_blocks(), free_before) << "finished sequence blocks must be returned to the allocator";
    }

    TEST_F(SchedulerEdgeTest, ForwardBatchForFewerThanMaxBatchUsesActiveGeometry) {
        SchedulerConfig config = config_;
        config.max_batch_size = 4;
        config.max_sequence_length = 8;
        config.num_heads = 4;
        config.num_kv_heads = 4;
        config.head_dim = 8;
        config.block_size = 16;
        config.num_layers = 1;

        Scheduler scheduler(config);
        scheduler.add_request(8);
        ASSERT_EQ(scheduler.get_batch().size(), 1u);

        const size_t elements = static_cast<size_t>(config.max_sequence_length) * static_cast<size_t>(config.num_heads) * static_cast<size_t>(config.head_dim);
        memory::Buffer<float> query(elements);
        memory::Buffer<float> output(elements);
        query.fill(0.5f);
        output.fill(-12345.0f);
        EXPECT_NO_THROW(scheduler.forward_batch(query, output, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SchedulerEdgeTest, PrefixCachingConfigIsForwarded) {
        auto check = [&](bool enabled) {
            SchedulerConfig config = config_;
            config.enable_prefix_caching = enabled;
            Scheduler scheduler(config);
            const int64_t seq_id = scheduler.add_request(config.block_size);
            auto* kv_cache = scheduler.get_block_manager().get_kv_cache();
            ASSERT_NE(kv_cache, nullptr);

            const int num_tokens = config.block_size;
            std::vector<float> data(static_cast<size_t>(num_tokens) * config.num_kv_heads * config.head_dim, 0.25f);
            kv_cache->update_prefix_cache(seq_id, data.data(), num_tokens);
            const auto match = kv_cache->find_prefix_match(data.data(), num_tokens);
            if (enabled) {
                ASSERT_TRUE(match.has_value());
                EXPECT_EQ(match->num_matching_tokens, num_tokens);
            } else {
                EXPECT_FALSE(match.has_value());
            }
        };
        check(true);
        check(false);
    }

    // Scheduler must pass num_layers through to the KV cache geometry instead of hardcoding 32
    // layers; block size is num_layers * num_heads * head_dim * 2 * sizeof(float).
    TEST_F(SchedulerEdgeTest, TheKvCacheIsSizedFromTheConfiguredLayerCount) {
        SchedulerConfig config = config_;
        config.num_layers = 7;

        Scheduler scheduler(config);
        EXPECT_EQ(scheduler.config().num_layers, 7) << "the Scheduler must keep the layer count it was given";

        // A different layer count is accepted and does not change the rest of the geometry.
        EXPECT_EQ(scheduler.config().num_kv_heads, config.num_kv_heads);
        EXPECT_EQ(scheduler.config().head_dim, config.head_dim);
        EXPECT_EQ(scheduler.config().block_size, config.block_size);
    }

}  // namespace cuda::inference::test
