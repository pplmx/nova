#include <gtest/gtest.h>

#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include "cuda/inference/speculative_decoding.h"
#include "cuda/inference/block_manager.h"

namespace cuda::inference {

    class SpeculativeDecodingTest : public ::testing::Test {
    protected:
        void SetUp() override {
            cudaSetDevice(0);

            BlockManagerConfig config;
            config.max_model_len = 2048;
            config.block_size = 16;
            config.num_gpu_blocks = 32;
            // Pin unit-test-sized KV geometry (4 heads, 64 head_dim, 1 layer, 1024 blocks ~ 1 MiB);
            // production defaults back 68.7 GiB and make every case skip on smaller hosts.
            config.kv_cache_config = memory::KVCacheAllocatorConfig {
                .num_heads = 4, .head_dim = 64, .block_size_tokens = 16, .num_blocks = 1024, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = true};
            try {
                block_manager = std::make_unique<BlockManager>(config);
            } catch (const std::exception&) {
                GTEST_SKIP() << "BlockManager allocation failed";
            }

            SpeculativeDecodingConfig spec_config;
            spec_config.draft_depth = 4;
            spec_config.acceptance_threshold = 0.8f;
            spec_runner = std::make_unique<SpeculativeDecodingRunner>(block_manager.get(), spec_config);
        }

        std::unique_ptr<BlockManager> block_manager;
        std::unique_ptr<SpeculativeDecodingRunner> spec_runner;
    };

    TEST_F(SpeculativeDecodingTest, Construction) {
        EXPECT_EQ(spec_runner->get_config().draft_depth, 4);
        EXPECT_EQ(spec_runner->get_config().acceptance_threshold, 0.8f);
    }

    TEST_F(SpeculativeDecodingTest, Configure) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 6;

        spec_runner->configure(config);

        EXPECT_EQ(spec_runner->get_config().draft_depth, 6);
    }

    // Unimplemented features must fail fast at the configuration boundary.
    TEST_F(SpeculativeDecodingTest, UnimplementedFeatureFlagsFailFast) {
        // Check exception type and message naming the refused flag, so unrelated throws do not
        // satisfy the test.
        const auto expect_rejected_flag = [](auto&& callable, const std::string& flag) {
            try {
                callable();
            } catch (const std::runtime_error& error) {
                const std::string message = error.what();
                EXPECT_NE(message.find(flag), std::string::npos) << "the message does not name " << flag << ": " << message;
                return;
            } catch (const std::exception& other) {
                FAIL() << "expected std::runtime_error naming " << flag << ", got a different exception: " << other.what();
                return;
            }
            FAIL() << "expected " << flag << " to be rejected, but nothing was thrown";
        };

        SpeculativeDecodingConfig tree;
        tree.enable_tree_attention = true;
        expect_rejected_flag([&] { spec_runner->configure(tree); }, "enable_tree_attention");

        // Runner constructor must also reject tree-enabled configs (bypassing configure()).
        SpeculativeDecodingConfig by_ctor;
        by_ctor.enable_tree_attention = true;
        expect_rejected_flag([&] { SpeculativeDecodingRunner thrown(block_manager.get(), by_ctor); }, "enable_tree_attention");

        SpeculativeDecodingConfig async;
        async.enable_async_draft = true;
        expect_rejected_flag([&] { spec_runner->configure(async); }, "enable_async_draft");

        SpeculativeDecodingConfig eagle;
        eagle.enable_eagle3 = true;
        expect_rejected_flag([&] { spec_runner->configure(eagle); }, "enable_eagle3");

        SpeculativeDecodingConfig xgram;
        xgram.enable_xgrammar = true;
        expect_rejected_flag([&] { spec_runner->configure(xgram); }, "enable_xgrammar");
    }

    TEST_F(SpeculativeDecodingTest, SnapshotRollbackCommit) {
        // These void calls are callable/no-fault checks only; kv_snapshot_ is private and not
        // exposed, so rollback contents cannot be inspected.
        const auto before = block_manager->get_active_sequences().size();

        spec_runner->snapshot_kv_state();
        spec_runner->rollback_kv_state();
        spec_runner->commit_kv_state();

        EXPECT_EQ(block_manager->get_active_sequences().size(), before) << "a snapshot/rollback/commit cycle must not create or drop sequences";
    }

    TEST(LogProbTracker, Record) {
        LogProbTracker tracker;
        tracker.record(42, -0.5f, -0.3f, true);
        tracker.record(17, -1.2f, -0.8f, false);

        EXPECT_EQ(tracker.num_accepted(), 1);
        EXPECT_EQ(tracker.num_rejected(), 1);
    }

    TEST(LogProbTracker, KLDivergence) {
        LogProbTracker tracker;
        tracker.record(1, -0.5f, -0.5f, true);
        tracker.record(2, -0.7f, -0.7f, true);

        float avg_kl = tracker.compute_average_kl_divergence();
        EXPECT_NEAR(avg_kl, 0.0f, 0.001f);
    }

    // compute_average_kl_divergence() must return a finite value on empty history (0 / 0 = NaN).
    TEST(LogProbTracker, AnEmptyTrackerReportsFiniteValues) {
        LogProbTracker tracker;

        EXPECT_EQ(tracker.compute_average_kl_divergence(), 0.0f) << "no samples averaged must be 0, not NaN";
        EXPECT_EQ(tracker.compute_total_kl_divergence(), 0.0f);
        EXPECT_TRUE(std::isfinite(tracker.compute_average_kl_divergence()));
        EXPECT_EQ(tracker.num_accepted(), 0);
        EXPECT_EQ(tracker.num_rejected(), 0);

        // And after clear() it is back to the empty state, not a stale average.
        tracker.record(1, -0.5f, -0.9f, true);
        tracker.clear();
        EXPECT_EQ(tracker.compute_average_kl_divergence(), 0.0f);
        EXPECT_TRUE(std::isfinite(tracker.compute_average_kl_divergence()));
    }

    TEST(LogProbTracker, Clear) {
        LogProbTracker tracker;
        tracker.record(1, -0.5f, -0.3f, true);
        tracker.clear();

        EXPECT_EQ(tracker.num_accepted(), 0);
        EXPECT_EQ(tracker.get_history().size(), 0);
    }

    TEST(SpeculativeDecodingConfig, DefaultValues) {
        SpeculativeDecodingConfig config;

        EXPECT_EQ(config.draft_depth, 4);
        EXPECT_EQ(config.acceptance_threshold, 0.8f);
        // Unimplemented-feature flags default to false (honest chain-only drafting).
        EXPECT_FALSE(config.enable_tree_attention);
        EXPECT_FALSE(config.enable_async_draft);
        EXPECT_FALSE(config.enable_eagle3);
        EXPECT_FALSE(config.enable_xgrammar);
        EXPECT_EQ(config.max_draft_depth, 8);
        EXPECT_EQ(config.vocab_size, 0);
        EXPECT_EQ(config.temperature, 0.8f);
    }

    TEST(SpeculativeDecodingConfig, CustomValues) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 6;
        config.acceptance_threshold = 0.9f;
        config.enable_tree_attention = false;
        config.enable_async_draft = false;
        config.enable_eagle3 = true;
        config.enable_xgrammar = true;
        config.max_draft_depth = 16;
        config.vocab_size = 50000;
        config.temperature = 0.5f;

        EXPECT_EQ(config.draft_depth, 6);
        EXPECT_EQ(config.acceptance_threshold, 0.9f);
        EXPECT_FALSE(config.enable_tree_attention);
        EXPECT_FALSE(config.enable_async_draft);
        EXPECT_TRUE(config.enable_eagle3);
        EXPECT_TRUE(config.enable_xgrammar);
        EXPECT_EQ(config.max_draft_depth, 16);
        EXPECT_EQ(config.vocab_size, 50000);
        EXPECT_EQ(config.temperature, 0.5f);
    }

    TEST_F(SpeculativeDecodingTest, KVSnapshotCapture) {
        auto* seq = block_manager->create_sequence(100, 128);
        int64_t seq_id = seq->id;
        block_manager->append_tokens(seq_id, 4);

        spec_runner->snapshot_kv_state();

        auto captured = spec_runner->get_config();
        EXPECT_EQ(captured.draft_depth, 4);
    }

    // rollback_kv_state() must leave caller-owned sequences alone; only the runner's scratch
    // sequence may be rolled back.
    TEST_F(SpeculativeDecodingTest, KVSnapshotRollbackLeavesCallerSequencesAlone) {
        auto* seq1 = block_manager->create_sequence(200, 128);
        auto* seq2 = block_manager->create_sequence(201, 128);

        const int before_rollback = static_cast<int>(block_manager->get_active_sequences().size());
        ASSERT_EQ(before_rollback, 2);

        spec_runner->snapshot_kv_state();
        spec_runner->rollback_kv_state();

        EXPECT_EQ(static_cast<int>(block_manager->get_active_sequences().size()), before_rollback) << "a rollback must not delete sequences the runner did not create";
        EXPECT_EQ(block_manager->get_sequence(seq1->id), seq1) << "sequence 200 was destroyed";
        EXPECT_EQ(block_manager->get_sequence(seq2->id), seq2) << "sequence 201 was destroyed";
    }

    TEST_F(SpeculativeDecodingTest, KVCommitWithoutRollback) {
        auto* seq = block_manager->create_sequence(300, 128);
        int64_t seq_id = seq->id;
        block_manager->append_tokens(seq_id, 4);

        spec_runner->snapshot_kv_state();
        spec_runner->commit_kv_state();

        auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.num_accepted(), 0);
    }

    TEST_F(SpeculativeDecodingTest, AcceptanceRatioEpsilonGuard) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 2;
        config.vocab_size = 1024;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        const int vocab_size = 1024;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        // Stage logits on host and upload; writing device Buffer::data() from CPU segfaults.
        std::vector<float> h_draft(vocab_size, 0.0f);
        std::vector<float> h_target(vocab_size, 0.0f);
        h_target[0] = 0.5f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {0, 1};

        stream::Stream stream;
        auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        EXPECT_EQ(static_cast<int>(result.tokens.size()), 2);
    }

    TEST_F(SpeculativeDecodingTest, AcceptanceRatioFullAccept) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.acceptance_threshold = 0.0f;
        config.vocab_size = 512;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        const int vocab_size = 512;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        std::vector<float> h_draft(vocab_size, -100.0f);
        std::vector<float> h_target(vocab_size, -100.0f);
        h_draft[5] = 1.0f;
        h_target[5] = 1.0f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {5};

        stream::Stream stream;
        auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        EXPECT_EQ(result.num_accepted, 1);
        EXPECT_TRUE(result.tokens[0].accepted);
    }

    TEST_F(SpeculativeDecodingTest, AcceptanceRatioFullReject) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.acceptance_threshold = 0.99f;
        config.vocab_size = 512;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        const int vocab_size = 512;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        std::vector<float> h_draft(vocab_size, -100.0f);
        std::vector<float> h_target(vocab_size, -100.0f);
        h_draft[10] = 1.0f;
        h_target[11] = 1.0f;  // target probability peaks at a different token, so
                              // token 10 must be rejected (acceptance ratio ~0).
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {10};

        stream::Stream stream;
        auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        EXPECT_EQ(result.num_accepted, 0);
        EXPECT_FALSE(result.tokens[0].accepted);
    }

    TEST_F(SpeculativeDecodingTest, LogProbabilityTracking) {
        const int vocab_size = 256;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        std::vector<float> h_draft(vocab_size, -10.0f);
        std::vector<float> h_target(vocab_size, -10.0f);
        h_draft[7] = 0.0f;
        h_target[7] = 0.0f;
        h_draft[8] = 0.0f;
        // target[8] must match draft so both tokens are accepted under the default
        // 0.8 acceptance threshold (target=-1 here gives a ~0.54 ratio -> reject,
        // contradicting the num_accepted==2 assertion).
        h_target[8] = 0.0f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {7, 8};

        stream::Stream stream;
        spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.num_accepted(), 2);
        EXPECT_EQ(static_cast<int>(tracker.get_history().size()), 2);
        EXPECT_EQ(tracker.get_history()[0].token_id, 7);
        EXPECT_EQ(tracker.get_history()[1].token_id, 8);
    }

    TEST_F(SpeculativeDecodingTest, LogProbabilityTrackingMixed) {
        SpeculativeDecodingConfig config;
        config.acceptance_threshold = 0.5f;
        spec_runner->configure(config);

        const int vocab_size = 256;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        std::vector<float> h_draft(vocab_size, -10.0f);
        std::vector<float> h_target(vocab_size, -10.0f);
        h_draft[1] = 0.0f;
        h_target[1] = 0.0f;
        h_draft[2] = 0.0f;
        h_target[2] = -100.0f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {1, 2};

        stream::Stream stream;
        spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.num_accepted() + tracker.num_rejected(), 2);
    }

    TEST_F(SpeculativeDecodingTest, KLDivergenceComputation) {
        const int vocab_size = 256;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        std::vector<float> h_draft(vocab_size, -10.0f);
        std::vector<float> h_target(vocab_size, -10.0f);
        h_draft[3] = 0.0f;
        h_target[3] = 0.0f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {3};

        stream::Stream stream;
        auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        EXPECT_GE(result.kl_divergence, 0.0f);
    }

    // verify_draft_tokens() must reset its LogProbTracker so each call's average describes only
    // that verification.
    TEST_F(SpeculativeDecodingTest, EachVerificationReportsOnlyItsOwnKlDivergence) {
        const int vocab_size = 64;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        // Peaked on the same token in both models: the KL contribution is 0.
        std::vector<float> h_draft(vocab_size, -10.0f);
        std::vector<float> h_target(vocab_size, -10.0f);
        h_draft[3] = 0.0f;
        h_target[3] = 0.0f;
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {3};
        stream::Stream stream;
        const auto first = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        EXPECT_NEAR(first.kl_divergence, 0.0f, 1e-5f) << "identical distributions have no divergence";

        // Same token, but the models disagree about the distribution around it: this call has a
        // non-zero figure of its own.
        std::vector<float> h_draft2(vocab_size, -20.0f);
        std::vector<float> h_target2(vocab_size, 0.0f);
        h_draft2[3] = 0.0f;
        h_target2[3] = 0.0f;
        draft_logits.copy_from(h_draft2.data(), vocab_size);
        target_logits.copy_from(h_target2.data(), vocab_size);

        const auto second = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        EXPECT_NE(second.kl_divergence, 0.0f) << "the models disagree, so this call has a contribution of its own";

        // Repeating the same verification must report the same average.
        const auto third = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        EXPECT_FLOAT_EQ(third.kl_divergence, second.kl_divergence) << "two identical verifications must report the same divergence";

        // Consecutive verifications must not accumulate history.
        auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.get_history().size(), draft_tokens.size()) << "the tracker holds one call's records, not every call's";
    }

    TEST_F(SpeculativeDecodingTest, TreeAttentionMaskApplication) {
        // Tree attention is unimplemented: requesting it must fail fast.
        SpeculativeDecodingConfig config;
        config.enable_tree_attention = true;
        config.draft_depth = 3;
        EXPECT_THROW(spec_runner->configure(config), std::exception) << "enable_tree_attention=true must be rejected, not silently no-oped";
    }

    TEST_F(SpeculativeDecodingTest, TreeAttentionDisabled) {
        // Default chain-only path completes and reports the flag honestly.
        SpeculativeDecodingConfig config;
        config.enable_tree_attention = false;
        config.draft_depth = 3;
        spec_runner->configure(config);

        stream::Stream stream;
        EXPECT_NO_THROW(spec_runner->apply_tree_attention_mask(3, stream)) << "chain-only path must not be rejected";

        auto cfg = spec_runner->get_config();
        EXPECT_FALSE(cfg.enable_tree_attention);
    }

    TEST_F(SpeculativeDecodingTest, DraftTokensGenerationCount) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 5;
        config.vocab_size = 1024;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        auto* seq = block_manager->create_sequence(999, 256);
        int64_t seq_id = seq->id;
        block_manager->append_tokens(seq_id, 32);

        memory::Buffer<float> embeddings(512);
        stream::Stream stream;

        auto draft_tokens = spec_runner->generate_draft_tokens(embeddings, 32, stream, [](memory::Buffer<float>&, const std::vector<int64_t>&, bool, const stream::Stream&) {});

        // draft_depth bounds the number of tokens the drafter proposes per step.
        EXPECT_LE(static_cast<int>(draft_tokens.size()), 5) << "the drafter proposed more tokens than draft_depth allows";
    }

    // Runner must not hardcode scratch sequence id 0, which callers may already own.
    TEST_F(SpeculativeDecodingTest, DecodeDoesNotCollideWithACallerSequenceIdZero) {
        auto* caller_seq = block_manager->create_sequence(0, 128);
        ASSERT_NE(caller_seq, nullptr);

        SpeculativeDecodingConfig config;
        config.draft_depth = 2;
        config.vocab_size = 64;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        memory::Buffer<float> embeddings(128);
        stream::Stream stream;
        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            std::vector<float> h(64, 0.0f);
            logits.copy_from(h.data(), 64);
        };

        EXPECT_NO_THROW({ (void)spec_runner->generate_draft_tokens(embeddings, 16, stream, forward_fn); }) << "sequence id 0 belongs to the caller";
        EXPECT_NO_THROW({ (void)spec_runner->decode(embeddings, 16, stream, forward_fn); }) << "sequence id 0 belongs to the caller";
        EXPECT_NE(block_manager->get_sequence(0), nullptr) << "the caller's sequence 0 was taken over or freed";
    }

    // Partially-rejected draft must not free unrelated caller sequences.
    TEST_F(SpeculativeDecodingTest, APartialRejectDoesNotDestroyCallerSequences) {
        auto* first = block_manager->create_sequence(701, 128);
        auto* second = block_manager->create_sequence(702, 128);
        ASSERT_EQ(block_manager->get_active_sequences().size(), 2u);

        SpeculativeDecodingConfig config;
        config.draft_depth = 3;
        config.vocab_size = 64;
        config.temperature = 0.0f;
        config.acceptance_threshold = 0.99f;  // the draft below cannot meet this
        spec_runner->configure(config);

        memory::Buffer<float> embeddings(128);
        stream::Stream stream;
        // Draft and target disagree completely: acceptance ratio is ~0, so the rollback
        // branch is the one taken.
        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool is_draft, const stream::Stream&) {
            std::vector<float> h(64, -20.0f);
            h[is_draft ? 1 : 40] = 20.0f;
            logits.copy_from(h.data(), 64);
        };

        const std::vector<int> accepted = spec_runner->decode(embeddings, 16, stream, forward_fn);
        EXPECT_EQ(accepted.size(), 0u) << "this case needs the rollback branch";

        EXPECT_EQ(block_manager->get_sequence(701), first) << "sequence 701 was destroyed by a rollback";
        EXPECT_EQ(block_manager->get_sequence(702), second) << "sequence 702 was destroyed by a rollback";
        EXPECT_EQ(block_manager->get_active_sequences().size(), 2u);
    }

    // Runner releases its own scratch sequence on both commit and rollback paths.
    TEST_F(SpeculativeDecodingTest, EveryDecodeReleasesItsScratchSequence) {
        auto* caller_seq = block_manager->create_sequence(801, 128);
        ASSERT_NE(caller_seq, nullptr);

        memory::Buffer<float> embeddings(128);
        stream::Stream stream;

        const auto run_with = [&](float threshold) {
            SpeculativeDecodingConfig config;
            config.draft_depth = 3;
            config.vocab_size = 64;
            config.temperature = 0.0f;
            config.acceptance_threshold = threshold;
            spec_runner->configure(config);

            auto forward_fn = [threshold](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool is_draft, const cuda::stream::Stream&) {
                std::vector<float> h(64, -20.0f);
                // At threshold 0 everything is accepted; at 0.99 nothing is.
                h[is_draft ? 1 : (threshold < 0.5f ? 1 : 40)] = 20.0f;
                logits.copy_from(h.data(), 64);
            };
            (void)spec_runner->decode(embeddings, 16, stream, forward_fn);
        };

        run_with(0.0f);  // commit path
        EXPECT_EQ(block_manager->get_active_sequences().size(), 1u) << "the commit path leaked its scratch sequence";

        run_with(0.99f);  // rollback path
        EXPECT_EQ(block_manager->get_active_sequences().size(), 1u) << "the rollback path leaked its scratch sequence";

        EXPECT_NE(block_manager->get_sequence(801), nullptr) << "the caller's sequence must survive either path";
    }

    TEST_F(SpeculativeDecodingTest, DecodeRunsReplayAndVerifiesPerPosition) {
        // Full decode() path: verify accounting/lifecycle (no throw, no over-append, bounded
        // output, consistent tracker) with a no-op forward.
        SpeculativeDecodingConfig config;
        config.draft_depth = 4;
        config.vocab_size = 256;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        auto* seq = block_manager->create_sequence(777, 256);
        (void)seq;

        memory::Buffer<float> embeddings(512);
        stream::Stream stream;

        auto forward_fn = [config](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            std::vector<float> h(static_cast<size_t>(config.vocab_size));
            logits.copy_from(h.data(), static_cast<size_t>(config.vocab_size));
        };

        std::vector<int> out;
        EXPECT_NO_THROW(out = spec_runner->decode(embeddings, 32, stream, forward_fn));
        EXPECT_LE(out.size(), static_cast<size_t>(config.draft_depth));

        const auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.get_history().size(), static_cast<size_t>(config.draft_depth));
        EXPECT_EQ(tracker.num_accepted() + tracker.num_rejected(), static_cast<size_t>(config.draft_depth));
    }

    TEST_F(SpeculativeDecodingTest, TemperatureZeroSampling) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.vocab_size = 128;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        auto* seq = block_manager->create_sequence(888, 256);
        (void)seq;

        memory::Buffer<float> embeddings(512);
        stream::Stream stream;

        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            // Stage logits on host and upload; writing device data from CPU segfaults.
            std::vector<float> h(128);
            for (int i = 0; i < 128; ++i) {
                h[i] = static_cast<float>(i);
            }
            logits.copy_from(h.data(), 128);
        };

        auto draft_tokens = spec_runner->generate_draft_tokens(embeddings, 32, stream, forward_fn);
        EXPECT_EQ(static_cast<int>(draft_tokens.size()), 1);
        EXPECT_EQ(draft_tokens[0], 127) << "temperature <= 0 must sample greedily, not fall back to 0.8";
        EXPECT_GE(draft_tokens[0], 0);
        EXPECT_LT(draft_tokens[0], 128);
    }

    TEST_F(SpeculativeDecodingTest, ZeroTemperatureVerificationUsesGreedyProbabilities) {
        const int vocab_size = 4;
        SpeculativeDecodingConfig config;
        config.vocab_size = vocab_size;
        config.temperature = 0.0f;
        config.acceptance_threshold = 0.8f;
        spec_runner->configure(config);

        std::vector<float> flat(vocab_size, 0.0f);
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);
        draft_logits.copy_from(flat.data(), flat.size());
        target_logits.copy_from(flat.data(), flat.size());

        stream::Stream stream;
        const auto result = spec_runner->verify_draft_tokens({0}, draft_logits, target_logits, stream);
        ASSERT_EQ(result.tokens.size(), 1u);
        EXPECT_FLOAT_EQ(result.tokens[0].draft_prob, 1.0f) << "tie breaks to the lowest token under greedy temperature";
        EXPECT_FLOAT_EQ(result.tokens[0].target_prob, 1.0f);
        EXPECT_TRUE(result.tokens[0].accepted);
    }

    TEST_F(SpeculativeDecodingTest, TemperaturePositiveSampling) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 2;
        config.vocab_size = 128;
        config.temperature = 1.0f;
        spec_runner->configure(config);

        auto* seq = block_manager->create_sequence(777, 256);
        (void)seq;

        memory::Buffer<float> embeddings(512);
        stream::Stream stream;

        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            std::vector<float> h(128, 1.0f);
            logits.copy_from(h.data(), 128);
        };

        auto draft_tokens = spec_runner->generate_draft_tokens(embeddings, 32, stream, forward_fn);
        EXPECT_EQ(static_cast<int>(draft_tokens.size()), 2);
        for (int tok : draft_tokens) {
            EXPECT_GE(tok, 0);
            EXPECT_LT(tok, 128);
        }
    }

    // Draft sampling applies the configured temperature while verification does not; the reported
    // probability must match the temperature the draft was actually drawn from.
    TEST_F(SpeculativeDecodingTest, TheReportedDraftProbabilityIsTheOneSamplingUsed) {
        const int vocab_size = 16;
        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.vocab_size = vocab_size;
        config.temperature = 8.0f;  // the draft is drawn from a distribution far from softmax(T=1)
        config.acceptance_threshold = 0.0f;
        spec_runner->configure(config);

        // One dominant logit and a flat tail: at T = 8 the tail tokens carry real mass.
        std::vector<float> h_logits(vocab_size, 0.0f);
        h_logits[0] = 10.0f;

        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);
        draft_logits.copy_from(h_logits.data(), vocab_size);
        target_logits.copy_from(h_logits.data(), vocab_size);

        // Token reachable with real probability at T=8 but essentially none at T=1.
        std::vector<int> draft_tokens = {5};

        stream::Stream stream;
        const auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        ASSERT_EQ(result.tokens.size(), 1u);
        const double reported = result.tokens[0].draft_prob;

        // Recompute both readings by hand and see which one the reported figure is.
        const auto softmax_at = [&](double temperature) {
            std::vector<double> exps(vocab_size);
            double sum = 0.0;
            for (int i = 0; i < vocab_size; ++i) {
                exps[static_cast<size_t>(i)] = std::exp((h_logits[static_cast<size_t>(i)] - 10.0) / temperature);
                sum += exps[static_cast<size_t>(i)];
            }
            return exps[5] / sum;
        };

        const double at_configured_temperature = softmax_at(8.0);
        const double at_unit_temperature = softmax_at(1.0);

        ASSERT_GT(at_configured_temperature, 10.0 * at_unit_temperature) << "the two readings must be far enough apart for the assertion to mean something";

        // Reported probability must reflect the configured temperature.
        EXPECT_NEAR(reported, at_configured_temperature, at_configured_temperature * 0.01)
            << "reported " << reported << ", configured-temperature softmax gives " << at_configured_temperature << ", unit-temperature gives " << at_unit_temperature;
    }

    TEST_F(SpeculativeDecodingTest, VerifyOutOfBoundsToken) {
        const int vocab_size = 256;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        // Stage on host and upload (device writes from CPU segfault).
        std::vector<float> h_draft(vocab_size, 0.0f);
        std::vector<float> h_target(vocab_size, 0.0f);
        draft_logits.copy_from(h_draft.data(), vocab_size);
        target_logits.copy_from(h_target.data(), vocab_size);

        std::vector<int> draft_tokens = {999};

        stream::Stream stream;
        auto result = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);

        EXPECT_EQ(static_cast<int>(result.tokens.size()), 0);
    }

    TEST_F(SpeculativeDecodingTest, ReconfigureUpdatesConfig) {
        SpeculativeDecodingConfig c1;
        c1.draft_depth = 3;
        c1.temperature = 0.3f;
        spec_runner->configure(c1);

        SpeculativeDecodingConfig c2;
        c2.draft_depth = 7;
        c2.temperature = 1.2f;
        spec_runner->configure(c2);

        auto cfg = spec_runner->get_config();
        EXPECT_EQ(cfg.draft_depth, 7);
        EXPECT_EQ(cfg.temperature, 1.2f);
    }

    // compute_average_kl_divergence() must skip entries with underflowed probability in the
    // denominator too, not dilute the average.
    TEST_F(SpeculativeDecodingTest, AverageKlDivergenceAveragesOnlyTheEntriesItCounted) {
        LogProbTracker tracker;

        // Nine entries the draft assigned no probability at all.
        for (int i = 0; i < 9; ++i) {
            tracker.record(i, 0.0f, -1e30f, false);
        }
        // One real entry: p = 0.5, q = 0.25, contributing 0.5 * ln(2) = 0.3466.
        tracker.record(99, -0.6931f, -1.3863f, true);

        const float total = tracker.compute_total_kl_divergence();
        const float average = tracker.compute_average_kl_divergence();

        EXPECT_NEAR(total, 0.3466f, 1e-3f) << "the single comparable entry is the whole sum";
        EXPECT_NEAR(average, total, 1e-5f) << "one contributing entry must average to itself, got " << average << " against a total of " << total;
        EXPECT_GT(average, 0.3f) << "dividing by all ten entries would report about 0.035";
    }

    // When nothing can be compared, the answer is 0 rather than a division by zero.
    TEST_F(SpeculativeDecodingTest, AverageKlDivergenceIsZeroWhenNothingContributes) {
        LogProbTracker tracker;
        for (int i = 0; i < 5; ++i) {
            tracker.record(i, 0.0f, -1e30f, false);
        }

        EXPECT_EQ(tracker.compute_total_kl_divergence(), 0.0f);
        EXPECT_EQ(tracker.compute_average_kl_divergence(), 0.0f) << "no comparable entry must not divide by zero";
        EXPECT_TRUE(std::isfinite(tracker.compute_average_kl_divergence()));
    }

    TEST_F(SpeculativeDecodingTest, VerifyAcceptsContiguousPrefixOnly) {
        const int vocab_size = 4;
        SpeculativeDecodingConfig config;
        config.vocab_size = vocab_size;
        config.temperature = 0.0f;
        config.acceptance_threshold = 0.8f;
        spec_runner->configure(config);

        std::vector<float> logits(vocab_size, -20.0f);
        logits[0] = 20.0f;  // greedy argmax is token 0 in both models
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);
        draft_logits.copy_from(logits.data(), vocab_size);
        target_logits.copy_from(logits.data(), vocab_size);

        stream::Stream stream;
        const auto result = spec_runner->verify_draft_tokens({0, 1, 0}, draft_logits, target_logits, stream);

        ASSERT_EQ(result.tokens.size(), 3u);
        EXPECT_TRUE(result.tokens[0].accepted);
        EXPECT_FALSE(result.tokens[1].accepted);
        EXPECT_FALSE(result.tokens[2].accepted) << "tokens after the first rejection must be marked rejected";
        EXPECT_EQ(result.num_accepted, 1);
    }

    TEST_F(SpeculativeDecodingTest, ConfigAndPromptValidation) {
        SpeculativeDecodingConfig negative_depth;
        negative_depth.draft_depth = -1;
        EXPECT_THROW(SpeculativeDecodingRunner(block_manager.get(), negative_depth), std::invalid_argument);

        SpeculativeDecodingConfig negative_max;
        negative_max.max_draft_depth = -1;
        EXPECT_THROW(SpeculativeDecodingRunner(block_manager.get(), negative_max), std::invalid_argument);

        SpeculativeDecodingConfig depth_over_max;
        depth_over_max.draft_depth = 5;
        depth_over_max.max_draft_depth = 4;
        EXPECT_THROW(SpeculativeDecodingRunner(block_manager.get(), depth_over_max), std::invalid_argument);

        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.vocab_size = 8;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;
        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            std::vector<float> h(8, 0.0f);
            logits.copy_from(h.data(), h.size());
        };
        const size_t before = block_manager->get_active_sequences().size();
        EXPECT_THROW(spec_runner->generate_draft_tokens(embeddings, -1, stream, forward_fn), std::invalid_argument);
        EXPECT_THROW(spec_runner->decode(embeddings, std::numeric_limits<int>::max(), stream, forward_fn), std::invalid_argument);
        EXPECT_EQ(block_manager->get_active_sequences().size(), before);
    }

    TEST_F(SpeculativeDecodingTest, DecodeStopsAtFirstRejectionAndKeepsAcceptedPrefix) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 3;
        config.vocab_size = 8;
        config.temperature = 0.0f;
        config.acceptance_threshold = 0.8f;
        spec_runner->configure(config);

        auto* caller = block_manager->create_sequence(901, 128);
        ASSERT_NE(caller, nullptr);

        memory::Buffer<float> embeddings(32);
        stream::Stream stream;
        int calls = 0;
        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, bool, const stream::Stream&) {
            const int call = calls++;
            std::vector<float> h(8, -20.0f);
            int token = 1;
            if (call >= config.draft_depth) {
                const int replay_call = call - config.draft_depth;
                const int position = replay_call / 2;
                const bool draft_pass = (replay_call % 2) == 0;
                if (position == 1 && !draft_pass) {
                    token = 2;
                }
                const Sequence* seq = block_manager->get_sequence(seq_ids[0]);
                ASSERT_NE(seq, nullptr);
                EXPECT_EQ(seq->num_tokens, position) << "only accepted prefix tokens are appended";
            }
            h[static_cast<size_t>(token)] = 20.0f;
            logits.copy_from(h.data(), h.size());
        };

        const auto output = spec_runner->decode(embeddings, 8, stream, forward_fn);
        EXPECT_EQ(output, (std::vector<int> {1})) << "only the contiguous accepted prefix is returned";
        EXPECT_EQ(calls, config.draft_depth + 4) << "verification stops after the rejected position";
        const auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.get_history().size(), 3u);
        EXPECT_EQ(tracker.num_accepted(), 1);
        EXPECT_EQ(tracker.num_rejected(), 2);
        EXPECT_EQ(block_manager->get_active_sequences().size(), 1u);
        EXPECT_EQ(block_manager->get_sequence(901), caller);
    }

    TEST_F(SpeculativeDecodingTest, ForwardExceptionsDoNotLeakScratchSequences) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 2;
        config.vocab_size = 8;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        auto* caller = block_manager->create_sequence(902, 128);
        ASSERT_NE(caller, nullptr);

        memory::Buffer<float> embeddings(32);
        stream::Stream stream;
        auto throw_on_first = [](memory::Buffer<float>&, const std::vector<int64_t>&, bool, const stream::Stream&) { throw std::runtime_error("forward failed"); };

        EXPECT_THROW(spec_runner->generate_draft_tokens(embeddings, 8, stream, throw_on_first), std::runtime_error);
        EXPECT_EQ(block_manager->get_active_sequences().size(), 1u);
        EXPECT_EQ(block_manager->get_sequence(902), caller);

        int calls = 0;
        auto forward_ok_then_throw = [&](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream&) {
            if (++calls > config.draft_depth) {
                throw std::runtime_error("replay failed");
            }
            std::vector<float> h(8, 0.0f);
            logits.copy_from(h.data(), h.size());
        };

        EXPECT_THROW(spec_runner->decode(embeddings, 8, stream, forward_ok_then_throw), std::runtime_error);
        EXPECT_EQ(block_manager->get_active_sequences().size(), 1u);
        EXPECT_EQ(block_manager->get_sequence(902), caller);
    }

    TEST_F(SpeculativeDecodingTest, HostStagingWaitsForNonBlockingStream) {
        SpeculativeDecodingConfig config;
        config.draft_depth = 1;
        config.vocab_size = 8;
        config.temperature = 0.0f;
        spec_runner->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream(cudaStreamNonBlocking);
        std::vector<float> host_source(8, -10.0f);
        host_source[6] = 5.0f;
        memory::Buffer<float> source(8);
        source.copy_from(host_source.data(), 8);

        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>&, bool, const stream::Stream& s) {
            ASSERT_EQ(cudaMemcpyAsync(logits.data(), source.data(), 8 * sizeof(float), cudaMemcpyDeviceToDevice, s.get()), cudaSuccess);
        };

        const auto draft = spec_runner->generate_draft_tokens(embeddings, 4, stream, forward_fn);
        ASSERT_EQ(draft.size(), 1u);
        EXPECT_EQ(draft[0], 6) << "draft sampling read logits before the nonblocking stream copy completed";

        memory::Buffer<float> draft_logits(8);
        memory::Buffer<float> target_logits(8);
        ASSERT_EQ(cudaMemcpyAsync(draft_logits.data(), source.data(), 8 * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(target_logits.data(), source.data(), 8 * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()), cudaSuccess);
        const auto verified = spec_runner->verify_draft_tokens({6}, draft_logits, target_logits, stream);
        ASSERT_EQ(verified.tokens.size(), 1u);
        EXPECT_TRUE(verified.tokens[0].accepted) << "verification read logits before the nonblocking stream copy completed";
        EXPECT_FLOAT_EQ(verified.tokens[0].draft_prob, 1.0f);
    }

}  // namespace cuda::inference
