#include <gtest/gtest.h>

#include <cmath>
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
            // Without this the block geometry is BlockManagerConfig's PRODUCTION default -- 32
            // heads, head_dim 128, 32 layers, 4096 blocks -- which backs
            // 4096 * 16 * 32 * 128 * 32 * 2 * 4B = 68.7 GiB and was allocated per process. On a
            // host where that much is not free the constructor throws and every case in this
            // suite skips, which is what happened here: the whole suite reported SKIPPED and the
            // guard below turned a real allocation failure into "no test ran".
            //
            // Only num_gpu_blocks was set, and that is not what sizes the KV cache. The geometry
            // is, and a unit-test-sized one is about 1 MiB: 4 heads, head_dim 64, 1 layer,
            // 1024 blocks. This is the same fix tests/inference/block_manager_edge_test.cpp got in
            // 04434b5; this suite was simply missed.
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

    // Requesting an unimplemented feature must fail fast at the configuration
    // boundary rather than silently running plain chain-only drafting.
    TEST_F(SpeculativeDecodingTest, UnimplementedFeatureFlagsFailFast) {
        // Every case below expects the same exception type, and the messages are what tell the
        // reader which flag was refused. EXPECT_THROW(..., std::exception) alone would be
        // satisfied by a throw from anywhere in configure(), including an unrelated bug; naming
        // the flag in the message makes the rejection specific. The helper checks the type and
        // the text so both are pinned.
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

        // The runner constructor must reject a tree-enabled config too (a config
        // can bypass configure() by going straight to the constructor).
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
        // These three calls return void and kv_snapshot_ is private with no accessor, so this
        // case can only establish that the sequence is callable and does not fault. That is a
        // real limit, not an oversight: the manager's own state is reachable through
        // get_active_sequences(), but the snapshot itself is not exposed, so nothing here can
        // show that a rollback restored anything.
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

    // compute_average_kl_divergence() divides by history_.size(). Before any sample is recorded
    // that is 0.0f / 0, which is NaN, and NaN propagates through every comparison a caller makes
    // -- `if (avg_kl < threshold)` is false for NaN, so an "average divergence is acceptable"
    // check silently reads as unacceptable, or `std::isfinite` checks fail for a tracker that has
    // simply not run yet.
    //
    // Measured by mutation: deleting the empty-history guard left every tracker case green.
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
        // The unimplemented-feature flags default to false: the default path is
        // the honest chain-only drafting actually implemented, and any
        // opt-in fails fast instead of silently lying about what it does.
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

    // Regression: rollback_kv_state() used to snapshot EVERY active sequence in the
    // BlockManager and then free_sequence() each of them. A caller's live requests were
    // therefore destroyed by a partially-rejected draft -- measured with two unrelated
    // sequences active and a decode that failed acceptance, both were gone afterwards.
    //
    // This case used to assert the opposite (EXPECT_LT on the sequence count after a
    // rollback), i.e. it pinned the destruction as the contract. The runner has no way to
    // restore a sequence it deleted and BlockManager has no truncate, so the only correct
    // behaviour is to leave sequences the runner did not create alone.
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

        // Stage on the host and upload: the previous code wrote to
        // Buffer::data() (device memory) directly from the CPU, which segfaults.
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

    // verify_draft_tokens() recorded into the runner's LogProbTracker and never reset it -- only
    // decode() does, at the top of its body. The tracker accumulates and
    // compute_average_kl_divergence() divides by the whole history, so a second verification
    // reported an average diluted by everything the first one recorded. Measured before the fix:
    // two IDENTICAL verifications reported -0.032491285 and -0.043321714; after it both report the
    // same number, because each call now describes only itself.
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

        // The decisive check: repeating the SAME verification must report the same number. While
        // the tracker still carried history, the average was diluted by everything recorded
        // before, so each repeat read differently from the last.
        const auto third = spec_runner->verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        EXPECT_FLOAT_EQ(third.kl_divergence, second.kl_divergence) << "two identical verifications must report the same divergence";

        // And one verification after another must not accumulate in the tracker either: the
        // history belongs to the call that produced it.
        auto& tracker = spec_runner->get_logprob_tracker();
        EXPECT_EQ(tracker.get_history().size(), draft_tokens.size()) << "the tracker holds one call's records, not every call's";
    }

    TEST_F(SpeculativeDecodingTest, TreeAttentionMaskApplication) {
        // Tree attention is not implemented: requesting it must fail fast (a tree
        // mask is never silently dropped), it must not "apply" a no-op.
        SpeculativeDecodingConfig config;
        config.enable_tree_attention = true;
        config.draft_depth = 3;
        EXPECT_THROW(spec_runner->configure(config), std::exception) << "enable_tree_attention=true must be rejected, not silently no-oped";
    }

    TEST_F(SpeculativeDecodingTest, TreeAttentionDisabled) {
        // The default path — chain-only drafts — does not request the tree mask;
        // configure() and apply_tree_attention_mask() both complete cleanly (the
        // mask is the identity for a chain) and report the honest flag value.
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

        // The name of this case is about a count and it asserted nothing. draft_depth is the
        // number of tokens the drafter may propose per step, so the result cannot exceed it and
        // a configured depth of five must not produce more.
        EXPECT_LE(static_cast<int>(draft_tokens.size()), 5) << "the drafter proposed more tokens than draft_depth allows";
    }

    // Regression: the runner hardcoded sequence id 0 for its scratch sequence. Sequence 0 is
    // the FIRST id create_sequence() hands out, so any caller holding it -- the ordinary case
    // -- made both entry points throw "Sequence 0 already exists" before doing any work.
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

    // Regression: a partially-rejected draft ran rollback_kv_state(), which freed EVERY
    // active sequence. Measured before the fix with two unrelated caller sequences (701,
    // 702) and an acceptance threshold the draft could not meet: decode() returned with
    // get_active_sequences() at 0 and both sequences gone.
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

    // Whatever the verification outcome, the runner's own scratch sequence is released.
    // Before the split between caller-owned and runner-owned sequences, the commit path left
    // the verify sequence behind and the rollback path took the caller's sequences with it.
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
        // Full decode() path: the draft pass is replayed on the verify sequence
        // with one draft + one target forward per position (not 2k-1 appends), and
        // each drafted token is scored against its own position's logits. The
        // no-op forward leaves logits garbage, so no acceptance is guaranteed —
        // the test guards the accounting/lifecycle (no throw, no over-append,
        // bounded output, tracker consistent).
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
            // Stage on the host and upload: logits is a device buffer, so writing
            // logits.data() from the CPU segfaults.
            std::vector<float> h(128);
            for (int i = 0; i < 128; ++i) {
                h[i] = static_cast<float>(i);
            }
            logits.copy_from(h.data(), 128);
        };

        auto draft_tokens = spec_runner->generate_draft_tokens(embeddings, 32, stream, forward_fn);
        EXPECT_EQ(static_cast<int>(draft_tokens.size()), 1);
        EXPECT_GE(draft_tokens[0], 0);
        EXPECT_LT(draft_tokens[0], 128);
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

    // The draft is SAMPLED with the configured temperature and then VERIFIED without it:
    //
    //   generate_draft_tokens:  probs[i] = std::exp((logits[i] - max_logit) / temperature);
    //   verify_draft_tokens:    sum += std::exp(logits[i] - max_logit);   // no temperature
    //
    // Speculative decoding's acceptance rule min(1, p_target/p_draft) is rejection sampling: it is
    // only the correct ratio when p_draft is the distribution the token was actually drawn from.
    // At temperature 1 the two coincide, which is the only temperature any existing case uses.
    //
    // The observable consequence is a reported probability that cannot be the one sampling used.
    // With a strongly peaked distribution and a high temperature, a tail token is reachable by the
    // sampler but softmax_prob() reports a probability so small that the ratio becomes degenerate.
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

        // The token the sampler would reach with measurable probability at T = 8, but essentially
        // none at T = 1.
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

        // The probability the caller is shown has to be the one the draft was drawn from, i.e. the
        // configured temperature's.
        EXPECT_NEAR(reported, at_configured_temperature, at_configured_temperature * 0.01)
            << "reported " << reported << ", configured-temperature softmax gives " << at_configured_temperature << ", unit-temperature gives " << at_unit_temperature;
    }

    TEST_F(SpeculativeDecodingTest, VerifyOutOfBoundsToken) {
        const int vocab_size = 256;
        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);

        // Stage on the host and upload (device writes from the CPU segfault).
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

    // compute_average_kl_divergence() divided by history_.size() while its numerator skipped every
    // entry whose probability underflowed to zero, so each skipped entry diluted the answer.
    //
    // Measured: nine entries with draft log-prob -1e30 (exp underflows to 0) plus one real entry
    // contributing 0.3466 gave a total of 0.3466 and an average of 0.0347 instead of 0.3466.
    //
    // A confident draft model produces exactly those underflowed entries, so the more confident
    // the draft, the more the reported divergence was understated -- the opposite of what a quality
    // signal is for.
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

}  // namespace cuda::inference
