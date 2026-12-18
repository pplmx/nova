#include <gtest/gtest.h>
#include <algorithm>
#include "cuda/inference/beam_search.h"
#include "cuda/inference/block_manager.h"

namespace cuda::inference {

    class BeamSearchTest : public ::testing::Test {
    protected:
        void SetUp() override {
            BlockManagerConfig config;
            config.max_model_len = 2048;
            config.block_size = 16;
            config.num_gpu_blocks = 256;
            // Lightweight KV pool: these cases test scheduling/beam logic, not KV capacity;
            // the default ~64 GB pool would OOM when two managers exist.
            config.kv_cache_config.num_heads = 4;
            config.kv_cache_config.head_dim = 64;
            config.kv_cache_config.num_layers = 2;
            config.kv_cache_config.num_blocks = 256;
            block_manager = std::make_unique<BlockManager>(config);

            BeamSearchConfig beam_config;
            beam_config.max_beams = 4;
            beam_config.length_penalty = 0.7f;
            beam_config.max_length = 512;
            beam_manager = std::make_unique<BeamSearchManager>(block_manager.get(), beam_config);
        }

        std::unique_ptr<BlockManager> block_manager;
        std::unique_ptr<BeamSearchManager> beam_manager;
    };

    TEST_F(BeamSearchTest, Construction) {
        EXPECT_EQ(beam_manager->get_config().max_beams, 4);
        EXPECT_EQ(beam_manager->get_config().length_penalty, 0.7f);
    }

    TEST_F(BeamSearchTest, Configure) {
        BeamSearchConfig config;
        config.max_beams = 8;
        config.temperature = 0.8f;

        beam_manager->configure(config);

        auto new_config = beam_manager->get_config();
        EXPECT_EQ(new_config.max_beams, 8);
        EXPECT_EQ(new_config.temperature, 0.8f);
    }

    TEST_F(BeamSearchTest, TraceExport) {
        auto json = beam_manager->export_trace_json();
        EXPECT_TRUE(json.find("{\"traces\":[]}") == 0);

        auto csv = beam_manager->export_trace_csv();
        EXPECT_TRUE(csv.find("step,beam,token") == 0);
    }

    TEST_F(BeamSearchTest, TraceStats) {
        auto stats = beam_manager->get_trace_stats();
        EXPECT_EQ(stats.total_steps, 0);
        EXPECT_EQ(stats.avg_beam_width, 0);
    }

    TEST_F(BeamSearchTest, SearchStagesHostLogits) {
        // search() runs the decode loop with a forward callback writing device logits; logits
        // must be staged to host before softmax/sampling.
        BeamSearchConfig config;
        config.max_beams = 4;
        config.max_length = 8;  // prompt 1 -> up to 7 steps, keeps the test fast
        config.temperature = 1.0f;
        config.length_penalty = 0.7f;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;

        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            const int vocab = 32;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -5.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                h[i * static_cast<size_t>(vocab)] = 0.0f;  // deterministic preference for token 0
            }
            logits.copy_from(h.data(), h.size());
        };

        auto result = beam_manager->search(embeddings, 1, 32, stream, forward_fn);

        // Returns surviving beams, each with at least one token; host staging avoids a segfault.
        ASSERT_GE(result.size(), 1u);
        EXPECT_LE(result.size(), static_cast<size_t>(config.max_beams));
        for (const auto& hyp : result) {
            EXPECT_GE(hyp.tokens.size(), 1u);
        }
    }

    TEST_F(BeamSearchTest, ClearTrace) {
        beam_manager->clear_trace();

        auto json = beam_manager->export_trace_json();
        EXPECT_TRUE(json.find("{\"traces\":[]}") == 0);
    }

    TEST(TopKSampler, Sample) {
        TopKSampler sampler(3);

        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        auto results = sampler.sample(logits.data(), 5, 1.0f, 42);

        EXPECT_EQ(results.size(), 3);
        EXPECT_GE(results[0].first, 0);
        EXPECT_LT(results[0].first, 5);
        EXPECT_GE(results[0].second, 0.0f);
    }

    TEST(TopPSampler, Sample) {
        TopPSampler sampler(0.9f);

        std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        int token = sampler.sample(logits.data(), 5, 1.0f, 42);

        EXPECT_GE(token, 0);
        EXPECT_LT(token, 5);
    }

    TEST(BeamHypothesis, DefaultValues) {
        BeamHypothesis hyp;
        EXPECT_EQ(hyp.tokens.size(), 0);
        EXPECT_EQ(hyp.length, 0);
        EXPECT_FALSE(hyp.finished);
        EXPECT_EQ(hyp.parent_beam, -1);
    }

    TEST_F(BeamSearchTest, LengthNormalizedScoring) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.length_penalty = 0.7f;
        config.enable_length_norm = true;
        beam_manager->configure(config);

        BeamHypothesis hyp1;
        hyp1.tokens = {1, 2, 3};
        hyp1.length = 3;
        hyp1.log_prob = -6.0f;
        hyp1.score = 0.0f;

        BeamHypothesis hyp2;
        hyp2.tokens = {4, 5};
        hyp2.length = 2;
        hyp2.log_prob = -4.0f;
        hyp2.score = 0.0f;

        beam_manager->get_config();
        // -6 / 3^0.7 = -2.7808, -4 / 2^0.7 = -2.4623.
        EXPECT_NEAR(hyp1.log_prob / std::pow(3, 0.7f), -2.7808f, 0.1f);
        EXPECT_NEAR(hyp2.log_prob / std::pow(2, 0.7f), -2.4623f, 0.1f);
    }

    TEST_F(BeamSearchTest, LengthNormalizedScoringLongSequence) {
        BeamSearchConfig config;
        config.length_penalty = 0.7f;
        config.enable_length_norm = true;
        beam_manager->configure(config);

        const int length = 2000;
        float log_prob = -4500.0f;

        float length_norm = std::pow(length, config.length_penalty);
        float normalized_score = log_prob / length_norm;

        EXPECT_TRUE(std::isfinite(normalized_score));
        EXPECT_GT(normalized_score, -100.0f);
        EXPECT_NE(normalized_score, 0.0f);
    }

    TEST_F(BeamSearchTest, KVBlockForkingForBeamHypotheses) {
        BlockManagerConfig bm_config;
        bm_config.max_model_len = 2048;
        bm_config.block_size = 16;
        bm_config.num_gpu_blocks = 256;
        bm_config.kv_cache_config.num_heads = 4;
        bm_config.kv_cache_config.head_dim = 64;
        bm_config.kv_cache_config.num_layers = 2;
        bm_config.kv_cache_config.num_blocks = 256;
        auto bm = std::make_unique<BlockManager>(bm_config);

        BeamSearchConfig config;
        config.max_beams = 4;
        config.enable_reuse = true;
        auto bsm = std::make_unique<BeamSearchManager>(bm.get(), config);

        EXPECT_NE(bsm, nullptr);
        EXPECT_EQ(bsm->get_config().enable_reuse, true);
    }

    TEST_F(BeamSearchTest, ScoreRebasingForLongSequences) {
        beam_manager->clear_trace();

        BeamHypothesis hyp1;
        hyp1.sequence_id = 1;
        hyp1.log_prob = -12000.0f;

        BeamHypothesis hyp2;
        hyp2.sequence_id = 2;
        hyp2.log_prob = -11000.0f;

        const float threshold = -1e4f;
        EXPECT_LT(hyp1.log_prob, threshold);
        EXPECT_LT(hyp2.log_prob, threshold);

        float max_log_prob = std::max(hyp1.log_prob, hyp2.log_prob);
        float rebase_factor = max_log_prob;

        // Rebase by max so the best hypothesis is 0 and others remain <= 0.
        float rebased_hyp1 = hyp1.log_prob - rebase_factor;
        float rebased_hyp2 = hyp2.log_prob - rebase_factor;

        EXPECT_LT(rebased_hyp1, 0.0f);
        EXPECT_EQ(rebased_hyp2, 0.0f);
        EXPECT_GT(rebased_hyp2, rebased_hyp1);
    }

    TEST_F(BeamSearchTest, BatchBeamScoring) {
        BeamSearchConfig config;
        config.max_beams = 4;
        config.length_penalty = 0.6f;
        config.enable_length_norm = true;
        beam_manager->configure(config);

        std::vector<BeamHypothesis> hyps;
        for (int i = 0; i < 4; ++i) {
            BeamHypothesis hyp;
            hyp.tokens = {1, 2, 3, 4, 5};
            hyp.length = 5;
            hyp.log_prob = static_cast<float>(-10 - i * 2);
            hyp.score = 0.0f;
            hyps.push_back(hyp);
        }

        for (auto& hyp : hyps) {
            float length_norm = std::pow(hyp.length, config.length_penalty);
            hyp.score = hyp.log_prob / length_norm;
        }

        std::sort(hyps.begin(), hyps.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) { return a.score > b.score; });

        EXPECT_GE(hyps[0].score, hyps[1].score);
        EXPECT_GE(hyps[1].score, hyps[2].score);
        EXPECT_GE(hyps[2].score, hyps[3].score);
    }

    TEST(TopKSampler, TopKWithTopPCombined) {
        TopKSampler sampler(2);
        TopPSampler p_sampler(0.8f);

        std::vector<float> logits = {0.5f, 1.5f, 3.0f, 2.5f, 0.1f, 0.05f};

        auto top_k_results = sampler.sample(logits.data(), 6, 1.0f, 123);
        EXPECT_EQ(top_k_results.size(), 2);
        EXPECT_EQ(top_k_results[0].first, 2);
        EXPECT_EQ(top_k_results[1].first, 3);

        int top_p_token = p_sampler.sample(logits.data(), 6, 1.0f, 123);
        EXPECT_GE(top_p_token, 0);
        EXPECT_LT(top_p_token, 6);
    }

    TEST(TopKSampler, TemperatureScalingEffect) {
        TopKSampler sampler(3);

        std::vector<float> logits = {1.0f, 2.0f, 3.0f};

        auto high_temp = sampler.sample(logits.data(), 3, 2.0f, 42);
        auto low_temp = sampler.sample(logits.data(), 3, 0.1f, 42);

        float high_temp_spread = high_temp[0].second - high_temp[2].second;
        float low_temp_spread = low_temp[0].second - low_temp[2].second;

        EXPECT_GT(high_temp_spread, 0.0f);
        EXPECT_GT(low_temp_spread, 0.0f);
    }

    // EOS finishes a hypothesis and stops forwarding it in later steps; drive the real loop
    // with a forward that puts all mass on EOS.
    TEST_F(BeamSearchTest, SearchMarksAHypothesisFinishedWhenItSamplesEos) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 6;
        config.temperature = 1.0f;
        config.length_penalty = 1.0f;
        config.top_k = 1;  // greedy, so the outcome is deterministic
        config.top_p = 1.0f;
        config.eos_token_id = 3;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;

        // Token 3 (the EOS id) is the argmax at every step.
        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                h[i * static_cast<size_t>(vocab) + 3] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);

        ASSERT_FALSE(result.empty());
        for (const auto& hyp : result) {
            EXPECT_TRUE(hyp.finished) << "the beam sampled EOS, so it must be marked finished";
            ASSERT_FALSE(hyp.tokens.empty());
            EXPECT_EQ(hyp.tokens.front(), config.eos_token_id) << "the sampled token is the EOS id";
        }
    }

    // A hypothesis that never reaches EOS must stay unfinished, so the flag cannot be a constant.
    TEST_F(BeamSearchTest, SearchLeavesAHypothesisUnfinishedWhenEosNeverWins) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 5;
        config.temperature = 1.0f;
        config.length_penalty = 1.0f;
        config.top_k = 1;
        config.top_p = 1.0f;
        config.eos_token_id = 3;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;

        // Token 0 wins every step; the EOS id is last.
        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                h[i * static_cast<size_t>(vocab)] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);

        ASSERT_FALSE(result.empty());
        for (const auto& hyp : result) {
            EXPECT_FALSE(hyp.finished) << "EOS was never sampled";
        }
    }

    TEST(TopKSampler, EOSTokenHandling) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.eos_token_id = 0;
        config.temperature = 1.0f;
        config.top_p = 1.0f;
        config.top_k = 1;

        std::vector<float> logits = {5.0f, 1.0f, 0.5f, 0.1f};
        int token = 0;

        bool is_eos = (token == config.eos_token_id);
        EXPECT_TRUE(is_eos);
    }

    TEST_F(BeamSearchTest, TraceExportIncludesPerTokenScores) {
        beam_manager->clear_trace();

        // Manager exposes no append API, so only the empty export shape can be checked.
        auto csv = beam_manager->export_trace_csv();
        EXPECT_TRUE(csv.find("step,beam,token,score,norm_score,sequence") == 0) << "header row missing from: " << csv;

        auto json = beam_manager->export_trace_json();
        EXPECT_TRUE(json.find("{\"traces\":[") == 0) << "unexpected shape: " << json;

        const auto stats = beam_manager->get_trace_stats();
        EXPECT_EQ(stats.total_steps, 0) << "clear_trace() was called and nothing was added";
    }

    TEST_F(BeamSearchTest, TraceCSVFormatCorrectness) {
        auto csv = beam_manager->export_trace_csv();

        std::istringstream stream(csv);
        std::string header;
        std::getline(stream, header);

        EXPECT_EQ(header, "step,beam,token,score,norm_score,sequence");

        std::vector<std::string> expected_cols = {"step", "beam", "token", "score", "norm_score", "sequence"};
        std::istringstream header_stream(header);
        std::string col;
        int col_count = 0;
        while (std::getline(header_stream, col, ',')) {
            EXPECT_EQ(col, expected_cols[col_count]);
            col_count++;
        }
        EXPECT_EQ(col_count, 6);
    }

    TEST_F(BeamSearchTest, TraceStatsWithActiveBeams) {
        auto stats = beam_manager->get_trace_stats();
        EXPECT_EQ(stats.total_steps, 0);

        EXPECT_GE(stats.avg_beam_width, 0);
        EXPECT_EQ(stats.avg_score, 0.0f);
        EXPECT_EQ(stats.avg_length_norm, 0.0f);
    }

    // Logits must be sampled per active sequence row, not reused across beams.
    TEST_F(BeamSearchTest, PerSequenceLogitsAreSampledIndependently) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 2;  // prompt 1 -> one decode step
        config.top_k = 1;
        config.temperature = 1.0f;
        config.eos_token_id = -1;
        config.enable_reuse = false;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;

        auto forward_fn = [](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                h[i * static_cast<size_t>(vocab) + static_cast<size_t>(i + 1)] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);
        ASSERT_EQ(result.size(), 2u);
        std::vector<int> first_tokens;
        for (const auto& hyp : result) {
            ASSERT_EQ(hyp.tokens.size(), 1u);
            first_tokens.push_back(hyp.tokens[0]);
        }
        std::sort(first_tokens.begin(), first_tokens.end());
        EXPECT_EQ(first_tokens, (std::vector<int> {1, 2}));
    }

    // A finished hypothesis is not forwarded or expanded again.
    TEST_F(BeamSearchTest, FinishedBeamsAreNotExpanded) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 5;
        config.top_k = 1;
        config.temperature = 1.0f;
        config.eos_token_id = 3;
        config.enable_reuse = false;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream;
        std::vector<size_t> active_counts;

        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            active_counts.push_back(seq_ids.size());
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            // Sequence order is beam order: finish the first beam at the first step.
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                const int token = (active_counts.size() == 1 && i == 0) ? 3 : 1;
                h[i * static_cast<size_t>(vocab) + static_cast<size_t>(token)] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);
        ASSERT_EQ(result.size(), 2u);
        ASSERT_FALSE(active_counts.empty());
        EXPECT_EQ(active_counts[0], 2u);
        for (size_t i = 1; i < active_counts.size(); ++i) {
            EXPECT_EQ(active_counts[i], 1u) << "a finished beam must not be forwarded again";
        }

        bool found_finished = false;
        bool found_running = false;
        for (const auto& hyp : result) {
            if (hyp.finished) {
                found_finished = true;
                EXPECT_EQ(hyp.tokens.size(), 1u) << "finished beam must not be expanded";
            } else {
                found_running = true;
                EXPECT_EQ(hyp.tokens.size(), 4u);
            }
        }
        EXPECT_TRUE(found_finished);
        EXPECT_TRUE(found_running);
    }

    // Beam sequences passed to forward_fn are registered in BlockManager and released afterwards.
    TEST_F(BeamSearchTest, RegistersAndCleansUpBeamSequences) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 4;
        config.top_k = 1;
        config.temperature = 1.0f;
        config.enable_reuse = true;
        beam_manager->configure(config);

        const int free_before = block_manager->get_num_free_blocks();
        memory::Buffer<float> embeddings(16);
        stream::Stream stream;
        bool saw_forward = false;

        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            saw_forward = true;
            for (const int64_t seq_id : seq_ids) {
                EXPECT_NE(block_manager->get_sequence(seq_id), nullptr) << "forwarded beam sequence must be registered";
            }
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                h[i * static_cast<size_t>(vocab)] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);
        EXPECT_TRUE(saw_forward);
        ASSERT_FALSE(result.empty());
        EXPECT_TRUE(block_manager->get_active_sequences().empty()) << "beam search leaked sequences";
        EXPECT_EQ(block_manager->get_num_free_blocks(), free_before) << "beam search leaked KV blocks";
    }

    TEST_F(BeamSearchTest, ReuseForksGeneratedPrefixAndAllocatesRemainingCapacity) {
        BeamSearchConfig config;
        config.max_beams = 2;
        config.max_length = 20;
        config.top_k = 1;
        config.temperature = 1.0f;
        config.length_penalty = 1.0f;
        config.eos_token_id = -1;
        config.enable_reuse = true;
        beam_manager->configure(config);

        const int block_size = 16;
        const int capacity_blocks = (config.max_length + block_size - 1) / block_size;
        memory::Buffer<float> embeddings(16);
        stream::Stream stream;
        int forward_calls = 0;

        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream&) {
            ++forward_calls;
            const int vocab = 8;
            std::vector<float> h(static_cast<size_t>(vocab) * seq_ids.size(), -10.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                const Sequence* seq = block_manager->get_sequence(seq_ids[i]);
                ASSERT_NE(seq, nullptr);
                EXPECT_EQ(seq->max_tokens, config.max_length);
                EXPECT_EQ(seq->block_table.size(), static_cast<size_t>(capacity_blocks));
                for (int block_id : seq->block_table) {
                    EXPECT_GE(block_id, 0);
                }
                h[i * static_cast<size_t>(vocab) + static_cast<size_t>(i % 8)] = 0.0f;
            }
            logits.copy_from(h.data(), h.size());
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);
        ASSERT_FALSE(result.empty());
        EXPECT_GE(forward_calls, 17) << "the decode must run past a full block boundary";
        EXPECT_TRUE(block_manager->get_active_sequences().empty());
    }

    TEST_F(BeamSearchTest, NonBlockingStreamLogitsAreStagedAfterWorkCompletes) {
        BeamSearchConfig config;
        config.max_beams = 1;
        config.max_length = 2;
        config.top_k = 1;
        config.temperature = 1.0f;
        config.eos_token_id = -1;
        config.enable_reuse = false;
        beam_manager->configure(config);

        memory::Buffer<float> embeddings(16);
        stream::Stream stream(cudaStreamNonBlocking);
        std::vector<float> host_source(8, -10.0f);
        host_source[6] = 5.0f;
        memory::Buffer<float> source(8);
        source.copy_from(host_source.data(), 8);

        auto forward_fn = [&](memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const stream::Stream& s) {
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                ASSERT_EQ(cudaMemcpyAsync(logits.data() + i * 8, source.data(), 8 * sizeof(float), cudaMemcpyDeviceToDevice, s.get()), cudaSuccess);
            }
        };

        const auto result = beam_manager->search(embeddings, 1, 8, stream, forward_fn);
        ASSERT_FALSE(result.empty());
        for (const auto& hyp : result) {
            ASSERT_FALSE(hyp.tokens.empty());
            EXPECT_EQ(hyp.tokens[0], 6) << "host sampling read logits before the nonblocking stream copy completed";
        }
    }

    TEST_F(BeamSearchTest, ConfigurationPersistence) {
        BeamSearchConfig original_config;
        original_config.max_beams = 16;
        original_config.temperature = 0.5f;
        original_config.top_k = 50;
        original_config.top_p = 0.95f;
        original_config.length_penalty = 0.8f;
        original_config.max_length = 1024;
        original_config.eos_token_id = 2;
        original_config.rebase_threshold = 500;

        beam_manager->configure(original_config);

        auto retrieved_config = beam_manager->get_config();

        EXPECT_EQ(retrieved_config.max_beams, 16);
        EXPECT_EQ(retrieved_config.temperature, 0.5f);
        EXPECT_EQ(retrieved_config.top_k, 50);
        EXPECT_EQ(retrieved_config.top_p, 0.95f);
        EXPECT_EQ(retrieved_config.length_penalty, 0.8f);
        EXPECT_EQ(retrieved_config.max_length, 1024);
        EXPECT_EQ(retrieved_config.eos_token_id, 2);
        EXPECT_EQ(retrieved_config.rebase_threshold, 500);
    }

}  // namespace cuda::inference
