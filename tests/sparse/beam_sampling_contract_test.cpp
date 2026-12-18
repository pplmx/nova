/**
 * @file beam_sampling_contract_test.cpp
 * @brief Contracts for the beam-search sampling path and configuration bounds
 */

#include <cuda/inference/beam_search.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuda::inference::test {

    namespace {

        using cuda::inference::BeamHypothesis;
        using cuda::inference::BeamSearchConfig;
        using cuda::inference::BeamSearchManager;
        using cuda::inference::TopKSampler;
        using cuda::inference::TopPSampler;

        /// Runs `call` and returns the exception message, or an empty string.
        template <typename Callable>
        std::string message_from(Callable&& call) {
            try {
                call();
            } catch (const std::exception& error) {
                return error.what();
            }
            return {};
        }

        /// Drives search() with constant logits so a case can look at what was emitted.
        std::vector<BeamHypothesis> search_with_logits(const BeamSearchConfig& config, const std::vector<float>& logits, int prompt_length = 1) {
            BeamSearchManager manager(nullptr, config);
            cuda::memory::Buffer<float> embeddings(16);
            cuda::stream::Stream stream;

            const int vocab = static_cast<int>(logits.size());
            auto forward_fn = [&logits](cuda::memory::Buffer<float>& out, const std::vector<int64_t>& seq_ids, const cuda::stream::Stream&) {
                std::vector<float> rows(seq_ids.size() * logits.size());
                for (size_t i = 0; i < seq_ids.size(); ++i) {
                    std::copy(logits.begin(), logits.end(), rows.begin() + static_cast<std::ptrdiff_t>(i * logits.size()));
                }
                out.copy_from(rows.data(), rows.size());
            };
            return manager.search(embeddings, prompt_length, vocab, stream, forward_fn);
        }

        /// Constant-logits config: no EOS, no reuse, a fixed number of decode steps.
        BeamSearchConfig base_config(int steps, int beams = 4) {
            BeamSearchConfig config;
            config.max_beams = beams;
            config.max_length = steps + 1;  // prompt length 1
            config.eos_token_id = 99;       // never sampled, so no beam stops early
            config.enable_reuse = false;
            return config;
        }

    }  // namespace

    // The default config (top_k = 1, top_p = 1.0) must be greedy.
    TEST(BeamSamplingContractTest, TopKOfOneIsGreedy) {
        const BeamSearchConfig config = base_config(25);
        ASSERT_EQ(config.top_k, 1) << "this case is about the default top_k";
        ASSERT_EQ(config.top_p, 1.0f) << "and the default top_p";

        // Token 0 is the argmax with p ~ 0.65; the rest share the remainder.
        const std::vector<BeamHypothesis> result = search_with_logits(config, {2.0f, 1.0f, 1.0f, 1.0f, 1.0f});

        int total = 0;
        int non_argmax = 0;
        for (const auto& hypothesis : result) {
            ASSERT_FALSE(hypothesis.tokens.empty());
            for (int token : hypothesis.tokens) {
                ++total;
                if (token != 0) {
                    ++non_argmax;
                }
            }
        }
        ASSERT_GT(total, 0);
        EXPECT_EQ(non_argmax, 0) << non_argmax << " of " << total << " emitted tokens were not the argmax";
    }

    // Beams in a step must not all draw the same pseudo-random value.
    TEST(BeamSamplingContractTest, TopKSpreadsItsDrawAcrossBeams) {
        BeamSearchConfig config = base_config(25);
        config.top_k = 4;
        config.top_p = 1.0f;

        // Four equally likely candidates, then a token with no chance. A uniform draw over
        // the top-4 set must reach all four.
        const std::vector<BeamHypothesis> result = search_with_logits(config, {1.0f, 1.0f, 1.0f, 1.0f, -20.0f});

        int per_token[4] = {0, 0, 0, 0};
        for (const auto& hypothesis : result) {
            for (int token : hypothesis.tokens) {
                if (token >= 0 && token < 4) {
                    ++per_token[token];
                }
            }
        }

        int distinct = 0;
        for (int count : per_token) {
            if (count > 0) {
                ++distinct;
            }
        }
        EXPECT_GE(distinct, 2) << "all draws landed on one token: " << per_token[0] << "/" << per_token[1] << "/" << per_token[2] << "/" << per_token[3];

        // And the beams must not all be carbon copies of each other.
        bool all_identical = true;
        for (size_t i = 1; i < result.size(); ++i) {
            if (result[i].tokens != result[0].tokens) {
                all_identical = false;
                break;
            }
        }
        EXPECT_FALSE(all_identical) << "every beam emitted the same sequence";
    }

    // The two knobs must compose: top_p narrows the top-k set rather than being ignored.
    TEST(BeamSamplingContractTest, TopPNarrowsTheTopKSet) {
        // Tokens 0 and 1 carry almost all the mass; 2 and 3 are far behind. With top_k = 4
        // and top_p = 0.5 only the leading token survives, so nothing else may be emitted.
        BeamSearchConfig config = base_config(25);
        config.top_k = 4;
        config.top_p = 0.5f;

        const std::vector<BeamHypothesis> result = search_with_logits(config, {4.0f, 1.0f, -6.0f, -6.0f});

        for (const auto& hypothesis : result) {
            for (int token : hypothesis.tokens) {
                EXPECT_LE(token, 1) << "top_p = 0.5 excludes the tail, but token " << token << " was emitted";
            }
        }
    }

    // With length normalisation disabled, scores must still be written for ranking.
    TEST(BeamSamplingContractTest, RankingIsByLogProbabilityWhenNormalisationIsOff) {
        BeamSearchConfig config = base_config(11);
        config.enable_length_norm = false;
        config.top_k = 4;
        config.top_p = 0.9f;

        const std::vector<BeamHypothesis> result = search_with_logits(config, {1.2f, 1.0f, 0.8f, 0.6f, -20.0f});

        ASSERT_GE(result.size(), 2u);
        for (const auto& hypothesis : result) {
            EXPECT_FLOAT_EQ(hypothesis.score, hypothesis.log_prob) << "score must be the ranking key, not a leftover 0.0f";
        }
        for (size_t i = 1; i < result.size(); ++i) {
            EXPECT_GE(result[i - 1].log_prob, result[i].log_prob) << "beam " << i << " is ranked above a better one";
        }
    }

    // The enabled path must keep the documented normalisation.
    TEST(BeamSamplingContractTest, RankingIsByLengthNormalisedScoreWhenEnabled) {
        BeamSearchConfig config = base_config(11);
        config.enable_length_norm = true;
        config.length_penalty = 0.7f;
        config.top_k = 4;
        config.top_p = 0.9f;

        const std::vector<BeamHypothesis> result = search_with_logits(config, {1.2f, 1.0f, 0.8f, 0.6f, -20.0f});

        ASSERT_GE(result.size(), 2u);
        for (size_t i = 0; i < result.size(); ++i) {
            const float expected = result[i].length > 0 ? result[i].log_prob / std::pow(static_cast<float>(result[i].length), config.length_penalty) : result[i].log_prob;
            EXPECT_FLOAT_EQ(result[i].score, expected) << "beam " << i;
            if (i > 0) {
                EXPECT_GE(result[i - 1].score, result[i].score);
            }
        }
    }

    // A null BlockManager with default enable_reuse = true must be a no-op.
    TEST(BeamSamplingContractTest, NullBlockManagerIsUsableWithReuseEnabled) {
        BeamSearchConfig config = base_config(4, 2);
        config.enable_reuse = true;
        ASSERT_EQ(config.enable_reuse, BeamSearchConfig {}.enable_reuse) << "the default is what crashed";

        // Constructing and running on nullptr must be no-ops.
        BeamSearchManager manager(nullptr, config);
        cuda::memory::Buffer<float> embeddings(16);
        cuda::stream::Stream stream;
        const std::vector<float> logits = {1.0f, 1.0f, 1.0f, 1.0f};
        auto forward_fn = [&logits](cuda::memory::Buffer<float>& out, const std::vector<int64_t>& seq_ids, const cuda::stream::Stream&) {
            std::vector<float> rows(seq_ids.size() * logits.size());
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                std::copy(logits.begin(), logits.end(), rows.begin() + static_cast<std::ptrdiff_t>(i * logits.size()));
            }
            out.copy_from(rows.data(), rows.size());
        };

        EXPECT_NO_THROW({
            const auto result = manager.search(embeddings, 1, 4, stream, forward_fn);
            EXPECT_EQ(result.size(), 2u);
        });
    }

    // The config is the first thing every decode step divides by or indexes with, so it is
    // checked where it is set rather than after a forward pass has run.
    TEST(BeamSamplingContractTest, ConstructorRejectsAConfigThatCannotWork) {
        const auto rejection = [](BeamSearchConfig config) { return message_from([&config] { BeamSearchManager manager(nullptr, config); }); };

        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.max_beams = 0;
                         return c;
                     }())
                         .empty())
            << "max_beams = 0 ran a search that returned nothing, as a success";
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.max_beams = -4;
                         return c;
                     }())
                         .empty())
            << "max_beams = -4 surfaced as vector::reserve";
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.top_k = 0;
                         return c;
                     }())
                         .empty());
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.top_p = 0.0f;
                         return c;
                     }())
                         .empty());
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.top_p = 1.5f;
                         return c;
                     }())
                         .empty());
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.temperature = 0.0f;
                         return c;
                     }())
                         .empty());
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.length_penalty = -0.7f;
                         return c;
                     }())
                         .empty());
        EXPECT_FALSE(rejection([] {
                         BeamSearchConfig c;
                         c.length_penalty = std::numeric_limits<float>::quiet_NaN();
                         return c;
                     }())
                         .empty());

        // The defaults must stay valid, or every caller breaks.
        EXPECT_TRUE(rejection(BeamSearchConfig {}).empty());
    }

    TEST(BeamSamplingContractTest, ConfigureRejectsTheSameConfigsAsTheConstructor) {
        BeamSearchConfig valid;
        BeamSearchManager manager(nullptr, valid);

        BeamSearchConfig bad;
        bad.max_beams = 0;
        const std::string message = message_from([&] { manager.configure(bad); });

        EXPECT_FALSE(message.empty()) << "configure() is the documented way to change the bounds";
        EXPECT_EQ(manager.get_config().max_beams, valid.max_beams) << "a rejected config must not be stored";
    }

    // TopKSampler must reject non-positive k instead of returning empty or throwing an
    // unrelated error.
    TEST(BeamSamplingContractTest, TopKRequiresAPositiveK) {
        const auto rejection = [](int k) {
            return message_from([k] {
                TopKSampler sampler(k);
                const std::vector<float> logits = {1.0f, 2.0f};
                (void)sampler.sample(logits.data(), 2, 1.0f, 7);
            });
        };

        const std::string zero = rejection(0);
        EXPECT_FALSE(zero.empty()) << "k = 0 is not a valid truncation";
        EXPECT_NE(zero.find("TopKSampler"), std::string::npos) << zero;

        const std::string negative = rejection(-1);
        EXPECT_FALSE(negative.empty());
        EXPECT_EQ(negative.find("vector"), std::string::npos) << "the error should name the argument, not a container: " << negative;

        EXPECT_TRUE(rejection(1).empty());
    }

    // Top-P samplers must reject out-of-range p.
    TEST(BeamSamplingContractTest, TopPRequiresAProbability) {
        const auto rejection = [](float p) {
            return message_from([p] {
                TopPSampler sampler(p);
                const std::vector<float> logits = {3.0f, 2.0f, 1.0f};
                (void)sampler.sample(logits.data(), 3, 1.0f, 7);
            });
        };

        for (float bad : {0.0f, -0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
            const std::string message = rejection(bad);
            EXPECT_FALSE(message.empty()) << "top_p = " << bad << " was accepted";
            EXPECT_NE(message.find("top_p"), std::string::npos) << message;
        }

        EXPECT_TRUE(rejection(1.0f).empty()) << "the upper bound is inclusive";
        EXPECT_TRUE(rejection(0.5f).empty());
    }

    // search() must reject invalid vocab_size and prompts that leave no room to generate.
    TEST(BeamSamplingContractTest, SearchRejectsArgumentsItCannotHonour) {
        BeamSearchConfig config = base_config(4, 2);
        BeamSearchManager manager(nullptr, config);
        cuda::memory::Buffer<float> embeddings(16);
        cuda::stream::Stream stream;
        const std::vector<float> logits = {1.0f, 1.0f};
        auto forward_fn = [&logits](cuda::memory::Buffer<float>& out, const std::vector<int64_t>& seq_ids, const cuda::stream::Stream&) {
            std::vector<float> rows(seq_ids.size() * logits.size());
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                std::copy(logits.begin(), logits.end(), rows.begin() + static_cast<std::ptrdiff_t>(i * logits.size()));
            }
            out.copy_from(rows.data(), rows.size());
        };

        const std::string zero_vocab = message_from([&] { (void)manager.search(embeddings, 1, 0, stream, forward_fn); });
        EXPECT_NE(zero_vocab.find("vocab_size"), std::string::npos) << "the error should be about the argument, not the allocator: " << zero_vocab;

        const std::string negative_vocab = message_from([&] { (void)manager.search(embeddings, 1, -8, stream, forward_fn); });
        EXPECT_NE(negative_vocab.find("vocab_size"), std::string::npos) << negative_vocab;

        const std::string no_room = message_from([&] { (void)manager.search(embeddings, config.max_length, 2, stream, forward_fn); });
        EXPECT_FALSE(no_room.empty()) << "prompt_length == max_length leaves nothing to decode";
        EXPECT_NE(no_room.find("prompt_length"), std::string::npos) << no_room;
    }

}  // namespace cuda::inference::test
