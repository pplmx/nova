#include "cuda/inference/speculative_decoding.h"
#include "cuda/inference/beam_search.h"
#include "cuda/device/error.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace cuda::inference {

    namespace {

        // Fail fast when a config requests an unimplemented feature.
        [[noreturn]] void throw_unimplemented(const char* feature, const char* flag) {
            throw std::runtime_error(std::string("SpeculativeDecodingRunner: ") + feature + " is not implemented (config flag " + flag + "); set " + flag
                                     + "=false to use the supported chain-only path");
        }

        void validate_implemented_features(const SpeculativeDecodingConfig& config) {
            if (config.enable_tree_attention) {
                throw_unimplemented("tree-masked draft attention", "enable_tree_attention");
            }
            if (config.enable_async_draft) {
                throw_unimplemented("asynchronous draft generation", "enable_async_draft");
            }
            if (config.enable_eagle3) {
                throw_unimplemented("EAGLE-3 draft heads", "enable_eagle3");
            }
            if (config.enable_xgrammar) {
                throw_unimplemented("xgrammar grammar constraints", "enable_xgrammar");
            }
        }

        int sample_from_logits(const float* logits, int vocab_size, float temperature, uint64_t seed) {
            if (temperature <= 0.0f) {
                int max_idx = 0;
                float max_val = logits[0];
                for (int i = 1; i < vocab_size; ++i) {
                    if (logits[i] > max_val) {
                        max_val = logits[i];
                        max_idx = i;
                    }
                }
                return max_idx;
            }

            std::vector<float> probs(vocab_size);
            float max_logit = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                max_logit = std::max(max_logit, logits[i]);
            }

            float sum = 0.0f;
            for (int i = 0; i < vocab_size; ++i) {
                probs[i] = std::exp((logits[i] - max_logit) / temperature);
                sum += probs[i];
            }

            for (int i = 0; i < vocab_size; ++i) {
                probs[i] /= sum;
            }

            std::vector<std::pair<int, float>> sorted(vocab_size);
            for (int i = 0; i < vocab_size; ++i) {
                sorted[i] = {i, probs[i]};
            }
            std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

            float cumsum = 0.0f;
            float target = static_cast<float>(seed % 10000) / 10000.0f;
            cumsum = 0.0f;
            for (int i = 0; i < vocab_size; ++i) {
                cumsum += sorted[i].second;
                if (cumsum >= target) {
                    return sorted[i].first;
                }
            }

            return sorted[0].first;
        }

        /// Probability of `token_id` under the softmax of one logits row at `temperature`.
        /// Must match the sampler's temperature so the acceptance ratio compares the same
        /// distributions. temperature <= 0 is greedy: 1 for the argmax, 0 otherwise.
        float softmax_prob(const float* logits, int n, int token_id, float temperature) {
            float max_logit = logits[0];
            for (int i = 1; i < n; ++i) {
                max_logit = std::max(max_logit, logits[i]);
            }

            if (temperature <= 0.0f) {
                // Greedy: the argmax holds all the mass. Ties are broken toward the lowest index,
                // matching the sampling loop's `>` comparison.
                int argmax = 0;
                for (int i = 1; i < n; ++i) {
                    if (logits[i] > logits[argmax]) {
                        argmax = i;
                    }
                }
                return (token_id == argmax) ? 1.0f : 0.0f;
            }

            float sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                sum += std::exp((logits[i] - max_logit) / temperature);
            }
            return std::exp((logits[token_id] - max_logit) / temperature) / sum;
        }

    }  // anonymous namespace

    void LogProbTracker::record(int token_id, float log_prob, float draft_log_prob, bool accepted) {
        LogProbEntry entry {.token_id = token_id, .log_prob = log_prob, .draft_log_prob = draft_log_prob, .accepted = accepted};
        history_.push_back(entry);
    }

    float LogProbTracker::compute_total_kl_divergence() const {
        float total_kl = 0.0f;
        for (const auto& entry : history_) {
            float p = std::exp(entry.log_prob);
            float q = std::exp(entry.draft_log_prob);
            if (p > 0.0f && q > 0.0f) {
                total_kl += p * std::log(p / q);
            }
        }
        return total_kl;
    }

    float LogProbTracker::compute_average_kl_divergence() const {
        if (history_.empty()) {
            return 0.0f;
        }
        // Average only over entries that contribute (nonzero probabilities).
        float total_kl = 0.0f;
        size_t contributing = 0;
        for (const auto& entry : history_) {
            const float p = std::exp(entry.log_prob);
            const float q = std::exp(entry.draft_log_prob);
            if (p > 0.0f && q > 0.0f) {
                total_kl += p * std::log(p / q);
                ++contributing;
            }
        }

        // 0 when nothing could be compared, which is what an empty history already answered.
        if (contributing == 0) {
            return 0.0f;
        }
        return total_kl / static_cast<float>(contributing);
    }

    int LogProbTracker::num_accepted() const {
        int count = 0;
        for (const auto& entry : history_) {
            if (entry.accepted) {
                count++;
            }
        }
        return count;
    }

    int LogProbTracker::num_rejected() const {
        return static_cast<int>(history_.size()) - num_accepted();
    }

    void LogProbTracker::clear() {
        history_.clear();
    }

    SpeculativeDecodingRunner::SpeculativeDecodingRunner(BlockManager* block_manager, const SpeculativeDecodingConfig& config)
        : block_manager_(block_manager),
          config_(config),
          logprob_tracker_() {
        validate_implemented_features(config_);
    }

    void SpeculativeDecodingRunner::configure(const SpeculativeDecodingConfig& config) {
        validate_implemented_features(config);
        config_ = config;
    }

    void SpeculativeDecodingRunner::snapshot_kv_state() {
        // Snapshot only scratch sequences this runner owns, never caller sequences.
        kv_snapshot_ = KVCacheSnapshot {};
        kv_snapshot_->sequence_ids = owned_sequences_;
        kv_snapshot_->num_blocks.clear();
        for (const int64_t seq_id : owned_sequences_) {
            const Sequence* seq = block_manager_->get_sequence(seq_id);
            kv_snapshot_->num_blocks.push_back(seq != nullptr ? static_cast<int>(seq->block_table.size()) : 0);
        }
    }

    void SpeculativeDecodingRunner::rollback_kv_state() {
        if (!kv_snapshot_) {
            return;
        }

        // Free only the snapshotted owned sequences.
        for (const int64_t seq_id : kv_snapshot_->sequence_ids) {
            block_manager_->free_sequence(seq_id);
            owned_sequences_.erase(std::remove(owned_sequences_.begin(), owned_sequences_.end(), seq_id), owned_sequences_.end());
        }

        kv_snapshot_.reset();
    }

    void SpeculativeDecodingRunner::commit_kv_state() {
        // Nothing to undo; decode() releases the scratch sequence.
        kv_snapshot_.reset();
    }

    void SpeculativeDecodingRunner::release_owned_sequences() {
        std::vector<int64_t> owned;
        owned.swap(owned_sequences_);
        for (const int64_t seq_id : owned) {
            block_manager_->free_sequence(seq_id);
        }
    }

    int64_t SpeculativeDecodingRunner::acquire_sequence_id() {
        // Scan bounded negative ids so scratch sequences never collide with caller ids.
        static constexpr int64_t FIRST_SCRATCH_ID = -2;
        static constexpr int64_t LAST_SCRATCH_ID = FIRST_SCRATCH_ID - 1'000'000;

        for (int64_t candidate = FIRST_SCRATCH_ID; candidate >= LAST_SCRATCH_ID; --candidate) {
            if (block_manager_->get_sequence(candidate) == nullptr) {
                return candidate;
            }
        }
        throw std::runtime_error("SpeculativeDecodingRunner::acquire_sequence_id: no free scratch sequence id");
    }

    std::vector<int> SpeculativeDecodingRunner::generate_draft_tokens(
        const memory::Buffer<float>& prompt_embeddings,
        int prompt_length,
        const stream::Stream& stream,
        std::function<void(memory::Buffer<float>&, const std::vector<int64_t>&, bool, const stream::Stream&)> forward_fn) {
        std::vector<int> draft_tokens;
        draft_tokens.reserve(config_.draft_depth);

        const int64_t seq_id = acquire_sequence_id();
        block_manager_->create_sequence(seq_id, prompt_length + config_.max_draft_depth);

        const int vocab_size = config_.vocab_size > 0 ? config_.vocab_size : 32000;
        memory::Buffer<float> logits(vocab_size);

        std::mt19937 rng(static_cast<unsigned int>(seq_id));
        float temperature = config_.temperature > 0.0f ? config_.temperature : 0.8f;

        for (int step = 0; step < config_.draft_depth; ++step) {
            std::vector<int64_t> seq_ids = {seq_id};
            forward_fn(logits, seq_ids, false, stream);

            // Stage device logits on host for host-side sampling.
            std::vector<float> h_logits(vocab_size);
            logits.copy_to(h_logits.data(), vocab_size);
            uint64_t seed = static_cast<uint64_t>(step) * 1000 + rng();

            int token = sample_from_logits(h_logits.data(), vocab_size, temperature, seed);
            draft_tokens.push_back(token);

            block_manager_->append_tokens(seq_id, 1);
        }

        // Release scratch sequence before any snapshot is taken.
        block_manager_->free_sequence(seq_id);

        return draft_tokens;
    }

    VerificationResult SpeculativeDecodingRunner::verify_draft_tokens(const std::vector<int>& draft_tokens,
                                                                      const memory::Buffer<float>& draft_logits,
                                                                      const memory::Buffer<float>& target_logits,
                                                                      const stream::Stream& stream) {
        (void)stream;
        apply_tree_attention_mask(static_cast<int>(draft_tokens.size()), stream);

        // Reset the tracker so the result describes only this call's tokens.
        logprob_tracker_.clear();

        VerificationResult result;
        result.tokens.reserve(draft_tokens.size());
        result.num_accepted = 0;
        result.kl_divergence = 0.0f;

        const int vocab_size = config_.vocab_size > 0 ? config_.vocab_size : 32000;

        // Use the actual logits buffer size: callers may pass buffers smaller than
        // config_.vocab_size (which defaults to a large value), and reading or
        // copying beyond the buffer is out-of-bounds.
        const size_t n = std::min(static_cast<size_t>(vocab_size), std::min(draft_logits.size(), target_logits.size()));

        // Stage device logits on host for softmax math.
        std::vector<float> h_draft(n);
        std::vector<float> h_target(n);
        draft_logits.copy_to(h_draft.data(), n);
        target_logits.copy_to(h_target.data(), n);
        const float* draft_data = h_draft.data();
        const float* target_data = h_target.data();

        if (n == 0) {
            return result;
        }

        // Both models share one logits row per verify; resolve temperature exactly as
        // generate_draft_tokens() does.
        const float sampling_temperature = config_.temperature > 0.0f ? config_.temperature : 0.8f;
        constexpr float epsilon = 1e-8f;
        for (size_t i = 0; i < draft_tokens.size(); ++i) {
            int token_id = draft_tokens[i];
            if (token_id < 0 || static_cast<size_t>(token_id) >= n) {
                continue;
            }

            const float draft_prob = softmax_prob(draft_data, static_cast<int>(n), token_id, sampling_temperature);
            const float target_prob = softmax_prob(target_data, static_cast<int>(n), token_id, sampling_temperature);

            float acceptance;
            if (draft_prob > epsilon) {
                acceptance = std::fmin(1.0f, target_prob / draft_prob);
            } else {
                acceptance = 0.0f;
            }

            bool accepted = acceptance >= config_.acceptance_threshold;

            DraftToken dt {.token_id = token_id, .draft_prob = draft_prob, .target_prob = target_prob, .accepted = accepted};
            result.tokens.push_back(dt);

            if (accepted) {
                result.num_accepted++;
            }

            logprob_tracker_.record(token_id, std::log(target_prob + epsilon), std::log(draft_prob + epsilon), accepted);
        }

        result.kl_divergence = logprob_tracker_.compute_average_kl_divergence();

        return result;
    }

    float SpeculativeDecodingRunner::compute_kl_divergence(const std::vector<DraftToken>& tokens,
                                                           const memory::Buffer<float>& draft_logits,
                                                           const memory::Buffer<float>& target_logits) const {
        (void)draft_logits;
        (void)target_logits;

        float kl = 0.0f;
        for (const auto& token : tokens) {
            if (token.draft_prob > 0.0f && token.target_prob > 0.0f) {
                kl += token.target_prob * std::log(token.target_prob / token.draft_prob);
            }
        }
        return kl;
    }

    void SpeculativeDecodingRunner::apply_tree_attention_mask(int num_draft_tokens, const stream::Stream& stream) {
        (void)num_draft_tokens;
        (void)stream;
        // Chain-only drafts make the tree mask the identity; reject tree attention
        // if it reaches the runner anyway.
        if (config_.enable_tree_attention) {
            throw std::runtime_error(
                "SpeculativeDecodingRunner::apply_tree_attention_mask: tree "
                "attention is not implemented — draft generation is chain-only "
                "(set enable_tree_attention=false)");
        }
    }

    std::vector<int> SpeculativeDecodingRunner::decode(const memory::Buffer<float>& prompt_embeddings,
                                                       int prompt_length,
                                                       const stream::Stream& stream,
                                                       std::function<void(memory::Buffer<float>&, const std::vector<int64_t>&, bool, const stream::Stream&)> forward_fn) {
        logprob_tracker_.clear();
        draft_tokens_ = generate_draft_tokens(prompt_embeddings, prompt_length, stream, forward_fn);

        const int k = static_cast<int>(draft_tokens_.size());
        const int vocab_size = config_.vocab_size > 0 ? config_.vocab_size : 32000;

        // No drafted tokens: nothing to verify. Commit (nothing changed) and
        // return empty rather than forwarding on an empty verify sequence.
        if (k == 0) {
            commit_kv_state();
            return {};
        }

        // Replay the draft pass on a verify sequence: at step j both models predict t_j
        // from prompt + t_1..t_{j-1}.
        const int64_t verify_seq_id = acquire_sequence_id();
        block_manager_->create_sequence(verify_seq_id, prompt_length + k);
        owned_sequences_.push_back(verify_seq_id);

        // Snapshot after the verify sequence exists so rollback covers it.
        snapshot_kv_state();

        std::vector<int64_t> seq_ids = {verify_seq_id};

        memory::Buffer<float> draft_logits(vocab_size);
        memory::Buffer<float> target_logits(vocab_size);
        std::vector<std::vector<float>> h_draft(static_cast<size_t>(k));
        std::vector<std::vector<float>> h_target(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            forward_fn(draft_logits, seq_ids, true, stream);
            forward_fn(target_logits, seq_ids, false, stream);
            h_draft[static_cast<size_t>(j)].resize(vocab_size);
            h_target[static_cast<size_t>(j)].resize(vocab_size);
            draft_logits.copy_to(h_draft[static_cast<size_t>(j)].data(), vocab_size);
            target_logits.copy_to(h_target[static_cast<size_t>(j)].data(), vocab_size);
            block_manager_->append_tokens(verify_seq_id, 1);
        }

        // Verify each draft token against the logits of its own position.
        std::vector<int> output_tokens;
        int num_accepted = 0;
        // Same resolution as generate_draft_tokens() and verify_draft_tokens().
        const float sampling_temperature = config_.temperature > 0.0f ? config_.temperature : 0.8f;
        constexpr float epsilon = 1e-8f;
        for (int j = 0; j < k; ++j) {
            const int token_id = draft_tokens_[static_cast<size_t>(j)];
            const float draft_prob = softmax_prob(h_draft[static_cast<size_t>(j)].data(), vocab_size, token_id, sampling_temperature);
            const float target_prob = softmax_prob(h_target[static_cast<size_t>(j)].data(), vocab_size, token_id, sampling_temperature);

            float acceptance;
            if (draft_prob > epsilon) {
                acceptance = std::fmin(1.0f, target_prob / draft_prob);
            } else {
                acceptance = 0.0f;
            }

            const bool accepted = acceptance >= config_.acceptance_threshold;
            if (accepted) {
                num_accepted++;
                output_tokens.push_back(token_id);
            }
            logprob_tracker_.record(token_id, std::log(target_prob + epsilon), std::log(draft_prob + epsilon), accepted);
        }

        if (num_accepted < k) {
            rollback_kv_state();
        } else {
            commit_kv_state();
        }

        // Release the scratch verify sequence on the commit path too.
        release_owned_sequences();

        return output_tokens;
    }

}  // namespace cuda::inference
