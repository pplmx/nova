#include "cuda/inference/speculative_decoding.h"
#include "cuda/inference/beam_search.h"
#include "cuda/device/error.h"
#include <algorithm>
#include <cmath>
#include <random>

namespace cuda::inference {

    namespace {

        // Reject any configuration flag that selects a feature this module does not
        // implement: the config used to silently advertise tree attention,
        // async drafting, EAGLE-3 and xgrammar while every path ran plain chain-only
        // drafting — the per-flag no-ops made the advertised features a silent lie.
        // Fail fast at the two configuration boundaries (constructor / configure) so a
        // caller opting in gets an explicit "not implemented" error instead of
        // spending tokens on a decode that never did what the flags promised.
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

        // Host-side probability of `token_id` under the softmax of a single
        // next-token logits row (`n` entries, max-shifted for stability). Used by both
        // verify_draft_tokens() (one shared row) and decode() (per-position rows).
        /// Probability of `token_id` under the softmax of one logits row, at `temperature`.
        ///
        /// The temperature is not optional and has no default: the draft is SAMPLED with
        /// `sample_from_logits(..., temperature, ...)`, so the probability attached to a drafted
        /// token has to come from the same distribution, or the acceptance ratio min(1, p/q) is
        /// comparing two different ones. This function ignored the temperature entirely, which
        /// agreed with the sampler only at T == 1. Measured with a peaked 16-token distribution at
        /// T = 8: the token the sampler could reach at 0.0541 was reported at 4.537e-05 -- the
        /// unit-temperature value, 1192 times smaller.
        ///
        /// `temperature <= 0` is greedy sampling (the argmax), which `sample_from_logits` handles as
        /// a separate branch; there is no distribution to report for it, so the same degeneracy is
        /// reproduced here: every other token has probability 0.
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
        // Divide by the entries that actually contributed, not by history_.size().
        //
        // compute_total_kl_divergence() skips an entry when either probability underflows to
        // zero, but this divisor was the whole history, so every skipped entry diluted the
        // answer. Measured with nine entries whose draft log-prob is -1e30 (exp underflows to 0)
        // and one real entry contributing 0.3466: the total was 0.3466 and the average came back
        // 0.0347 instead of 0.3466.
        //
        // This is the shape quantize/benchmark.cpp was fixed for -- a numerator that counts only
        // the measured elements over a denominator that counts them all. It matters here because
        // a confident draft model produces exactly those underflowed entries, so the more
        // confident the draft, the more the reported divergence was understated.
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
        // The snapshot is a savepoint for the KV state this runner owns, and it must never
        // reach beyond that.
        //
        // It used to copy every ACTIVE sequence in the BlockManager, and rollback then called
        // free_sequence() on each of them. A caller's own live requests were therefore
        // destroyed whenever a draft was partially rejected: measured with two unrelated
        // sequences (701, 702) active and a draft that failed acceptance, decode() returned
        // with both gone and get_active_sequences() at 0. The runner cannot restore a
        // sequence it deleted, and BlockManager offers no truncate, so a snapshot covering
        // another owner's sequences is a delete list rather than a savepoint.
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

        // Discard only the sequences that were in the snapshot, i.e. the ones this runner
        // created. A caller's sequences were never recorded, so they cannot be lost here.
        for (const int64_t seq_id : kv_snapshot_->sequence_ids) {
            block_manager_->free_sequence(seq_id);
            owned_sequences_.erase(std::remove(owned_sequences_.begin(), owned_sequences_.end(), seq_id), owned_sequences_.end());
        }

        kv_snapshot_.reset();
    }

    void SpeculativeDecodingRunner::commit_kv_state() {
        // Nothing to undo: commit means what the accepted positions wrote stays where it is.
        // The scratch sequence holding it is released by decode() itself, which is the only
        // place that knows the forward passes are finished with it.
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
        // The runner used to hardcode id 0 for its scratch sequence, so any caller that owned
        // sequence 0 -- the first one create_sequence() hands out, i.e. the ordinary case --
        // made generate_draft_tokens() and decode() throw "Sequence 0 already exists".
        // Measured with a single caller sequence id 0: both entry points threw before doing
        // any work.
        //
        // Scan for an id no one holds. Scratch ids are negative so they can never collide
        // with the non-negative ids a caller hands out, and the scan is bounded so a
        // misbehaving caller cannot spin here.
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

            // sample_from_logits is a host function; the draft logits live on the
            // device, so stage a host copy before sampling (reading Buffer::data()
            // on the CPU would dereference device memory and segfault).
            std::vector<float> h_logits(vocab_size);
            logits.copy_to(h_logits.data(), vocab_size);
            uint64_t seed = static_cast<uint64_t>(step) * 1000 + rng();

            int token = sample_from_logits(h_logits.data(), vocab_size, temperature, seed);
            draft_tokens.push_back(token);

            block_manager_->append_tokens(seq_id, 1);
        }

        // The draft scratch sequence is not part of the KV state a rollback restores: it is
        // released here, before any snapshot is taken. Registering it would leave a dangling
        // id in owned_sequences_.
        block_manager_->free_sequence(seq_id);

        return draft_tokens;
    }

    VerificationResult SpeculativeDecodingRunner::verify_draft_tokens(const std::vector<int>& draft_tokens,
                                                                      const memory::Buffer<float>& draft_logits,
                                                                      const memory::Buffer<float>& target_logits,
                                                                      const stream::Stream& stream) {
        (void)stream;
        apply_tree_attention_mask(static_cast<int>(draft_tokens.size()), stream);

        // The tracker accumulates and compute_average_kl_divergence() divides by the whole
        // history, so without this reset a verification reported an average diluted by every
        // verification before it. Measured: two IDENTICAL calls reported -0.032491285 and
        // -0.043321714, and after three calls the tracker held three records for one drafted
        // token per call. decode() already cleared it at the top of its body -- this entry point
        // is callable on its own and did not, so the two disagreed about what the tracker holds.
        //
        // Each call now describes exactly the tokens it verified, which is what the figure it
        // reports back is computed from.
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

        // The logits live on the device; stage host copies before the softmax
        // math below (reading Buffer::data() from the CPU segfaults).
        std::vector<float> h_draft(n);
        std::vector<float> h_target(n);
        draft_logits.copy_to(h_draft.data(), n);
        target_logits.copy_to(h_target.data(), n);
        const float* draft_data = h_draft.data();
        const float* target_data = h_target.data();

        if (n == 0) {
            return result;
        }

        // Both drafts share this single logits pair (the caller supplies one row
        // per model), so each token is scored against the same probabilities —
        // this is the single-position contract of verify_draft_tokens().
        //
        // Resolved exactly as generate_draft_tokens() resolves it, so the probability reported
        // here is the one the draft was drawn from.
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
        // Chain-only drafts (the only path this runner generates) make the tree
        // mask the identity, so there is nothing to apply here. The constructor /
        // configure() reject enable_tree_attention=true, so this guard is a
        // defensive backstop in case a config reaches the runner some other way
        // A requested tree mask must never be silently dropped.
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

        // Replay the draft pass on a fresh verify sequence and collect per-position
        // logits. At step j the sequence holds prompt + t_1..t_{j-1}, so both
        // models predict t_j there (the bool selects draft vs target on a
        // dual-model backend — same contract generate_draft_tokens() uses). The
        // old code appended (k-1) then k tokens (2k-1 total), which both polluted
        // the verify prefix and could exceed max_tokens when max_draft_depth < 2k-1.
        const int64_t verify_seq_id = acquire_sequence_id();
        block_manager_->create_sequence(verify_seq_id, prompt_length + k);
        owned_sequences_.push_back(verify_seq_id);

        // Taken AFTER the verify sequence exists, so the savepoint covers exactly what this
        // runner owns and a rollback releases it. Taken before, the snapshot was always
        // empty and only release_owned_sequences() cleared up -- the same outcome by a
        // longer route.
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

        // The verify sequence is scratch however the verification went. rollback_kv_state()
        // already released it and dropped it from owned_sequences_; this covers the commit
        // path, where nothing else would.
        release_owned_sequences();

        return output_tokens;
    }

}  // namespace cuda::inference
