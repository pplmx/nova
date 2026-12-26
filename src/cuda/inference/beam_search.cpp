#include "cuda/inference/beam_search.h"
#include "cuda/device/error.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace cuda::inference {

    namespace {

        /// Validate vocab_size > 0 and temperature > 0 for the samplers.
        void validate_sampling_inputs(int vocab_size, float temperature, const char* fn) {
            if (vocab_size <= 0) {
                throw std::invalid_argument(std::string(fn) + ": vocab_size must be positive, got " + std::to_string(vocab_size));
            }
            if (!(temperature > 0.0f)) {
                throw std::invalid_argument(std::string(fn) + ": temperature must be positive, got " + std::to_string(temperature));
            }
        }

        /// top_p is a cumulative probability and must be in (0, 1].
        void validate_top_p(float p, const char* fn) {
            if (!(p > 0.0f && p <= 1.0f)) {
                throw std::invalid_argument(std::string(fn) + ": top_p must be in (0, 1], got " + std::to_string(p));
            }
        }

        /// Validate beam-search configuration values before decoding starts.
        void validate_beam_config(const BeamSearchConfig& config, const char* fn) {
            if (config.max_beams < 1) {
                throw std::invalid_argument(std::string(fn) + ": max_beams must be at least 1, got " + std::to_string(config.max_beams));
            }
            if (config.top_k < 1) {
                throw std::invalid_argument(std::string(fn) + ": top_k must be at least 1, got " + std::to_string(config.top_k));
            }
            validate_top_p(config.top_p, fn);
            if (!(config.temperature > 0.0f)) {
                throw std::invalid_argument(std::string(fn) + ": temperature must be positive, got " + std::to_string(config.temperature));
            }
            // length_penalty is the exponent in length^penalty. A negative exponent turns
            // the normaliser into a multiplier of the length, which rewards long sequences
            // instead of penalising them; a NaN one makes every score NaN and every
            // comparison in the sorts false.
            if (!std::isfinite(config.length_penalty) || config.length_penalty < 0.0f) {
                throw std::invalid_argument(std::string(fn) + ": length_penalty must be finite and non-negative, got " + std::to_string(config.length_penalty));
            }
        }

    }  // namespace

    TopKSampler::TopKSampler(int k)
        : k_(k) {
        // k is how many tokens survive and must be at least 1.
        if (k < 1) {
            throw std::invalid_argument("TopKSampler: k must be at least 1, got " + std::to_string(k));
        }
    }

    std::vector<std::pair<int, float>> TopKSampler::sample(const float* logits, int vocab_size, float temperature, uint64_t seed) {
        validate_sampling_inputs(vocab_size, temperature, "TopKSampler::sample");

        const int effective_k = std::min(k_, vocab_size);
        std::vector<std::pair<int, float>> top_k(effective_k);

        std::vector<float> probs(static_cast<size_t>(vocab_size));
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

        std::vector<int> indices(vocab_size);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + effective_k, indices.end(), [&probs](int a, int b) { return probs[a] > probs[b]; });

        // Shuffle each run of tied probabilities so ties are broken uniformly.
        std::mt19937 rng(static_cast<uint64_t>(seed));
        int run_start = 0;
        for (int i = 1; i <= effective_k; ++i) {
            const bool run_ends = (i == effective_k) || (std::abs(probs[indices[i]] - probs[indices[i - 1]]) >= 1e-6f);
            if (!run_ends) {
                continue;
            }
            if (i - run_start > 1) {
                std::shuffle(indices.begin() + run_start, indices.begin() + i, rng);
            }
            run_start = i;
        }

        for (int i = 0; i < effective_k; ++i) {
            top_k[i] = {indices[i], probs[indices[i]]};
        }

        return top_k;
    }

    TopPSampler::TopPSampler(float p)
        : p_(p) {
        validate_top_p(p_, "TopPSampler");
    }

    int TopPSampler::sample(const float* logits, int vocab_size, float temperature, uint64_t seed) {
        validate_sampling_inputs(vocab_size, temperature, "TopPSampler::sample");

        std::vector<float> probs(static_cast<size_t>(vocab_size));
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

        std::vector<std::pair<int, float>> sorted(static_cast<size_t>(vocab_size));
        for (int i = 0; i < vocab_size; ++i) {
            sorted[i] = {i, probs[i]};
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

        float cumsum = 0.0f;
        int cutoff = vocab_size;
        for (int i = 0; i < vocab_size; ++i) {
            cumsum += sorted[i].second;
            if (cumsum >= p_) {
                cutoff = i + 1;
                break;
            }
        }

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float target = dist(rng) * cumsum;
        cumsum = 0.0f;
        for (int i = 0; i < cutoff; ++i) {
            cumsum += sorted[i].second;
            if (cumsum >= target) {
                return sorted[i].first;
            }
        }

        return sorted[0].first;
    }

    BeamSearchManager::BeamSearchManager(BlockManager* block_manager, const BeamSearchConfig& config)
        : block_manager_(block_manager),
          config_(config),
          rng_(42) {
        validate_beam_config(config_, "BeamSearchManager");
    }

    void BeamSearchManager::configure(const BeamSearchConfig& config) {
        // Validate before replacing the active config.
        validate_beam_config(config, "BeamSearchManager::configure");
        config_ = config;
    }

    int64_t BeamSearchManager::allocate_sequence_id() {
        int64_t id = next_sequence_id_++;
        while (block_manager_ != nullptr && block_manager_->get_sequence(id) != nullptr) {
            id = next_sequence_id_++;
        }
        return id;
    }

    void BeamSearchManager::initialize_beams(int prompt_length) {
        hypotheses_.clear();
        hypotheses_.reserve(config_.max_beams);

        try {
            for (int i = 0; i < config_.max_beams; ++i) {
                BeamHypothesis hyp;
                hyp.sequence_id = allocate_sequence_id();
                hyp.tokens = {};
                hyp.score = 0.0f;
                hyp.log_prob = 0.0f;
                hyp.length = prompt_length;
                hyp.finished = false;
                hyp.parent_beam = -1;
                hyp.kv_source_sequence = -1;
                hypotheses_.push_back(hyp);
                if (block_manager_ != nullptr) {
                    block_manager_->create_sequence(hyp.sequence_id, config_.max_length);
                }
            }
        } catch (...) {
            if (block_manager_ != nullptr) {
                for (const auto& hyp : hypotheses_) {
                    block_manager_->free_sequence(hyp.sequence_id);
                }
            }
            hypotheses_.clear();
            throw;
        }
    }

    void BeamSearchManager::compute_length_normalized_scores() {
        // score is used for pruning and ranking, so it must be set on both paths.
        if (!config_.enable_length_norm) {
            for (auto& hyp : hypotheses_) {
                hyp.score = hyp.log_prob;
            }
            return;
        }

        for (auto& hyp : hypotheses_) {
            if (hyp.length > 0) {
                float length_norm = std::pow(hyp.length, config_.length_penalty);
                hyp.score = hyp.log_prob / length_norm;
            } else {
                hyp.score = hyp.log_prob;
            }
        }
    }

    void BeamSearchManager::prune_beams() {
        compute_length_normalized_scores();

        std::sort(hypotheses_.begin(), hypotheses_.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) { return a.score > b.score; });

        if (static_cast<int>(hypotheses_.size()) > config_.max_beams) {
            hypotheses_.resize(config_.max_beams);
        }
    }

    void BeamSearchManager::rebase_scores() {
        if (hypotheses_.empty()) {
            return;
        }

        float max_log_prob = hypotheses_[0].log_prob;
        for (const auto& hyp : hypotheses_) {
            max_log_prob = std::max(max_log_prob, hyp.log_prob);
        }

        const float threshold = -1e4f;
        if (max_log_prob < threshold) {
            const float rebase_factor = max_log_prob;
            for (auto& hyp : hypotheses_) {
                hyp.log_prob -= rebase_factor;
            }
            for (auto& entry : trace_) {
                entry.score -= rebase_factor;
            }
        }
    }

    int BeamSearchManager::sample_token(const float* logits, int vocab_size, uint64_t seed) {
        // top_k = 1 is greedy; otherwise top-k and top-p narrow the candidates before sampling.
        const int effective_k = std::min(config_.top_k, vocab_size);

        if (effective_k <= 1) {
            int best = 0;
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[i] > logits[best]) {
                    best = i;
                }
            }
            return best;
        }

        TopKSampler k_sampler(effective_k);
        const auto candidates = k_sampler.sample(logits, vocab_size, config_.temperature, seed);

        // top_p = 1 keeps every one of the k candidates; a smaller value keeps the shortest
        // prefix whose cumulative probability reaches p, and always at least one token.
        size_t keep = candidates.size();
        if (config_.top_p < 1.0f) {
            keep = 0;
            float cumulative = 0.0f;
            for (const auto& candidate : candidates) {
                cumulative += candidate.second;
                ++keep;
                if (cumulative >= config_.top_p) {
                    break;
                }
            }
            if (keep == 0) {
                keep = 1;
            }
        }

        float total = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            total += candidates[i].second;
        }
        if (!(total > 0.0f)) {
            return candidates[0].first;
        }

        // Independent of the seed's low-order structure: the seed selects the stream, this
        // draw selects within it.
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::uniform_real_distribution<float> dist(0.0f, total);
        const float target = dist(rng);

        float cumulative = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            cumulative += candidates[i].second;
            if (target <= cumulative) {
                return candidates[i].first;
            }
        }
        return candidates[keep - 1].first;
    }

    void BeamSearchManager::clear_trace() {
        trace_.clear();
    }

    std::vector<BeamHypothesis> BeamSearchManager::search(const memory::Buffer<float>& prompt_embeddings,
                                                          int prompt_length,
                                                          int vocab_size,
                                                          const stream::Stream& stream,
                                                          std::function<void(memory::Buffer<float>&, const std::vector<int64_t>&, const stream::Stream&)> forward_fn) {
        // Validate vocab_size and prompt_length before allocating logits or looping.
        if (vocab_size <= 0) {
            throw std::invalid_argument("BeamSearchManager::search: vocab_size must be positive, got " + std::to_string(vocab_size));
        }
        if (prompt_length < 0 || prompt_length >= config_.max_length) {
            throw std::invalid_argument("BeamSearchManager::search: prompt_length must be in [0, max_length), got " + std::to_string(prompt_length) + " with max_length "
                                        + std::to_string(config_.max_length));
        }

        initialize_beams(prompt_length);
        clear_trace();

        std::vector<int64_t> created_ids;
        if (block_manager_ != nullptr) {
            created_ids.reserve(static_cast<size_t>(config_.max_beams) * 2);
            for (const auto& hyp : hypotheses_) {
                created_ids.push_back(hyp.sequence_id);
            }
        }
        struct SequenceCleanup {
            BlockManager* manager;
            std::vector<int64_t>* ids;
            ~SequenceCleanup() {
                if (manager != nullptr) {
                    for (const int64_t id : *ids) {
                        manager->free_sequence(id);
                    }
                }
            }
        } cleanup {block_manager_, &created_ids};

        const auto register_sequence = [&](int64_t new_id, int64_t parent_id, int generated_tokens) {
            if (block_manager_ == nullptr) {
                return;
            }
            if (config_.enable_reuse && parent_id >= 0) {
                auto* kv_cache = block_manager_->get_kv_cache();
                if (kv_cache != nullptr) {
                    block_manager_->create_sequence(new_id, 0);
                    created_ids.push_back(new_id);
                    Sequence* child = block_manager_->get_sequence(new_id);
                    const int block_size = kv_cache->get_block_size_tokens();
                    const int capacity_blocks = (config_.max_length + block_size - 1) / block_size;
                    int prefix_blocks = generated_tokens > 0 ? (generated_tokens + block_size - 1) / block_size : 0;
                    // `generated_tokens` is the full sequence length (prompt + generated),
                    // so prompt KV blocks are preserved in the forked prefix.
                    prefix_blocks = std::min(prefix_blocks, capacity_blocks);
                    if (child != nullptr) {
                        child->max_tokens = config_.max_length;
                        child->block_table.assign(static_cast<size_t>(capacity_blocks), -1);
                    }
                    if (prefix_blocks > 0) {
                        const auto forked = kv_cache->fork_prefix_blocks(parent_id, new_id, prefix_blocks);
                        if (child != nullptr) {
                            for (size_t i = 0; i < forked.size() && i < child->block_table.size(); ++i) {
                                child->block_table[i] = forked[i]->block_id;
                            }
                        }
                    }
                    // Release the parent before allocating the child's remaining capacity so
                    // the transition does not transiently double the beam's KV footprint.
                    block_manager_->free_sequence(parent_id);
                    block_manager_->allocate_remaining_blocks(new_id);
                    return;
                }
            }
            block_manager_->create_sequence(new_id, config_.max_length);
            created_ids.push_back(new_id);
        };

        for (int step = 0; step < config_.max_length - prompt_length; ++step) {
            std::vector<int> active_indices;
            std::vector<int64_t> seq_ids;
            active_indices.reserve(hypotheses_.size());
            seq_ids.reserve(hypotheses_.size());
            for (size_t i = 0; i < hypotheses_.size(); ++i) {
                if (!hypotheses_[i].finished) {
                    active_indices.push_back(static_cast<int>(i));
                    seq_ids.push_back(hypotheses_[i].sequence_id);
                }
            }

            if (seq_ids.empty()) {
                break;
            }

            memory::Buffer<float> logits(static_cast<size_t>(vocab_size) * seq_ids.size());
            // Zero the buffer so callbacks that write fewer rows do not leave uninitialised logits.
            logits.fill(0.0f);
            forward_fn(logits, seq_ids, stream);

            // Stage device logits on host for host-side sampling: one row per active sequence.
            stream.synchronize();
            std::vector<float> h_logits(static_cast<size_t>(vocab_size) * seq_ids.size());
            logits.copy_to(h_logits.data(), h_logits.size());
            validate_sampling_inputs(vocab_size, config_.temperature, "BeamSearch::step");

            next_hypotheses_.clear();
            for (const auto& hyp : hypotheses_) {
                if (hyp.finished) {
                    next_hypotheses_.push_back(hyp);
                }
            }

            for (size_t k = 0; k < active_indices.size(); ++k) {
                const int hyp_index = active_indices[k];
                const auto& hyp = hypotheses_[static_cast<size_t>(hyp_index)];
                const float* logits_data = h_logits.data() + k * static_cast<size_t>(vocab_size);

                const uint64_t seed = static_cast<uint64_t>(step) * 1000 + static_cast<uint64_t>(hyp_index);
                const int token = sample_token(logits_data, vocab_size, seed);

                BeamHypothesis new_hyp;
                new_hyp.sequence_id = allocate_sequence_id();
                new_hyp.tokens = hyp.tokens;
                new_hyp.tokens.push_back(token);
                new_hyp.length = hyp.length + 1;
                new_hyp.parent_beam = hyp_index;
                new_hyp.kv_source_sequence = hyp.sequence_id;

                float max_logit = logits_data[0];
                for (int i = 1; i < vocab_size; ++i) {
                    max_logit = std::max(max_logit, logits_data[i]);
                }
                float sum = 0.0f;
                for (int i = 0; i < vocab_size; ++i) {
                    sum += std::exp((logits_data[i] - max_logit) / config_.temperature);
                }
                const float prob = std::exp((logits_data[token] - max_logit) / config_.temperature) / sum;
                const float token_log_prob = std::log(prob + 1e-10f);
                new_hyp.log_prob = hyp.log_prob + token_log_prob;

                new_hyp.finished = (token == config_.eos_token_id);

                register_sequence(new_hyp.sequence_id, hyp.sequence_id, new_hyp.length);
                if (block_manager_ != nullptr) {
                    block_manager_->free_sequence(hyp.sequence_id);
                }

                float normalized = new_hyp.length > 0 ? static_cast<float>(new_hyp.log_prob / std::pow(new_hyp.length, config_.length_penalty)) : new_hyp.log_prob;

                BeamSearchTraceEntry entry {.step = step,
                                            .beam_id = hyp_index,
                                            .token = token,
                                            .score = new_hyp.log_prob,
                                            .normalized_score = normalized,
                                            .log_prob = token_log_prob,
                                            .sequence_id = new_hyp.sequence_id};
                trace_.push_back(entry);

                next_hypotheses_.push_back(new_hyp);
            }

            hypotheses_ = std::move(next_hypotheses_);
            prune_beams();

            if (config_.rebase_threshold > 0 && step > 0 && step % config_.rebase_threshold == 0) {
                rebase_scores();
            }
        }

        compute_length_normalized_scores();

        std::sort(hypotheses_.begin(), hypotheses_.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) { return a.score > b.score; });

        return hypotheses_;
    }

    std::string BeamSearchManager::export_trace_json() const {
        std::ostringstream oss;
        oss << "{\"traces\":[";
        for (size_t i = 0; i < trace_.size(); ++i) {
            const auto& e = trace_[i];
            if (i > 0) {
                oss << ",";
            }
            oss << "{" << "\"step\":" << e.step << ",\"beam\":" << e.beam_id << ",\"token\":" << e.token << ",\"score\":" << (std::isfinite(e.score) ? e.score : 0.0f)
                << ",\"norm_score\":" << (std::isfinite(e.normalized_score) ? e.normalized_score : 0.0f) << ",\"seq\":" << e.sequence_id << "}";
        }
        oss << "]}";
        return oss.str();
    }

    std::string BeamSearchManager::export_trace_csv() const {
        std::ostringstream oss;
        oss << "step,beam,token,score,norm_score,sequence\n";
        for (const auto& e : trace_) {
            oss << e.step << "," << e.beam_id << "," << e.token << "," << e.score << "," << e.normalized_score << "," << e.sequence_id << "\n";
        }
        return oss.str();
    }

    BeamSearchManager::TraceStats BeamSearchManager::get_trace_stats() const {
        TraceStats stats {};
        stats.total_steps = 0;

        if (!trace_.empty()) {
            int max_step = trace_[0].step;
            for (const auto& e : trace_) {
                max_step = std::max(max_step, e.step);
            }
            stats.total_steps = max_step + 1;

            float sum_score = 0.0f;
            float sum_norm = 0.0f;
            int count = 0;

            for (const auto& e : trace_) {
                sum_score += e.score;
                sum_norm += e.normalized_score;
                count++;
            }

            stats.avg_beam_width = count > 0 ? count / std::max(1, stats.total_steps) : 0;
            stats.avg_score = count > 0 ? sum_score / count : 0.0f;
            stats.avg_length_norm = count > 0 ? sum_norm / count : 0.0f;
        }

        return stats;
    }

}  // namespace cuda::inference
