#pragma once

#include <utility>

#include "cuda/inference/block_manager.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/stream/stream.h"
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace cuda::inference {

    /**
     * @struct BeamSearchConfig
     * @brief Beam search decoding parameters
     *
     * `top_k == 1` is greedy with no draw. Otherwise top-k truncates to the k most likely
     * tokens, `top_p` keeps the shortest prefix reaching cumulative probability p, and the
     * emitted token is drawn from what remains.
     *
     * Validated by the constructor and configure(): max_beams/top_k >= 1, top_p in (0, 1],
     * temperature > 0, length_penalty finite and non-negative. enable_reuse is skipped when
     * BlockManager is null.
     */
    struct BeamSearchConfig {
        int max_beams = 4;
        int min_beams = 1;
        float length_penalty = 0.7f;
        float temperature = 1.0f;
        int top_k = 1;
        float top_p = 1.0f;
        int max_length = 2048;
        bool enable_length_norm = true;
        bool enable_reuse = true;
        int eos_token_id = 0;
        int rebase_threshold = 1000;
    };

    struct BeamHypothesis {
        int64_t sequence_id = -1;
        std::vector<int> tokens;
        float score = 0.0f;
        float log_prob = 0.0f;
        int length = 0;
        bool finished = false;
        int parent_beam = -1;
        int64_t kv_source_sequence = -1;
    };

    struct BeamSearchTraceEntry {
        int step;
        int beam_id;
        int token;
        float score;
        float normalized_score;
        float log_prob;
        int64_t sequence_id;
    };

    /**
     * @class TopKSampler
     * @brief Truncates a distribution to its k most likely tokens
     */
    class TopKSampler {
    public:
        /**
         * @brief Construct a top-k truncation
         * @param k How many tokens survive; must be at least 1
         * @throws std::invalid_argument if k is less than 1
         */
        explicit TopKSampler(int k);

        /**
         * @brief Return the k most likely tokens with their probabilities
         * @param logits Raw logits, at least vocab_size entries
         * @param vocab_size Number of logits; must be positive
         * @param temperature Softmax temperature; must be positive
         * @param seed Seed for the tie-breaking draw between equal probabilities
         * @throws std::invalid_argument if vocab_size or temperature is out of range
         */
        std::vector<std::pair<int, float>> sample(const float* logits, int vocab_size, float temperature, uint64_t seed);

    private:
        int k_;
    };

    /**
     * @class TopPSampler
     * @brief Truncates a distribution to its nucleus of cumulative probability p
     */
    class TopPSampler {
    public:
        /**
         * @brief Construct a top-p truncation
         * @param p Cumulative probability to keep; must be in (0, 1]
         * @throws std::invalid_argument if p is outside (0, 1]
         */
        explicit TopPSampler(float p);

        /**
         * @brief Sample one token from the nucleus
         * @param logits Raw logits, at least vocab_size entries
         * @param vocab_size Number of logits; must be positive
         * @param temperature Softmax temperature; must be positive
         * @param seed Draw seed
         * @throws std::invalid_argument if vocab_size or temperature is out of range
         */
        int sample(const float* logits, int vocab_size, float temperature, uint64_t seed);

    private:
        float p_;
    };

    /**
     * @class BeamSearchManager
     * @brief Runs beam-search decoding over a caller-supplied forward pass
     */
    class BeamSearchManager {
    public:
        /**
         * @brief Construct a beam-search manager
         * @param block_manager KV block manager used to fork prefix blocks; may be null, in
         *        which case enable_reuse is skipped rather than dereferenced
         * @param config Decoding parameters; validated here
         * @throws std::invalid_argument if the config is out of range
         */
        explicit BeamSearchManager(BlockManager* block_manager, const BeamSearchConfig& config);

        BeamSearchManager(const BeamSearchManager&) = delete;
        BeamSearchManager& operator=(const BeamSearchManager&) = delete;
        BeamSearchManager(BeamSearchManager&&) = default;
        BeamSearchManager& operator=(BeamSearchManager&&) = default;

        /**
         * @brief Decode up to max_length - prompt_length tokens for each beam
         * @param prompt_embeddings Prompt activations passed to forward_fn unchanged
         * @param prompt_length Tokens already consumed; must be in [0, max_length)
         * @param vocab_size Logits per position; must be positive
         * @param stream Stream for the forward pass
         * @param forward_fn Fills one vocab_size logits row per sequence id, in order
         * @return Surviving hypotheses, best first
         * @throws std::invalid_argument if prompt_length or vocab_size is out of range
         */
        std::vector<BeamHypothesis> search(const memory::Buffer<float>& prompt_embeddings,
                                           int prompt_length,
                                           int vocab_size,
                                           const stream::Stream& stream,
                                           std::function<void(memory::Buffer<float>&, const std::vector<int64_t>&, const stream::Stream&)> forward_fn);

        /**
         * @brief Replace the decoding parameters
         * @param config Validated exactly as the constructor validates it
         * @throws std::invalid_argument if the config is out of range, leaving the old one
         *         in place
         */
        void configure(const BeamSearchConfig& config);
        BeamSearchConfig get_config() const { return config_; }

        std::string export_trace_json() const;
        std::string export_trace_csv() const;
        void clear_trace();

        struct TraceStats {
            int total_steps;
            int avg_beam_width;
            float avg_score;
            float avg_length_norm;
        };
        TraceStats get_trace_stats() const;

    private:
        int64_t allocate_sequence_id();
        void initialize_beams(int prompt_length);
        void prune_beams();
        void compute_length_normalized_scores();
        void rebase_scores();
        int sample_token(const float* logits, int vocab_size, uint64_t seed);

        BlockManager* block_manager_;
        BeamSearchConfig config_;
        std::vector<BeamHypothesis> hypotheses_;
        std::vector<BeamHypothesis> next_hypotheses_;

        std::vector<BeamSearchTraceEntry> trace_;
        int next_sequence_id_ = 1;

        /// Seeded with a constant and unused: sampling draws from a local generator seeded
        /// per call, not from this member.
        std::mt19937 rng_;
    };

}  // namespace cuda::inference
