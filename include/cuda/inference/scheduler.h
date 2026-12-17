#pragma once

#include <algorithm>

#include "cuda/inference/block_manager.h"
#include "cuda/stream/stream.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace cuda::inference {

    enum class SequenceState { Waiting, Running, Finished, Evicted };

    struct SchedulerConfig {
        int max_batch_size = 32;
        int max_sequence_length = 8192;
        int prefill_batch_size = 8;
        bool enable_continuous_batching = true;
        bool enable_prefix_caching = true;
        int num_heads = 32;
        int num_kv_heads = 8;
        int head_dim = 128;
        int block_size = 16;

        /// Number of transformer layers in the model being served.
        ///
        /// The KV cache is sized from this: one block holds
        /// `num_layers * num_kv_heads * head_dim` floats per token, K and V, so the whole cache is
        /// `max_batch_size * 64` blocks of that. The Scheduler used to hardcode 32 here with no way
        /// to change it, which is right only for a 32-layer model -- the shape nobody had to notice,
        /// because that is what the default happens to be.
        ///
        /// Measured against the other model sizes at the other default shapes
        /// (num_kv_heads 8, head_dim 128, block_size 16, max_batch_size 32):
        ///
        ///     12-layer model   3.0 GiB needed, 8.0 GiB allocated   (5 GiB wasted)
        ///     32-layer model   8.0 GiB needed, 8.0 GiB allocated   (correct by coincidence)
        ///     40-layer model  10.0 GiB needed, 8.0 GiB allocated   (2 GiB SHORT)
        ///     80-layer model  20.0 GiB needed, 8.0 GiB allocated   (12 GiB SHORT)
        ///
        /// A short allocation is the dangerous direction: KVCacheAllocator sizes each block from
        /// num_layers, so a model with more layers than the cache was built for writes past the end
        /// of its block.
        int num_layers = 32;
    };

    class SequenceManager {
    public:
        explicit SequenceManager(const SchedulerConfig& config);
        ~SequenceManager();

        int64_t add_sequence(int max_tokens);
        void update_sequence(int64_t seq_id, int new_length);
        void complete_sequence(int64_t seq_id);
        void remove_sequence(int64_t seq_id);

        std::vector<int64_t> get_running_sequences() const;
        std::vector<int64_t> get_waiting_sequences() const;
        std::vector<int64_t> get_finished_sequences() const;
        SequenceState get_state(int64_t seq_id) const;

        size_t get_num_active_sequences() const;
        size_t get_num_finished_sequences() const;

        SchedulerConfig config() const { return config_; }

    private:
        SchedulerConfig config_;
        std::unordered_map<int64_t, SequenceState> states_;
        std::unordered_map<int64_t, int> sequence_lengths_;
        std::unordered_map<int64_t, int> sequence_max_tokens_;
        mutable std::shared_mutex mutex_;
        int64_t next_seq_id_ = 0;
        size_t num_active_ = 0;
        size_t num_finished_ = 0;
    };

    class Scheduler {
    public:
        explicit Scheduler(const SchedulerConfig& config);
        ~Scheduler();

        int64_t add_request(int max_tokens);
        std::vector<int64_t> get_batch();
        void on_token_generated(int64_t seq_id);
        void on_sequence_complete(int64_t seq_id);
        void step();

        void forward_batch(const memory::Buffer<float>& query, memory::Buffer<float>& output, const stream::Stream& stream);

        SchedulerConfig config() const { return config_; }
        SequenceManager& get_sequence_manager() { return seq_manager_; }
        BlockManager& get_block_manager() { return block_manager_; }

    private:
        void prune_completed();
        void recompose_batch();
        void recompose_batch_static();
        bool should_preempt() const;

        SchedulerConfig config_;
        SequenceManager seq_manager_;
        BlockManager block_manager_;
        stream::Stream compute_stream_;

        std::vector<int64_t> active_batch_;
        std::vector<int64_t> pending_requests_;
        int current_batch_size_ = 0;
    };

    inline SequenceManager::SequenceManager(const SchedulerConfig& config)
        : config_(config),
          next_seq_id_(0),
          num_active_(0),
          num_finished_(0) {}

    inline SequenceManager::~SequenceManager() = default;

    inline int64_t SequenceManager::add_sequence(int max_tokens) {
        std::unique_lock lock(mutex_);

        const int64_t seq_id = next_seq_id_++;
        states_[seq_id] = SequenceState::Running;
        sequence_lengths_[seq_id] = 0;
        sequence_max_tokens_[seq_id] = max_tokens;
        num_active_++;

        return seq_id;
    }

    inline void SequenceManager::update_sequence(int64_t seq_id, int new_length) {
        std::unique_lock lock(mutex_);

        auto it = sequence_lengths_.find(seq_id);
        if (it != sequence_lengths_.end()) {
            it->second = new_length;
        }
    }

    inline void SequenceManager::complete_sequence(int64_t seq_id) {
        std::unique_lock lock(mutex_);

        auto it = states_.find(seq_id);
        if (it != states_.end() && it->second == SequenceState::Running) {
            it->second = SequenceState::Finished;
            num_active_--;
            num_finished_++;
        }
    }

    inline void SequenceManager::remove_sequence(int64_t seq_id) {
        std::unique_lock lock(mutex_);

        auto state_it = states_.find(seq_id);
        if (state_it != states_.end()) {
            if (state_it->second == SequenceState::Running) {
                num_active_--;
            } else if (state_it->second == SequenceState::Finished) {
                num_finished_--;
            }
            states_.erase(state_it);
        }

        sequence_lengths_.erase(seq_id);
        sequence_max_tokens_.erase(seq_id);
    }

    inline std::vector<int64_t> SequenceManager::get_running_sequences() const {
        std::shared_lock lock(mutex_);

        std::vector<int64_t> result;
        for (const auto& [seq_id, state] : states_) {
            if (state == SequenceState::Running) {
                result.push_back(seq_id);
            }
        }
        return result;
    }

    inline std::vector<int64_t> SequenceManager::get_waiting_sequences() const {
        std::shared_lock lock(mutex_);

        std::vector<int64_t> result;
        for (const auto& [seq_id, state] : states_) {
            if (state == SequenceState::Waiting) {
                result.push_back(seq_id);
            }
        }
        return result;
    }

    inline std::vector<int64_t> SequenceManager::get_finished_sequences() const {
        std::shared_lock lock(mutex_);

        std::vector<int64_t> result;
        for (const auto& [seq_id, state] : states_) {
            if (state == SequenceState::Finished) {
                result.push_back(seq_id);
            }
        }
        return result;
    }

    inline SequenceState SequenceManager::get_state(int64_t seq_id) const {
        std::shared_lock lock(mutex_);

        auto it = states_.find(seq_id);
        if (it == states_.end()) {
            return SequenceState::Evicted;
        }
        return it->second;
    }

    inline size_t SequenceManager::get_num_active_sequences() const {
        std::shared_lock lock(mutex_);
        return num_active_;
    }

    inline size_t SequenceManager::get_num_finished_sequences() const {
        std::shared_lock lock(mutex_);
        return num_finished_;
    }

    inline Scheduler::Scheduler(const SchedulerConfig& config)
        : config_(config),
          seq_manager_(config),
          block_manager_(BlockManagerConfig {.max_model_len = config.max_sequence_length,
                                             .block_size = config.block_size,
                                             .num_gpu_blocks = config.max_batch_size * 64,
                                             .kv_cache_config {.num_heads = config.num_kv_heads,
                                                               .head_dim = config.head_dim,
                                                               .block_size_tokens = config.block_size,
                                                               .num_blocks = config.max_batch_size * 64,
                                                               .num_layers = config.num_layers},
                                             .attention_config {.num_heads = config.num_heads,
                                                                .num_kv_heads = config.num_kv_heads,
                                                                .head_dim = config.head_dim,
                                                                .seq_len = config.max_sequence_length,
                                                                .batch_size = config.max_batch_size}}) {}

    inline Scheduler::~Scheduler() = default;

    inline int64_t Scheduler::add_request(int max_tokens) {
        const int64_t seq_id = seq_manager_.add_sequence(max_tokens);
        block_manager_.create_sequence(seq_id, max_tokens);
        pending_requests_.push_back(seq_id);
        return seq_id;
    }

    inline std::vector<int64_t> Scheduler::get_batch() {
        if (config_.enable_continuous_batching) {
            recompose_batch();
        } else {
            recompose_batch_static();
        }
        return active_batch_;
    }

    inline void Scheduler::on_token_generated(int64_t seq_id) {
        // This never advanced anything: it read the sequence's CURRENT token count, reported that
        // plus one to the SequenceManager, and compared the stale count against max_tokens. The
        // sequence's own count was the BlockManager's, and nothing here appended to it, so every
        // call recomputed 0 + 1 and the completion test could never become true -- a sequence
        // asked for N tokens and handed N generated ones stayed Running for the life of the
        // process. Measured before the fix: after max_tokens calls to this method, the finished
        // count was 0 and the active count was 1.
        //
        // append_tokens() is the owner of that count: it advances num_tokens and grows the block
        // table, and it refuses to run past max_tokens. The stale read also had a second effect
        // worth naming -- it wrote a number into the SequenceManager that disagreed with the
        // BlockManager's, so the two views of the same sequence could not be reconciled.
        const Sequence* seq = block_manager_.get_sequence(seq_id);
        if (seq == nullptr) {
            return;
        }

        // Already at the limit: there is nothing left to append, and append_tokens() would throw.
        // This is the state a decode loop reaches after it has taken its last token.
        if (seq->num_tokens >= seq->max_tokens) {
            on_sequence_complete(seq_id);
            return;
        }

        block_manager_.append_tokens(seq_id, 1);

        // Re-read rather than reuse `seq`: the pointer stays valid, but the count it points at is
        // the thing that just changed, and reading it back is what makes the two agree.
        const Sequence* updated = block_manager_.get_sequence(seq_id);
        if (updated == nullptr) {
            return;
        }
        seq_manager_.update_sequence(seq_id, updated->num_tokens);

        if (updated->num_tokens >= updated->max_tokens) {
            on_sequence_complete(seq_id);
        }
    }

    inline void Scheduler::on_sequence_complete(int64_t seq_id) {
        seq_manager_.complete_sequence(seq_id);

        auto it = std::find(active_batch_.begin(), active_batch_.end(), seq_id);
        if (it != active_batch_.end()) {
            active_batch_.erase(it);
        }

        if (config_.enable_continuous_batching) {
            recompose_batch();
        }
    }

    inline void Scheduler::step() {
        if (config_.enable_continuous_batching) {
            recompose_batch();
        } else {
            recompose_batch_static();
        }
    }

    inline void Scheduler::forward_batch(const memory::Buffer<float>& query, memory::Buffer<float>& output, const stream::Stream& stream) {
        if (active_batch_.empty()) {
            return;
        }

        block_manager_.forward_batch(active_batch_, query, output, stream);
    }

    inline void Scheduler::prune_completed() {
        std::vector<int64_t> to_remove;
        for (const int64_t seq_id : active_batch_) {
            const SequenceState state = seq_manager_.get_state(seq_id);
            if (state == SequenceState::Finished || state == SequenceState::Evicted) {
                to_remove.push_back(seq_id);
            }
        }

        for (const int64_t seq_id : to_remove) {
            auto it = std::find(active_batch_.begin(), active_batch_.end(), seq_id);
            if (it != active_batch_.end()) {
                active_batch_.erase(it);
            }
        }
    }

    inline void Scheduler::recompose_batch() {
        prune_completed();

        const int slots_available = config_.max_batch_size - static_cast<int>(active_batch_.size());

        for (int i = 0; i < slots_available && !pending_requests_.empty(); ++i) {
            const int64_t next_seq = pending_requests_.front();
            pending_requests_.erase(pending_requests_.begin());

            if (seq_manager_.get_state(next_seq) == SequenceState::Running) {
                active_batch_.push_back(next_seq);
            }
        }

        current_batch_size_ = static_cast<int>(active_batch_.size());
    }

    inline void Scheduler::recompose_batch_static() {
        // Non-continuous (static) batching: prune finished sequences, then compose a
        // fresh cohort only when the current one has fully drained. Slots freed by
        // mid-generation completions are NOT refilled (that is the continuous-mode
        // behaviour); new requests wait for the next batch. Previously this branch
        // did nothing, so with enable_continuous_batching=false every request stayed
        // queued in pending_requests_ forever and get_batch() returned an empty set.
        prune_completed();

        if (active_batch_.empty()) {
            for (int i = 0; i < config_.max_batch_size && !pending_requests_.empty(); ++i) {
                const int64_t next_seq = pending_requests_.front();
                pending_requests_.erase(pending_requests_.begin());

                if (seq_manager_.get_state(next_seq) == SequenceState::Running) {
                    active_batch_.push_back(next_seq);
                }
            }
        }

        current_batch_size_ = static_cast<int>(active_batch_.size());
    }

    inline bool Scheduler::should_preempt() const {
        return static_cast<int>(active_batch_.size()) >= config_.max_batch_size;
    }

}  // namespace cuda::inference
