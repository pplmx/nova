#include "cuda/inference/block_manager.h"
#include "cuda/device/error.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <chrono>

namespace cuda::inference {

    BlockManager::BlockManager(const BlockManagerConfig& config)
        : config_(config) {
        // Validate block geometry before use.
        if (config_.block_size <= 0) {
            throw ::std::invalid_argument("BlockManager: block_size must be positive, got " + ::std::to_string(config_.block_size));
        }
        if (config_.max_model_len < 0) {
            throw ::std::invalid_argument("BlockManager: max_model_len must not be negative, got " + ::std::to_string(config_.max_model_len));
        }
        // Both pools must be positive; these also size GPU allocations.
        if (config_.num_cpu_blocks <= 0) {
            throw ::std::invalid_argument("BlockManager: num_cpu_blocks must be positive, got " + ::std::to_string(config_.num_cpu_blocks));
        }
        if (config_.num_gpu_blocks <= 0) {
            throw ::std::invalid_argument("BlockManager: num_gpu_blocks must be positive, got " + ::std::to_string(config_.num_gpu_blocks));
        }
        if (config_.kv_cache_config.block_size_tokens <= 0) {
            throw ::std::invalid_argument("BlockManager: kv_cache_config.block_size_tokens must be positive, got " + ::std::to_string(config_.kv_cache_config.block_size_tokens));
        }
        // The allocator's block geometry is the single source of truth for token/block math.
        if (config_.block_size != config_.kv_cache_config.block_size_tokens) {
            config_.block_size = config_.kv_cache_config.block_size_tokens;
        }

        const long long max_blocks_wide = (static_cast<long long>(config_.max_model_len) + config_.block_size - 1) / config_.block_size;
        if (max_blocks_wide > static_cast<long long>(::std::numeric_limits<int>::max())) {
            throw ::std::invalid_argument("BlockManager: max_model_len/block_size block count overflows int");
        }
        max_blocks_per_sequence_ = static_cast<int>(max_blocks_wide);

        // num_gpu_blocks (scheduling pool) and kv_cache_config.num_blocks (allocator
        // pool) are intentionally independent knobs.
        kv_cache_ = std::make_unique<memory::KVCacheAllocator>(config_.kv_cache_config);

        attention_ = algo::create_flash_attention(config_.attention_config);

        const size_t block_table_size = static_cast<size_t>(config_.num_cpu_blocks) * max_blocks_per_sequence_;
        block_table_gpu_ = memory::Buffer<int>(block_table_size);

        CUDA_CHECK(cudaEventCreate(&last_update_event_));
    }

    BlockManager::~BlockManager() {
        if (last_update_event_) {
            cudaEventDestroy(last_update_event_);
        }
    }

    Sequence* BlockManager::create_sequence(int64_t sequence_id, int max_tokens) {
        std::unique_lock lock(sequence_mutex_);

        if (sequences_.contains(sequence_id)) {
            throw std::runtime_error("Sequence " + std::to_string(sequence_id) + " already exists");
        }
        if (max_tokens < 0) {
            throw std::invalid_argument("BlockManager::create_sequence: max_tokens must not be negative, got " + std::to_string(max_tokens));
        }

        auto seq = std::make_unique<Sequence>(sequence_id, max_tokens);
        seq->created_at = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

        const int64_t num_blocks64 = (static_cast<int64_t>(max_tokens) + config_.block_size - 1) / config_.block_size;
        if (num_blocks64 > static_cast<int64_t>(::std::numeric_limits<int>::max())) {
            throw std::invalid_argument("BlockManager::create_sequence: block count for max_tokens=" + std::to_string(max_tokens) + " overflows int");
        }
        const int num_blocks = static_cast<int>(num_blocks64);
        seq->block_table.resize(num_blocks, -1);

        // Allocate KV blocks before committing to the maps; roll back on throw.
        try {
            allocate_blocks_for_sequence(seq.get(), num_blocks);
        } catch (...) {
            kv_cache_->free(sequence_id);
            reconcile_live_sequences_locked();
            throw;
        }

        Sequence* seq_ptr = seq.get();
        sequences_[sequence_id] = std::move(seq);
        // Reuse freed block-table slots before taking a fresh index.
        if (!free_indices_.empty()) {
            sequence_to_index_[sequence_id] = free_indices_.back();
            free_indices_.pop_back();
        } else {
            sequence_to_index_[sequence_id] = num_allocated_sequences_++;
        }
        reconcile_live_sequences_locked();

        return seq_ptr;
    }

    void BlockManager::append_tokens(int64_t sequence_id, int num_tokens) {
        std::unique_lock lock(sequence_mutex_);

        auto it = sequences_.find(sequence_id);
        if (it == sequences_.end()) {
            throw std::runtime_error("Sequence " + std::to_string(sequence_id) + " not found");
        }

        if (num_tokens < 0) {
            throw std::invalid_argument("BlockManager::append_tokens: num_tokens must not be negative, got " + std::to_string(num_tokens));
        }

        Sequence* seq = it->second.get();
        const int64_t new_total64 = static_cast<int64_t>(seq->num_tokens) + static_cast<int64_t>(num_tokens);
        if (new_total64 > static_cast<int64_t>(seq->max_tokens) || new_total64 > static_cast<int64_t>(::std::numeric_limits<int>::max())) {
            throw std::runtime_error("Sequence " + std::to_string(sequence_id) + " exceeds max_tokens");
        }
        const int new_total = static_cast<int>(new_total64);

        const int64_t needed_blocks64 = (new_total64 + config_.block_size - 1) / config_.block_size;
        if (needed_blocks64 > static_cast<int64_t>(::std::numeric_limits<int>::max())) {
            throw std::runtime_error("Sequence " + std::to_string(sequence_id) + " requires too many blocks");
        }
        const int needed_blocks = static_cast<int>(needed_blocks64);
        const int current_blocks = static_cast<int>(seq->block_table.size());
        int valid_blocks = 0;
        for (const int block_id : seq->block_table) {
            if (block_id != -1) {
                ++valid_blocks;
            }
        }

        if (needed_blocks > current_blocks) {
            seq->block_table.resize(needed_blocks, -1);
        }
        const int missing_blocks = needed_blocks - valid_blocks;
        if (missing_blocks > 0) {
            try {
                allocate_blocks_for_sequence(seq, missing_blocks);
            } catch (...) {
                reconcile_live_sequences_locked();
                throw;
            }
        }

        seq->num_tokens = new_total;
        reconcile_live_sequences_locked();
    }

    Sequence* BlockManager::get_sequence(int64_t sequence_id) {
        std::shared_lock lock(sequence_mutex_);
        auto it = sequences_.find(sequence_id);
        if (it == sequences_.end()) {
            return nullptr;
        }
        return it->second.get();
    }

    const Sequence* BlockManager::get_sequence(int64_t sequence_id) const {
        std::shared_lock lock(sequence_mutex_);
        auto it = sequences_.find(sequence_id);
        if (it == sequences_.end()) {
            return nullptr;
        }
        return it->second.get();
    }

    void BlockManager::free_sequence(int64_t sequence_id) {
        std::unique_lock lock(sequence_mutex_);

        auto it = sequences_.find(sequence_id);
        if (it == sequences_.end()) {
            return;
        }

        // Return the slot to the reuse pool. Do not decrement num_allocated_sequences_:
        // it is the monotonic next-fresh-index cursor and would double-book free slots.
        auto idx_it = sequence_to_index_.find(sequence_id);
        if (idx_it != sequence_to_index_.end()) {
            free_indices_.push_back(idx_it->second);
        }
        kv_cache_->free(sequence_id);
        sequence_to_index_.erase(sequence_id);
        sequences_.erase(it);
    }

    void BlockManager::forward_batch(const std::vector<int64_t>& sequence_ids, const memory::Buffer<float>& query, memory::Buffer<float>& output, const stream::Stream& stream) {
        // Publishing updates the shared device block table and event, so take the
        // exclusive lock rather than racing concurrent forward_batch calls.
        std::unique_lock lock(sequence_mutex_);

        // Empty batch is a legal no-op.
        if (sequence_ids.empty()) {
            return;
        }

        for (const int64_t seq_id : sequence_ids) {
            auto it = sequences_.find(seq_id);
            if (it == sequences_.end()) {
                throw std::runtime_error("Sequence " + std::to_string(seq_id) + " not found during forward_batch");
            }

            Sequence* seq = it->second.get();
            if (seq->num_tokens > 0) {
                throw std::runtime_error("BlockManager::forward_batch: sequence " + std::to_string(seq_id)
                                         + " has stored KV tokens; feeding KV-cache blocks into attention is not implemented");
            }
            update_block_table_gpu(seq, stream);
        }

        sync_block_tables(stream);

        const auto& attention_config = config_.attention_config;
        if (attention_config.num_heads != attention_config.num_kv_heads) {
            throw std::runtime_error("BlockManager::forward_batch: GQA/MQA (num_heads=" + std::to_string(attention_config.num_heads)
                                     + ", num_kv_heads=" + std::to_string(attention_config.num_kv_heads) + ") requires explicit K/V inputs; refusing to alias query as K/V");
        }

        // Geometry is per active sequence, not the configured maximum batch size. With no K/V
        // inputs and no stored KV, the supported operation is self-attention over each query slice.
        algo::FlashAttentionConfig runtime_config = attention_config;
        runtime_config.batch_size = static_cast<int>(sequence_ids.size());
        auto attention = algo::create_flash_attention(runtime_config);
        memory::Buffer<float> softmax_lse(static_cast<size_t>(runtime_config.batch_size) * static_cast<size_t>(runtime_config.num_heads));

        attention->forward(output, softmax_lse, query, query, query, stream);
    }

    void BlockManager::sync_block_tables(const stream::Stream& stream) {
        if (last_update_event_) {
            CUDA_CHECK(cudaStreamWaitEvent(stream.get(), last_update_event_));
        }
    }

    void BlockManager::maybe_evict() {
        std::unique_lock lock(sequence_mutex_);

        const int free_blocks = kv_cache_->get_num_free_blocks();
        const int total_blocks = config_.kv_cache_config.num_blocks;
        const int threshold = total_blocks * config_.kv_cache_config.eviction_threshold_pct / 100;

        if (free_blocks < threshold) {
            const int blocks_needed = threshold - free_blocks;
            kv_cache_->evict(blocks_needed);
            reconcile_live_sequences_locked();
        }
    }

    int BlockManager::get_num_free_blocks() const {
        return kv_cache_->get_num_free_blocks();
    }

    std::vector<std::pair<int64_t, Sequence*>> BlockManager::get_active_sequences() const {
        std::shared_lock lock(sequence_mutex_);
        std::vector<std::pair<int64_t, Sequence*>> result;
        result.reserve(sequences_.size());
        for (const auto& [id, seq] : sequences_) {
            result.emplace_back(id, seq.get());
        }
        return result;
    }

    void BlockManager::allocate_remaining_blocks(int64_t sequence_id) {
        std::unique_lock lock(sequence_mutex_);

        auto it = sequences_.find(sequence_id);
        if (it == sequences_.end()) {
            throw std::runtime_error("Sequence " + std::to_string(sequence_id) + " not found");
        }

        Sequence* seq = it->second.get();
        const int64_t target64 = (static_cast<int64_t>(seq->max_tokens) + config_.block_size - 1) / config_.block_size;
        if (target64 > static_cast<int64_t>(::std::numeric_limits<int>::max())) {
            throw std::invalid_argument("BlockManager::allocate_remaining_blocks: block count for max_tokens=" + std::to_string(seq->max_tokens) + " overflows int");
        }
        const int target_blocks = static_cast<int>(target64);
        if (static_cast<int>(seq->block_table.size()) < target_blocks) {
            seq->block_table.resize(target_blocks, -1);
        }
        int valid_blocks = 0;
        for (const int block_id : seq->block_table) {
            if (block_id != -1) {
                ++valid_blocks;
            }
        }
        const int missing_blocks = target_blocks - valid_blocks;
        if (missing_blocks > 0) {
            try {
                allocate_blocks_for_sequence(seq, missing_blocks);
            } catch (...) {
                reconcile_live_sequences_locked();
                throw;
            }
        }
        reconcile_live_sequences_locked();
    }

    void BlockManager::reconcile_live_sequences_locked() {
        if (!kv_cache_) {
            return;
        }

        for (auto& [id, seq_ptr] : sequences_) {
            Sequence* seq = seq_ptr.get();
            const auto blocks = kv_cache_->get_blocks(id);
            std::vector<int> rebuilt;
            rebuilt.reserve(blocks.size());
            for (const auto* block : blocks) {
                rebuilt.push_back(block->block_id);
            }
            seq->block_table.swap(rebuilt);

            const int64_t capacity_tokens = static_cast<int64_t>(blocks.size()) * config_.block_size;
            if (static_cast<int64_t>(seq->num_tokens) > capacity_tokens) {
                seq->num_tokens = static_cast<int>(capacity_tokens);
            }
        }
    }

    void BlockManager::allocate_blocks_for_sequence(Sequence* seq, int num_blocks) {
        if (num_blocks <= 0) {
            return;
        }
        const int64_t token_count64 = static_cast<int64_t>(num_blocks) * config_.block_size;
        if (token_count64 > static_cast<int64_t>(::std::numeric_limits<int>::max())) {
            throw std::invalid_argument("BlockManager::allocate_blocks_for_sequence: requested token count overflows int");
        }
        auto blocks = kv_cache_->allocate(seq->id, static_cast<int>(token_count64));

        if (blocks.size() < static_cast<size_t>(num_blocks)) {
            throw std::runtime_error("Failed to allocate " + std::to_string(num_blocks) + " blocks for sequence " + std::to_string(seq->id));
        }

        // Fill the first unreserved slots so growing a table after a forked prefix keeps it.
        size_t write_index = 0;
        for (int i = 0; i < num_blocks; ++i) {
            if (blocks[i] == nullptr) {
                throw std::runtime_error("Allocated block is null at index " + std::to_string(i));
            }
            while (write_index < seq->block_table.size() && seq->block_table[write_index] != -1) {
                ++write_index;
            }
            if (write_index >= seq->block_table.size()) {
                throw std::runtime_error("No free block-table slot for sequence " + std::to_string(seq->id));
            }
            seq->block_table[write_index++] = blocks[i]->block_id;
        }
    }

    void BlockManager::validate_block_index(int block_idx) const {
        const int total_blocks = config_.kv_cache_config.num_blocks;
        if (block_idx < 0 || block_idx >= total_blocks) {
            throw std::out_of_range("Block index " + std::to_string(block_idx) + " out of bounds [0, " + std::to_string(total_blocks) + ")");
        }
    }

    void BlockManager::update_block_table_gpu(Sequence* seq, const stream::Stream& stream) {
        auto it = sequence_to_index_.find(seq->id);
        if (it == sequence_to_index_.end()) {
            throw std::runtime_error("Sequence index not found for ID " + std::to_string(seq->id));
        }

        const int seq_index = it->second;
        if (seq_index < 0 || seq_index >= config_.num_cpu_blocks) {
            throw std::out_of_range("Sequence index " + std::to_string(seq_index) + " exceeds allocated block table size");
        }

        const size_t seq_offset = static_cast<size_t>(seq_index) * static_cast<size_t>(max_blocks_per_sequence_);
        const int* h_table = seq->block_table.data();
        const int num_blocks = static_cast<int>(seq->block_table.size());

        // Bound the copy length too: a table may grow past max_model_len while appending,
        // but publishing a table longer than its slot would overwrite the next sequence's row.
        if (num_blocks > max_blocks_per_sequence_) {
            throw std::out_of_range("Sequence " + std::to_string(seq->id) + " has " + std::to_string(num_blocks) + " blocks but its block-table slot holds only "
                                    + std::to_string(max_blocks_per_sequence_) + " (max_model_len " + std::to_string(config_.max_model_len) + ", block_size "
                                    + std::to_string(config_.block_size) + ")");
        }
        if (seq_offset > block_table_gpu_.size() || static_cast<size_t>(num_blocks) > block_table_gpu_.size() - seq_offset) {
            throw std::out_of_range("BlockManager::update_block_table_gpu: published table range exceeds the device block table");
        }

        if (num_blocks > 0) {
            CUDA_CHECK(cudaMemcpyAsync(block_table_gpu_.data() + seq_offset, h_table, static_cast<size_t>(num_blocks) * sizeof(int), cudaMemcpyHostToDevice, stream.get()));
        }
        CUDA_CHECK(cudaEventRecord(last_update_event_, stream.get()));
    }

}  // namespace cuda::inference
