#pragma once

#include <utility>

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/stream/stream.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <shared_mutex>
#include <unordered_map>
#include <vector>
#include "cuda/device/error.h"

namespace cuda::memory {

    struct KVCacheBlock {
        void* data = nullptr;
        int block_id = -1;
        int num_tokens = 0;
        int64_t sequence_id = -1;
        uint64_t last_access = 0;
        KVCacheBlock* prev = nullptr;
        KVCacheBlock* next = nullptr;
        bool in_use = false;
        int ref_count = 1;
        std::vector<int64_t> shared_by;
        bool is_attention_sink = false;
        int sink_position = -1;
    };

    struct KVCacheAllocatorConfig {
        int num_heads = 32;
        int head_dim = 128;
        int block_size_tokens = 16;
        int num_blocks = 4096;
        int num_layers = 32;
        int eviction_threshold_pct = 10;
        bool enable_prefix_caching = true;
        int max_prefix_blocks = 256;
        bool enable_sink_separation = true;
        int num_sink_positions = 4;
        int sink_eviction_bonus = 1000;
        bool enable_l2_persistence = false;
        int l2_persistence_scope = 0;
        bool enable_dynamic_block_sizing = true;
        std::vector<int> available_block_sizes = {16, 32, 64};
    };

    struct KVCacheStats {
        int total_blocks = 0;
        int allocated_blocks = 0;
        int free_blocks = 0;
        float fragmentation_percent = 0.0f;

        size_t total_memory = 0;
        size_t used_memory = 0;
        int prefix_cache_hits = 0;
        int prefix_cache_misses = 0;
        int evictions = 0;
        int allocation_requests = 0;
        int allocation_failures = 0;
    };

    class KVCacheAllocator {
    public:
        explicit KVCacheAllocator(const KVCacheAllocatorConfig& config);
        ~KVCacheAllocator();

        KVCacheAllocator(const KVCacheAllocator&) = delete;
        KVCacheAllocator& operator=(const KVCacheAllocator&) = delete;

        /// Not movable: contains std::recursive_mutex and std::atomic<uint64_t>.
        KVCacheAllocator(KVCacheAllocator&&) = delete;
        KVCacheAllocator& operator=(KVCacheAllocator&&) = delete;

        std::vector<KVCacheBlock*> allocate(int64_t sequence_id, int num_tokens);
        std::vector<KVCacheBlock*> append(int64_t sequence_id, int num_tokens);
        void free(int64_t sequence_id);

        /// Release up to num_blocks blocks from the tail of a sequence.
        /// @return Number of blocks returned to the free list.
        int evict_sequence_blocks(int64_t sequence_id, int num_blocks);

        /// Free at least num_blocks_needed additional blocks, oldest sequence first.
        void evict(int num_blocks_needed);
        std::vector<const KVCacheBlock*> get_blocks(int64_t sequence_id) const;

        /// Ids of sequences holding at least one block; snapshot under the lock, order unspecified.
        std::vector<int64_t> get_sequence_ids() const;

        const KVCacheBlock* get_block(int64_t sequence_id, int block_index) const;

        struct PrefixMatch {
            int64_t sequence_id;
            int num_matching_tokens;
            int first_block_index;
        };

        std::optional<PrefixMatch> find_prefix_match(const void* prefix_tokens, int prefix_length);

        KVCacheStats get_stats() const;
        void reset_stats();

        /// Number of blocks currently available for allocation.
        int get_num_free_blocks() const {
            std::unique_lock lock(mutex_);
            return static_cast<int>(free_list_.size());
        }
        int get_block_size_tokens() const { return config_.block_size_tokens; }

        void* get_gpu_memory() { return gpu_memory_.data(); }
        size_t get_gpu_memory_size() const { return gpu_memory_.size(); }

        std::vector<KVCacheBlock*> fork_prefix_blocks(int64_t source_sequence_id, int64_t new_sequence_id, int num_prefix_blocks);

        void merge_prefix_blocks(int64_t sequence_id);

        /**
         * @brief Hash the contents of a token block for prefix sharing
         *
         * @param tokens Buffer of num_tokens * num_heads * head_dim floats
         * @param num_tokens Number of tokens (not floats); samples every fourth float up to a 1024-float span
         * @return 64-bit content hash; empty or null input yields the fixed seed value
         */
        uint64_t compute_content_hash(const void* tokens, int num_tokens) const;

        std::vector<int64_t> find_sequences_with_prefix(int64_t reference_sequence_id) const;

        void update_prefix_cache(int64_t sequence_id, const void* data, int num_tokens);

        struct FragmentationReport {
            float ratio;
            int num_free_blocks;
            float avg_free_block_size;
            float largest_free_block_size;
        };
        FragmentationReport analyze_fragmentation() const;
        bool needs_compaction(float threshold_pct = 30.0f) const;
        void compact();

        enum class L2PersistenceScope { None = 0, Iterative = 1, Persistent = 2 };
        /// Set the CUDA stream access-policy window for a memory range (best effort on
        /// devices without persisting L2); @p stream defaults to the legacy stream.
        void set_l2_persistence_hint(void* ptr, size_t size, bool persist, cudaStream_t stream = nullptr);
        /// Configure one access-policy window over the allocator's GPU memory and set the
        /// persisting-L2 device limit. None clears the window and restores the prior limit.
        void configure_l2_persistence(L2PersistenceScope scope, cudaStream_t stream = nullptr);

        void promote_to_sink(int block_idx, int position);
        void demote_from_sink(int block_idx);
        bool is_sink_block(int block_idx) const;
        /// Snapshot of the sink-block list, taken under the allocator lock.
        std::vector<KVCacheBlock*> get_sink_blocks() const;

        int select_optimal_block_size(int num_tokens) const;
        std::vector<KVCacheBlock*> allocate_with_dynamic_size(int64_t sequence_id, int num_tokens);

        /// One chunk of a prompt being prefilled.
        ///
        /// `embedding` holds the whole prompt's embeddings; `offset` is both the chunk's position
        /// in the sequence and its offset into `embedding`. Layout per token is
        /// `num_layers * num_heads * head_dim` floats.
        struct ChunkedPrefill {
            memory::Buffer<float> embedding;
            /// Chunk position in the sequence, in tokens. Also the offset into `embedding`.
            int offset;
            /// Number of tokens in this chunk.
            int length;
        };
        void prefill_chunk(int64_t sequence_id, const ChunkedPrefill& chunk, const stream::Stream& stream);

    private:
        void free_block_internal(int block_idx);
        /// Release one holder's reference to a block. Returns true when the caller must
        /// return the block to the free list. Keeps sequence_id pointing at a live holder.
        bool release_block_reference(KVCacheBlock& block, int64_t sequence_id);
        void update_lru(int64_t sequence_id);
        uint64_t compute_prefix_hash(const void* tokens, int num_tokens) const;
        void add_to_sequence(int64_t sequence_id, int block_idx);
        void remove_from_sequence(int64_t sequence_id);
        void invalidate_prefix_entries_for_block(int block_idx);
        std::optional<int64_t> find_oldest_sequence() const;

        KVCacheAllocatorConfig config_;
        std::vector<KVCacheBlock> blocks_;
        std::vector<int> free_list_;
        std::unordered_map<int64_t, std::vector<int>> sequence_blocks_;
        /// Prefix cache entry: every block covered by a registered prefix and its token length.
        struct PrefixCacheEntry {
            std::vector<int> block_indices;
            int num_tokens = 0;
            uint64_t order = 0;
        };
        std::unordered_map<uint64_t, PrefixCacheEntry> prefix_cache_;
        mutable std::recursive_mutex mutex_;
        KVCacheStats stats_;

        memory::Buffer<void> gpu_memory_;

        size_t block_memory_size_ = 0;
        std::atomic<uint64_t> access_counter_ {0};

        std::vector<KVCacheBlock*> sink_blocks_;
        L2PersistenceScope l2_scope_ = L2PersistenceScope::None;
        std::optional<size_t> saved_l2_limit_;
        bool l2_window_configured_ = false;
        cudaStream_t l2_stream_ = nullptr;
        int l2_device_ = -1;
        void reset_l2_persistence_locked();
    };

    inline KVCacheAllocator::KVCacheAllocator(const KVCacheAllocatorConfig& config)
        : config_(config) {
        if (config_.block_size_tokens != 16 && config_.block_size_tokens != 32 && config_.block_size_tokens != 64) {
            throw std::invalid_argument("block_size_tokens must be 16, 32, or 64");
        }

        // Validate before arithmetic so each bad field is named in the error.
        if (config_.num_layers <= 0) {
            throw std::invalid_argument("num_layers must be positive, got " + std::to_string(config_.num_layers));
        }
        if (config_.num_heads <= 0) {
            throw std::invalid_argument("num_heads must be positive, got " + std::to_string(config_.num_heads));
        }
        if (config_.head_dim <= 0) {
            throw std::invalid_argument("head_dim must be positive, got " + std::to_string(config_.head_dim));
        }
        if (config_.num_blocks <= 0) {
            throw std::invalid_argument("num_blocks must be positive, got " + std::to_string(config_.num_blocks));
        }
        if (config_.l2_persistence_scope < 0 || config_.l2_persistence_scope > 2) {
            throw std::invalid_argument("l2_persistence_scope must be 0 (None), 1 (Iterative), or 2 (Persistent), got " + std::to_string(config_.l2_persistence_scope));
        }

        size_t block_memory_size = static_cast<size_t>(config_.num_layers);
        const auto checked_multiply = [&block_memory_size](size_t factor) {
            if (factor != 0 && block_memory_size > std::numeric_limits<size_t>::max() / factor) {
                throw std::invalid_argument("KVCacheAllocator: block size arithmetic overflows size_t");
            }
            block_memory_size *= factor;
        };
        checked_multiply(static_cast<size_t>(config_.num_heads));
        checked_multiply(static_cast<size_t>(config_.head_dim));
        checked_multiply(static_cast<size_t>(config_.block_size_tokens));
        checked_multiply(sizeof(float) * 2);
        block_memory_size_ = block_memory_size;

        if (block_memory_size_ > std::numeric_limits<size_t>::max() / static_cast<size_t>(config_.num_blocks)) {
            throw std::invalid_argument("KVCacheAllocator: total memory size overflows size_t");
        }
        const size_t total_memory = block_memory_size_ * static_cast<size_t>(config_.num_blocks);

        gpu_memory_ = memory::Buffer<void>(total_memory);

        blocks_.resize(config_.num_blocks);

        char* base_ptr = static_cast<char*>(gpu_memory_.data());
        for (int i = 0; i < config_.num_blocks; ++i) {
            blocks_[i].block_id = i;
            blocks_[i].data = base_ptr + i * block_memory_size_;
            blocks_[i].num_tokens = config_.block_size_tokens;
            blocks_[i].in_use = false;
            blocks_[i].sequence_id = -1;
            free_list_.push_back(i);
        }

        stats_.total_blocks = config_.num_blocks;
        stats_.free_blocks = config_.num_blocks;
        stats_.total_memory = total_memory;

        if (config_.enable_l2_persistence && config_.l2_persistence_scope != 0) {
            configure_l2_persistence(static_cast<L2PersistenceScope>(config_.l2_persistence_scope));
        }
    }

    inline KVCacheAllocator::~KVCacheAllocator() {
        std::unique_lock lock(mutex_);
        reset_l2_persistence_locked();
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::allocate(int64_t sequence_id, int num_tokens) {
        if (num_tokens < 0) {
            throw std::invalid_argument("allocate: num_tokens must not be negative, got " + std::to_string(num_tokens));
        }

        std::unique_lock lock(mutex_);

        const int num_blocks_needed = (num_tokens + config_.block_size_tokens - 1) / config_.block_size_tokens;

        if (static_cast<int>(free_list_.size()) < num_blocks_needed) {
            const int need = num_blocks_needed - free_list_.size();
            evict(need);
        }

        if (static_cast<int>(free_list_.size()) < num_blocks_needed) {
            stats_.allocation_failures++;
            return {};
        }

        auto seq_it = sequence_blocks_.find(sequence_id);
        KVCacheBlock* last_block = (seq_it != sequence_blocks_.end() && !seq_it->second.empty()) ? &blocks_[seq_it->second.back()] : nullptr;
        std::vector<KVCacheBlock*> result;
        result.reserve(num_blocks_needed);

        for (int i = 0; i < num_blocks_needed; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();
            invalidate_prefix_entries_for_block(block_idx);

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
            block.prev = last_block;
            block.next = nullptr;
            if (last_block != nullptr) {
                last_block->next = &block;
            }
            last_block = &block;
            // A reused block must not inherit the sharing or sink state of its previous life.
            if (block.is_attention_sink) {
                const auto sink = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
                if (sink != sink_blocks_.end()) {
                    sink_blocks_.erase(sink);
                }
            }
            block.ref_count = 1;
            block.shared_by.clear();
            block.is_attention_sink = false;
            block.sink_position = -1;

            result.push_back(&block);
            sequence_blocks_[sequence_id].push_back(block_idx);

            stats_.allocated_blocks++;
            stats_.free_blocks--;
        }

        stats_.allocation_requests++;
        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;

        return result;
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::append(int64_t sequence_id, int num_tokens) {
        if (num_tokens < 0) {
            throw std::invalid_argument("append: num_tokens must not be negative, got " + std::to_string(num_tokens));
        }

        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return allocate(sequence_id, num_tokens);
        }

        const int existing_blocks = static_cast<int>(it->second.size());
        const int existing_tokens = existing_blocks * config_.block_size_tokens;
        const int total_needed = existing_tokens + num_tokens;
        const int num_blocks_needed = (total_needed + config_.block_size_tokens - 1) / config_.block_size_tokens;

        const int new_blocks_needed = num_blocks_needed - existing_blocks;

        if (new_blocks_needed <= 0) {
            update_lru(sequence_id);
            return {};
        }

        if (static_cast<int>(free_list_.size()) < new_blocks_needed) {
            const int need = new_blocks_needed - free_list_.size();
            // evict() may erase this sequence from sequence_blocks_; re-find it afterwards.
            evict(need);
            it = sequence_blocks_.find(sequence_id);
        }

        if (static_cast<int>(free_list_.size()) < new_blocks_needed) {
            stats_.allocation_failures++;
            return {};
        }

        // Null when the sequence was evicted and this append starts a new chain.
        KVCacheBlock* last_block = (it != sequence_blocks_.end() && !it->second.empty()) ? &blocks_[it->second.back()] : nullptr;
        std::vector<KVCacheBlock*> result;

        for (int i = 0; i < new_blocks_needed; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();
            invalidate_prefix_entries_for_block(block_idx);

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
            block.prev = last_block;
            block.next = nullptr;
            block.ref_count = 1;
            block.shared_by.clear();
            if (block.is_attention_sink) {
                const auto sink = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
                if (sink != sink_blocks_.end()) {
                    sink_blocks_.erase(sink);
                }
            }
            block.is_attention_sink = false;
            block.sink_position = -1;
            if (last_block != nullptr) {
                last_block->next = &block;
            }
            last_block = &block;

            result.push_back(&block);
            // operator[] recreates the entry if evict() removed it above.
            sequence_blocks_[sequence_id].push_back(block_idx);

            stats_.allocated_blocks++;
            stats_.free_blocks--;
        }

        stats_.allocation_requests++;
        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;

        return result;
    }

    // Return one block to the free list and update counters; callers hold mutex_.
    inline void KVCacheAllocator::free_block_internal(int block_idx) {
        KVCacheBlock& block = blocks_[block_idx];

        // Detach both neighbours before clearing our own links so surviving blocks cannot
        // keep traversing into a freed block.
        if (block.prev != nullptr && block.prev->next == &block) {
            block.prev->next = nullptr;
        }
        if (block.next != nullptr && block.next->prev == &block) {
            block.next->prev = nullptr;
        }

        if (block.is_attention_sink) {
            const auto sink = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
            if (sink != sink_blocks_.end()) {
                sink_blocks_.erase(sink);
            }
            block.is_attention_sink = false;
            block.sink_position = -1;
        }

        invalidate_prefix_entries_for_block(block_idx);
        block.in_use = false;
        block.sequence_id = -1;
        block.prev = nullptr;
        block.next = nullptr;
        block.ref_count = 1;
        block.shared_by.clear();
        free_list_.push_back(block_idx);

        --stats_.allocated_blocks;
        ++stats_.free_blocks;
    }

    inline bool KVCacheAllocator::release_block_reference(KVCacheBlock& block, int64_t sequence_id) {
        // Invariant: sequence_id names one live holder; shared_by holds the other holders.
        if (block.sequence_id == sequence_id) {
            if (!block.shared_by.empty()) {
                block.sequence_id = block.shared_by.back();
                block.shared_by.pop_back();
            } else {
                block.sequence_id = -1;
            }
        } else {
            const auto shared = std::find(block.shared_by.begin(), block.shared_by.end(), sequence_id);
            if (shared != block.shared_by.end()) {
                block.shared_by.erase(shared);
            }
        }

        if (block.ref_count > 1) {
            --block.ref_count;
            return false;
        }
        return true;
    }

    inline void KVCacheAllocator::free(int64_t sequence_id) {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return;
        }

        // Erase the entry unconditionally so a repeated free() is a no-op.
        const std::vector<int> blocks_to_free = std::move(it->second);
        sequence_blocks_.erase(it);

        for (const int block_idx : blocks_to_free) {
            KVCacheBlock& block = blocks_[block_idx];
            invalidate_prefix_entries_for_block(block_idx);

            // Release this sequence's reference; only the last holder frees the block.
            if (!release_block_reference(block, sequence_id)) {
                continue;
            }

            free_block_internal(block_idx);
        }

        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
    }

    inline void KVCacheAllocator::evict(int num_blocks_needed) {
        const int target_free = static_cast<int>(free_list_.size()) + std::max(0, num_blocks_needed);
        while (static_cast<int>(free_list_.size()) < target_free && !sequence_blocks_.empty()) {
            const std::optional<int64_t> oldest_seq = find_oldest_sequence();
            if (!oldest_seq.has_value()) {
                break;
            }

            auto it = sequence_blocks_.find(*oldest_seq);
            if (it == sequence_blocks_.end()) {
                break;
            }

            const int block_to_free = it->second.back();
            it->second.pop_back();

            KVCacheBlock& block = blocks_[block_to_free];
            invalidate_prefix_entries_for_block(block_to_free);

            // Release one reference; only the last holder frees the block.
            if (!release_block_reference(block, *oldest_seq)) {
                if (it->second.empty()) {
                    sequence_blocks_.erase(it);
                }
                continue;
            }

            free_block_internal(block_to_free);
            stats_.evictions++;

            if (it->second.empty()) {
                sequence_blocks_.erase(it);
            }
        }

        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
    }

    inline int KVCacheAllocator::evict_sequence_blocks(int64_t sequence_id, int num_blocks) {
        if (num_blocks <= 0) {
            return 0;
        }

        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return 0;
        }

        const int free_before = static_cast<int>(free_list_.size());
        int remaining = num_blocks;
        while (remaining > 0 && !it->second.empty()) {
            const int block_to_free = it->second.back();
            it->second.pop_back();
            --remaining;

            KVCacheBlock& block = blocks_[block_to_free];
            invalidate_prefix_entries_for_block(block_to_free);

            if (!release_block_reference(block, sequence_id)) {
                continue;
            }

            free_block_internal(block_to_free);
            stats_.evictions++;
        }

        if (it->second.empty()) {
            sequence_blocks_.erase(it);
        } else {
            blocks_[it->second.back()].next = nullptr;
        }

        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
        return static_cast<int>(free_list_.size()) - free_before;
    }

    inline std::vector<int64_t> KVCacheAllocator::get_sequence_ids() const {
        std::unique_lock lock(mutex_);

        std::vector<int64_t> result;
        result.reserve(sequence_blocks_.size());
        for (const auto& [seq_id, block_indices] : sequence_blocks_) {
            if (!block_indices.empty()) {
                result.push_back(seq_id);
            }
        }
        return result;
    }

    inline std::vector<const KVCacheBlock*> KVCacheAllocator::get_blocks(int64_t sequence_id) const {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return {};
        }

        std::vector<const KVCacheBlock*> result;
        result.reserve(it->second.size());

        for (const int block_idx : it->second) {
            result.push_back(&blocks_[block_idx]);
        }

        return result;
    }

    inline const KVCacheBlock* KVCacheAllocator::get_block(int64_t sequence_id, int block_index) const {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return nullptr;
        }

        if (block_index < 0 || block_index >= static_cast<int>(it->second.size())) {
            return nullptr;
        }

        return &blocks_[it->second[block_index]];
    }

    inline std::optional<KVCacheAllocator::PrefixMatch> KVCacheAllocator::find_prefix_match(const void* prefix_tokens, int prefix_length) {
        if (!config_.enable_prefix_caching) {
            return std::nullopt;
        }

        std::unique_lock lock(mutex_);

        if (prefix_tokens == nullptr || prefix_length <= 0) {
            stats_.prefix_cache_misses++;
            return std::nullopt;
        }

        const uint64_t hash = compute_prefix_hash(prefix_tokens, prefix_length);
        auto it = prefix_cache_.find(hash);

        if (it != prefix_cache_.end()) {
            const auto& entry = it->second;
            if (entry.block_indices.empty() || entry.block_indices.front() < 0 || entry.block_indices.front() >= static_cast<int>(blocks_.size())) {
                prefix_cache_.erase(it);
                stats_.prefix_cache_misses++;
                return std::nullopt;
            }

            const int first_block = entry.block_indices.front();
            const KVCacheBlock& block = blocks_[first_block];
            if (block.in_use && block.sequence_id >= 0) {
                const auto seq_it = sequence_blocks_.find(block.sequence_id);
                const int available_tokens = seq_it != sequence_blocks_.end() ? static_cast<int>(seq_it->second.size()) * config_.block_size_tokens : 0;
                bool still_valid = seq_it != sequence_blocks_.end() && seq_it->second.size() >= entry.block_indices.size();
                if (still_valid) {
                    for (size_t i = 0; i < entry.block_indices.size(); ++i) {
                        const int idx = entry.block_indices[i];
                        if (idx < 0 || idx >= static_cast<int>(blocks_.size()) || !blocks_[idx].in_use || seq_it->second[i] != idx) {
                            still_valid = false;
                            break;
                        }
                    }
                }
                still_valid = still_valid && entry.num_tokens <= available_tokens;
                if (still_valid) {
                    stats_.prefix_cache_hits++;
                    // Report the registered prefix length, capped by the requested prefix length.
                    const int matching_tokens = std::min(prefix_length, entry.num_tokens);
                    return PrefixMatch {.sequence_id = block.sequence_id, .num_matching_tokens = matching_tokens, .first_block_index = 0};
                }
            }

            prefix_cache_.erase(it);
        }

        stats_.prefix_cache_misses++;
        return std::nullopt;
    }

    inline void KVCacheAllocator::update_prefix_cache(int64_t sequence_id, const void* data, int num_tokens) {
        if (!config_.enable_prefix_caching) {
            return;
        }

        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end() || it->second.empty() || data == nullptr || num_tokens <= 0) {
            return;
        }

        const auto blocks_for_tokens = [this](int tokens) { return (tokens + config_.block_size_tokens - 1) / config_.block_size_tokens; };

        const int entry_blocks = blocks_for_tokens(num_tokens);
        if (config_.max_prefix_blocks <= 0 || entry_blocks > config_.max_prefix_blocks || static_cast<int>(it->second.size()) < entry_blocks) {
            return;
        }

        const uint64_t hash = compute_prefix_hash(data, num_tokens);

        if (const auto existing = prefix_cache_.find(hash); existing != prefix_cache_.end()) {
            prefix_cache_.erase(existing);
        }

        int cached_blocks = 0;
        for (const auto& [entry_hash, entry] : prefix_cache_) {
            (void)entry_hash;
            cached_blocks += blocks_for_tokens(entry.num_tokens);
        }

        while (!prefix_cache_.empty() && cached_blocks + entry_blocks > config_.max_prefix_blocks) {
            auto oldest = prefix_cache_.end();
            for (auto candidate = prefix_cache_.begin(); candidate != prefix_cache_.end(); ++candidate) {
                if (oldest == prefix_cache_.end() || candidate->second.order < oldest->second.order) {
                    oldest = candidate;
                }
            }
            cached_blocks -= blocks_for_tokens(oldest->second.num_tokens);
            prefix_cache_.erase(oldest);
        }

        PrefixCacheEntry entry;
        entry.block_indices.assign(it->second.begin(), it->second.begin() + entry_blocks);
        entry.num_tokens = num_tokens;
        entry.order = ++access_counter_;
        prefix_cache_[hash] = std::move(entry);
    }

    inline KVCacheStats KVCacheAllocator::get_stats() const {
        std::unique_lock lock(mutex_);

        KVCacheStats stats = stats_;
        stats.fragmentation_percent = stats_.total_blocks > 0 ? (100.0f * stats_.free_blocks / stats_.total_blocks) : 0.0f;

        return stats;
    }

    inline void KVCacheAllocator::reset_stats() {
        std::unique_lock lock(mutex_);
        stats_.prefix_cache_hits = 0;
        stats_.prefix_cache_misses = 0;
        stats_.evictions = 0;
        stats_.allocation_requests = 0;
        stats_.allocation_failures = 0;
    }

    inline void KVCacheAllocator::update_lru(int64_t sequence_id) {
        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return;
        }

        for (const int block_idx : it->second) {
            blocks_[block_idx].last_access = ++access_counter_;
        }
    }

    inline uint64_t KVCacheAllocator::compute_prefix_hash(const void* tokens, int num_tokens) const {
        const uint64_t p1 = 0x9e3779b97f4a7c15ULL;
        const uint64_t p2 = 0xbf58476d1ce4e5b9ULL;

        uint64_t hash = 0xcbf29ce484222325ULL;

        const float* data = static_cast<const float*>(tokens);
        // Only the first 1024 floats participate, so saturate the element count instead
        // of allowing a signed int product to overflow before the min().
        size_t num_floats = num_tokens > 0 ? static_cast<size_t>(num_tokens) : 0;
        const size_t factors[] = {static_cast<size_t>(config_.num_heads), static_cast<size_t>(config_.head_dim)};
        for (const size_t factor : factors) {
            if (factor == 0) {
                num_floats = 0;
                break;
            }
            if (num_floats > std::numeric_limits<size_t>::max() / factor) {
                num_floats = std::numeric_limits<size_t>::max();
                break;
            }
            num_floats *= factor;
        }
        const size_t limit = std::min<size_t>(num_floats, 1024);

        for (size_t i = 0; i < limit; i += 4) {
            uint32_t bits = std::bit_cast<uint32_t>(data[i]);
            hash ^= static_cast<uint64_t>(bits) + p1 + (hash << 6) + (hash >> 2);
        }

        return hash ^ (p2 * (static_cast<uint64_t>(num_tokens) + static_cast<uint64_t>(config_.num_heads) * static_cast<uint64_t>(config_.head_dim)));
    }

    inline void KVCacheAllocator::add_to_sequence(int64_t sequence_id, int block_idx) {
        sequence_blocks_[sequence_id].push_back(block_idx);
    }

    inline void KVCacheAllocator::remove_from_sequence(int64_t sequence_id) {
        sequence_blocks_.erase(sequence_id);
    }

    inline std::optional<int64_t> KVCacheAllocator::find_oldest_sequence() const {
        uint64_t oldest_access = UINT64_MAX;
        std::optional<int64_t> oldest_sequence;

        for (const auto& [seq_id, blocks] : sequence_blocks_) {
            if (!blocks.empty()) {
                const uint64_t last_access = blocks_[blocks.back()].last_access;
                if (!oldest_sequence.has_value() || last_access < oldest_access) {
                    oldest_access = last_access;
                    oldest_sequence = seq_id;
                }
            }
        }

        return oldest_sequence;
    }

    inline void KVCacheAllocator::invalidate_prefix_entries_for_block(int block_idx) {
        for (auto it = prefix_cache_.begin(); it != prefix_cache_.end();) {
            const auto& indices = it->second.block_indices;
            if (std::find(indices.begin(), indices.end(), block_idx) != indices.end()) {
                it = prefix_cache_.erase(it);
            } else {
                ++it;
            }
        }
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::fork_prefix_blocks(int64_t source_sequence_id, int64_t new_sequence_id, int num_prefix_blocks) {
        std::unique_lock lock(mutex_);

        if (num_prefix_blocks <= 0 || source_sequence_id == new_sequence_id) {
            return {};
        }

        auto src_it = sequence_blocks_.find(source_sequence_id);
        if (src_it == sequence_blocks_.end() || static_cast<int>(src_it->second.size()) < num_prefix_blocks) {
            return {};
        }
        if (sequence_blocks_.find(new_sequence_id) != sequence_blocks_.end()) {
            return {};
        }

        std::vector<KVCacheBlock*> result;
        for (int i = 0; i < num_prefix_blocks; ++i) {
            const int block_idx = src_it->second[i];
            KVCacheBlock& block = blocks_[block_idx];

            block.ref_count++;
            block.shared_by.push_back(new_sequence_id);

            result.push_back(&block);
        }

        sequence_blocks_[new_sequence_id] = std::vector<int>(src_it->second.begin(), src_it->second.begin() + num_prefix_blocks);

        return result;
    }

    inline void KVCacheAllocator::merge_prefix_blocks(int64_t sequence_id) {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return;
        }

        // Release this sequence's references; blocks still held by forks stay allocated.
        const std::vector<int> blocks_to_release = std::move(it->second);
        sequence_blocks_.erase(it);

        for (const int block_idx : blocks_to_release) {
            KVCacheBlock& block = blocks_[block_idx];
            invalidate_prefix_entries_for_block(block_idx);

            if (!release_block_reference(block, sequence_id)) {
                continue;
            }

            free_block_internal(block_idx);
        }

        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
    }

    inline uint64_t KVCacheAllocator::compute_content_hash(const void* tokens, int num_tokens) const {
        const uint64_t p1 = 0x9e3779b97f4a7c15ULL;
        const uint64_t p2 = 0xbf58476d1ce4e5b9ULL;

        uint64_t hash = 0xcbf29ce484222325ULL;

        if (tokens == nullptr || num_tokens <= 0) {
            return hash ^ p2;
        }

        // num_tokens counts tokens; the buffer holds num_tokens * num_heads * head_dim floats.
        constexpr size_t kMaxHashFloats = 1024;
        size_t num_floats = static_cast<size_t>(num_tokens);
        const size_t factors[] = {static_cast<size_t>(config_.num_heads), static_cast<size_t>(config_.head_dim)};
        for (const size_t factor : factors) {
            if (factor == 0) {
                num_floats = 0;
                break;
            }
            if (num_floats > kMaxHashFloats / factor) {
                num_floats = kMaxHashFloats;
                break;
            }
            num_floats *= factor;
        }
        const size_t limit = std::min<size_t>(num_floats, kMaxHashFloats);

        const float* data = static_cast<const float*>(tokens);
        for (size_t i = 0; i < limit; i += 4) {
            const uint32_t bits = std::bit_cast<uint32_t>(data[i]);
            hash ^= static_cast<uint64_t>(bits) + p1 + (hash << 6) + (hash >> 2);
        }

        return hash ^ p2;
    }

    inline std::vector<int64_t> KVCacheAllocator::find_sequences_with_prefix(int64_t reference_sequence_id) const {
        std::unique_lock lock(mutex_);

        std::vector<int64_t> result;
        auto ref_it = sequence_blocks_.find(reference_sequence_id);
        if (ref_it == sequence_blocks_.end()) {
            return result;
        }

        for (const auto& [seq_id, blocks] : sequence_blocks_) {
            if (seq_id == reference_sequence_id) {
                continue;
            }
            // Min-length prefix match: partial forks still share their common prefix.
            const size_t m = std::min(blocks.size(), ref_it->second.size());
            if (m == 0) {
                continue;
            }
            bool match = true;
            for (size_t i = 0; i < m && match; ++i) {
                if (blocks[i] != ref_it->second[i]) {
                    match = false;
                }
            }
            if (match) {
                result.push_back(seq_id);
            }
        }

        return result;
    }

    inline KVCacheAllocator::FragmentationReport KVCacheAllocator::analyze_fragmentation() const {
        std::unique_lock lock(mutex_);

        FragmentationReport report;
        report.num_free_blocks = static_cast<int>(free_list_.size());

        if (report.num_free_blocks == 0) {
            report.ratio = 0.0f;
            report.avg_free_block_size = 0.0f;
            report.largest_free_block_size = 0.0f;
            return report;
        }

        report.largest_free_block_size = 0.0f;

        // Largest run of consecutive free blocks, in tokens; blocks_[i].in_use marks free blocks.
        int current_run = 0;
        for (int i = 0; i < config_.num_blocks; ++i) {
            if (blocks_[i].in_use) {
                current_run = 0;
                continue;
            }
            ++current_run;
            const float run_tokens = static_cast<float>(current_run * config_.block_size_tokens);
            report.largest_free_block_size = std::max(report.largest_free_block_size, run_tokens);
        }

        const int total_free = report.num_free_blocks * config_.block_size_tokens;

        report.avg_free_block_size = static_cast<float>(total_free) / report.num_free_blocks;
        report.ratio = stats_.total_blocks > 0 ? (100.0f * report.num_free_blocks / stats_.total_blocks) : 0.0f;

        return report;
    }

    inline bool KVCacheAllocator::needs_compaction(float threshold_pct) const {
        auto report = analyze_fragmentation();
        return report.ratio > threshold_pct;
    }

    inline void KVCacheAllocator::compact() {
        std::unique_lock lock(mutex_);

        char* const base_ptr = static_cast<char*>(gpu_memory_.data());
        std::vector<int> order;
        order.reserve(config_.num_blocks);
        std::vector<char> seen(config_.num_blocks, 0);

        // Keep each sequence's blocks contiguous and in sequence order.
        for (const auto& [sequence_id, sequence] : sequence_blocks_) {
            (void)sequence_id;
            for (const int old_idx : sequence) {
                if (old_idx < 0 || old_idx >= config_.num_blocks || seen[old_idx] || !blocks_[old_idx].in_use) {
                    continue;
                }
                seen[old_idx] = 1;
                order.push_back(old_idx);
            }
        }
        for (int i = 0; i < config_.num_blocks; ++i) {
            if (blocks_[i].in_use && !seen[i]) {
                seen[i] = 1;
                order.push_back(i);
            }
        }

        if (order.empty()) {
            return;
        }

        const int allocated_count = static_cast<int>(order.size());
        std::vector<int> old_to_new(config_.num_blocks, -1);
        for (int i = 0; i < allocated_count; ++i) {
            old_to_new[order[i]] = i;
        }
        int free_slot = allocated_count;
        for (int i = 0; i < config_.num_blocks; ++i) {
            if (!seen[i]) {
                old_to_new[i] = free_slot++;
            }
        }

        std::vector<KVCacheBlock> old_blocks = std::move(blocks_);
        std::vector<int> old_sink_indices;
        old_sink_indices.reserve(sink_blocks_.size());
        for (const KVCacheBlock* sink : sink_blocks_) {
            const ptrdiff_t old_idx = sink - old_blocks.data();
            if (old_idx >= 0 && old_idx < config_.num_blocks) {
                old_sink_indices.push_back(static_cast<int>(old_idx));
            }
        }

        // Link every block's data pointer to its physical slot. Compaction renumbers the
        // live blocks to 0..allocated_count-1, so their device contents must move with
        // them; free slots keep the same offset invariant for future allocations.
        const size_t slot_bytes = block_memory_size_;
        if (slot_bytes > 0) {
            const auto slot_ptr = [base_ptr, slot_bytes](int idx) { return base_ptr + static_cast<size_t>(idx) * slot_bytes; };
            const auto copy_slot = [&](int dst, int src) {
                if (dst == src) {
                    return;
                }
                CUDA_CHECK(cudaMemcpy(slot_ptr(dst), slot_ptr(src), slot_bytes, cudaMemcpyDeviceToDevice));
            };

            std::vector<int> dest_of(config_.num_blocks, -1);
            std::vector<int> indegree(config_.num_blocks, 0);
            for (int old_idx = 0; old_idx < config_.num_blocks; ++old_idx) {
                if (seen[old_idx]) {
                    dest_of[old_idx] = old_to_new[old_idx];
                    ++indegree[dest_of[old_idx]];
                }
            }
            const auto is_used = [&](int idx) { return idx >= 0 && idx < config_.num_blocks && seen[idx] != 0; };

            std::vector<char> moved(config_.num_blocks, 0);
            // Paths end in a free slot: move from the tail toward the head so each source
            // is read before its destination is overwritten.
            for (int src = 0; src < config_.num_blocks; ++src) {
                if (!is_used(src) || indegree[src] != 0) {
                    continue;
                }
                std::vector<int> chain;
                int cur = src;
                while (is_used(cur) && !moved[cur]) {
                    chain.push_back(cur);
                    moved[cur] = 1;
                    cur = dest_of[cur];
                }
                for (int i = static_cast<int>(chain.size()) - 1; i >= 0; --i) {
                    copy_slot(dest_of[chain[static_cast<size_t>(i)]], chain[static_cast<size_t>(i)]);
                }
            }

            // Remaining nodes form cycles; use one temporary device slot to rotate them.
            std::unique_ptr<memory::Buffer<void>> temp_slot;
            for (int src = 0; src < config_.num_blocks; ++src) {
                if (!is_used(src) || moved[src]) {
                    continue;
                }
                std::vector<int> cycle;
                int cur = src;
                while (is_used(cur) && !moved[cur]) {
                    cycle.push_back(cur);
                    moved[cur] = 1;
                    cur = dest_of[cur];
                }
                if (cycle.size() <= 1) {
                    if (cycle.size() == 1) {
                        copy_slot(dest_of[cycle[0]], cycle[0]);
                    }
                    continue;
                }
                if (!temp_slot) {
                    temp_slot = std::make_unique<memory::Buffer<void>>(slot_bytes);
                }
                CUDA_CHECK(cudaMemcpy(temp_slot->data(), slot_ptr(cycle.back()), slot_bytes, cudaMemcpyDeviceToDevice));
                for (size_t i = cycle.size() - 1; i >= 1; --i) {
                    copy_slot(cycle[i], cycle[i - 1]);
                }
                CUDA_CHECK(cudaMemcpy(slot_ptr(cycle.front()), temp_slot->data(), slot_bytes, cudaMemcpyDeviceToDevice));
            }
        }

        blocks_.assign(config_.num_blocks, KVCacheBlock {});
        for (int old_idx = 0; old_idx < config_.num_blocks; ++old_idx) {
            const int new_idx = old_to_new[old_idx];
            blocks_[new_idx] = old_blocks[old_idx];
            blocks_[new_idx].block_id = new_idx;
            if (seen[old_idx]) {
                blocks_[new_idx].data = base_ptr + static_cast<size_t>(new_idx) * block_memory_size_;
            }
        }

        const auto remap_pointer = [&](KVCacheBlock* ptr) -> KVCacheBlock* {
            if (ptr == nullptr) {
                return nullptr;
            }
            const ptrdiff_t old_idx = ptr - old_blocks.data();
            if (old_idx < 0 || old_idx >= config_.num_blocks) {
                return nullptr;
            }
            const int new_idx = old_to_new[old_idx];
            return new_idx >= 0 && new_idx < allocated_count ? &blocks_[new_idx] : nullptr;
        };
        for (int i = 0; i < allocated_count; ++i) {
            blocks_[i].prev = remap_pointer(blocks_[i].prev);
            blocks_[i].next = remap_pointer(blocks_[i].next);
        }
        for (int i = allocated_count; i < config_.num_blocks; ++i) {
            blocks_[i].prev = nullptr;
            blocks_[i].next = nullptr;
            blocks_[i].in_use = false;
            blocks_[i].sequence_id = -1;
            blocks_[i].block_id = i;
            blocks_[i].data = base_ptr + static_cast<size_t>(i) * block_memory_size_;
            blocks_[i].num_tokens = config_.block_size_tokens;
            blocks_[i].last_access = 0;
            blocks_[i].ref_count = 1;
            blocks_[i].shared_by.clear();
            blocks_[i].is_attention_sink = false;
            blocks_[i].sink_position = -1;
        }

        for (auto seq_it = sequence_blocks_.begin(); seq_it != sequence_blocks_.end();) {
            std::vector<int> remapped;
            remapped.reserve(seq_it->second.size());
            for (const int block_idx : seq_it->second) {
                if (block_idx < 0 || block_idx >= config_.num_blocks) {
                    continue;
                }
                const int new_idx = old_to_new[block_idx];
                if (new_idx >= 0 && new_idx < allocated_count) {
                    remapped.push_back(new_idx);
                }
            }
            if (remapped.empty()) {
                seq_it = sequence_blocks_.erase(seq_it);
                continue;
            }
            seq_it->second = std::move(remapped);
            ++seq_it;
        }

        sink_blocks_.clear();
        for (const int old_idx : old_sink_indices) {
            const int new_idx = old_to_new[old_idx];
            if (new_idx >= 0 && new_idx < allocated_count && blocks_[new_idx].is_attention_sink
                && std::find(sink_blocks_.begin(), sink_blocks_.end(), &blocks_[new_idx]) == sink_blocks_.end()) {
                sink_blocks_.push_back(&blocks_[new_idx]);
            }
        }

        for (auto prefix_it = prefix_cache_.begin(); prefix_it != prefix_cache_.end();) {
            auto& indices = prefix_it->second.block_indices;
            bool valid = !indices.empty();
            std::vector<int> remapped;
            remapped.reserve(indices.size());
            for (const int old_idx : indices) {
                if (old_idx < 0 || old_idx >= config_.num_blocks) {
                    valid = false;
                    break;
                }
                const int new_idx = old_to_new[old_idx];
                if (new_idx < 0 || new_idx >= allocated_count) {
                    valid = false;
                    break;
                }
                remapped.push_back(new_idx);
            }
            if (!valid) {
                prefix_it = prefix_cache_.erase(prefix_it);
            } else {
                indices = std::move(remapped);
                ++prefix_it;
            }
        }

        free_list_.clear();
        for (int i = allocated_count; i < config_.num_blocks; ++i) {
            free_list_.push_back(i);
        }
    }

    inline void KVCacheAllocator::set_l2_persistence_hint(void* ptr, size_t size, bool persist, cudaStream_t stream) {
        if (!config_.enable_l2_persistence || ptr == nullptr || size == 0) {
            return;
        }

        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        cudaDeviceProp prop {};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (prop.persistingL2CacheMaxSize == 0 || prop.accessPolicyMaxWindowSize <= 0) {
            return;
        }

        cudaStreamAttrValue value {};
        value.accessPolicyWindow.base_ptr = ptr;
        value.accessPolicyWindow.num_bytes = std::min(size, static_cast<size_t>(prop.accessPolicyMaxWindowSize));
        value.accessPolicyWindow.hitRatio = persist ? 1.0f : 0.0f;
        value.accessPolicyWindow.hitProp = persist ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
        value.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &value) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }

    inline void KVCacheAllocator::reset_l2_persistence_locked() {
        if (!l2_window_configured_ && !saved_l2_limit_.has_value()) {
            l2_scope_ = L2PersistenceScope::None;
            l2_device_ = -1;
            return;
        }

        int caller_device = -1;
        const bool have_caller = cudaGetDevice(&caller_device) == cudaSuccess;
        if (!have_caller) {
            (void)cudaGetLastError();
        }
        bool switched = false;
        if (have_caller && l2_device_ >= 0 && caller_device != l2_device_) {
            if (cudaSetDevice(l2_device_) == cudaSuccess) {
                switched = true;
            } else {
                (void)cudaGetLastError();
            }
        }

        if (l2_window_configured_) {
            cudaStreamAttrValue value {};
            value.accessPolicyWindow.base_ptr = nullptr;
            value.accessPolicyWindow.num_bytes = 0;
            value.accessPolicyWindow.hitRatio = 0.0f;
            value.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            value.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            if (cudaStreamSetAttribute(l2_stream_, cudaStreamAttributeAccessPolicyWindow, &value) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            l2_window_configured_ = false;
            l2_stream_ = nullptr;
        }
        if (saved_l2_limit_.has_value()) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, saved_l2_limit_.value()) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            saved_l2_limit_.reset();
        }
        if (switched && cudaSetDevice(caller_device) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        l2_scope_ = L2PersistenceScope::None;
        l2_device_ = -1;
    }

    inline void KVCacheAllocator::configure_l2_persistence(L2PersistenceScope scope, cudaStream_t stream) {
        std::unique_lock lock(mutex_);
        if (scope == L2PersistenceScope::None || !config_.enable_l2_persistence) {
            reset_l2_persistence_locked();
            return;
        }
        if (gpu_memory_.data() == nullptr || gpu_memory_.size() == 0) {
            l2_scope_ = scope;
            return;
        }

        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            l2_scope_ = scope;
            return;
        }
        cudaDeviceProp prop {};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            (void)cudaGetLastError();
            l2_scope_ = scope;
            return;
        }
        if (prop.persistingL2CacheMaxSize == 0 || prop.accessPolicyMaxWindowSize <= 0) {
            // The device exposes no persisting L2 cache; keep the requested scope
            // observable but leave the device and stream untouched.
            l2_scope_ = scope;
            return;
        }

        if (l2_window_configured_ || saved_l2_limit_.has_value()) {
            reset_l2_persistence_locked();
        }
        if (!saved_l2_limit_.has_value()) {
            size_t current_limit = 0;
            if (cudaDeviceGetLimit(&current_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess) {
                saved_l2_limit_ = current_limit;
            } else {
                (void)cudaGetLastError();
                saved_l2_limit_ = size_t {0};
            }
            l2_device_ = device;
        }

        size_t desired_limit = std::min(gpu_memory_.size(), static_cast<size_t>(prop.persistingL2CacheMaxSize));
        if (scope == L2PersistenceScope::Iterative) {
            desired_limit /= 2;
        }
        const cudaError_t limit_status = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, desired_limit);
        if (limit_status != cudaSuccess) {
            (void)cudaGetLastError();
            reset_l2_persistence_locked();
            throw ::cuda::device::CudaException(limit_status, __FILE__, __LINE__);
        }

        cudaStreamAttrValue value {};
        value.accessPolicyWindow.base_ptr = gpu_memory_.data();
        value.accessPolicyWindow.num_bytes = std::min(gpu_memory_.size(), static_cast<size_t>(prop.accessPolicyMaxWindowSize));
        value.accessPolicyWindow.hitRatio = (scope == L2PersistenceScope::Iterative) ? 0.5f : 1.0f;
        value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        value.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        const cudaError_t attr_status = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &value);
        if (attr_status != cudaSuccess) {
            (void)cudaGetLastError();
            reset_l2_persistence_locked();
            throw ::cuda::device::CudaException(attr_status, __FILE__, __LINE__);
        }

        l2_window_configured_ = true;
        l2_stream_ = stream;
        l2_device_ = device;
        l2_scope_ = scope;
    }

    inline void KVCacheAllocator::promote_to_sink(int block_idx, int position) {
        std::unique_lock lock(mutex_);

        if (block_idx < 0 || block_idx >= static_cast<int>(blocks_.size())) {
            return;
        }
        KVCacheBlock& block = blocks_[block_idx];
        if (!config_.enable_sink_separation || block.is_attention_sink || !block.in_use) {
            return;
        }

        block.is_attention_sink = true;
        block.sink_position = position;
        block.last_access += config_.sink_eviction_bonus;

        sink_blocks_.push_back(&block);
    }

    inline void KVCacheAllocator::demote_from_sink(int block_idx) {
        std::unique_lock lock(mutex_);

        if (block_idx < 0 || block_idx >= static_cast<int>(blocks_.size())) {
            return;
        }
        KVCacheBlock& block = blocks_[block_idx];
        if (!block.is_attention_sink) {
            return;
        }

        block.is_attention_sink = false;
        block.sink_position = -1;

        auto it = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
        if (it != sink_blocks_.end()) {
            sink_blocks_.erase(it);
        }
    }

    inline bool KVCacheAllocator::is_sink_block(int block_idx) const {
        std::unique_lock lock(mutex_);
        if (block_idx < 0 || block_idx >= static_cast<int>(blocks_.size())) {
            return false;
        }
        return blocks_[block_idx].is_attention_sink;
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::get_sink_blocks() const {
        std::unique_lock lock(mutex_);
        return sink_blocks_;
    }

    inline int KVCacheAllocator::select_optimal_block_size(int num_tokens) const {
        if (!config_.enable_dynamic_block_sizing) {
            return config_.block_size_tokens;
        }

        int best_size = config_.block_size_tokens;
        for (int size : config_.available_block_sizes) {
            if (size >= num_tokens && size <= config_.block_size_tokens) {
                best_size = size;
                break;
            }
        }
        return best_size;
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::allocate_with_dynamic_size(int64_t sequence_id, int num_tokens) {
        if (num_tokens < 0) {
            throw std::invalid_argument("allocate_with_dynamic_size: num_tokens must not be negative, got " + std::to_string(num_tokens));
        }

        const int block_size = select_optimal_block_size(num_tokens);
        const int num_blocks = (num_tokens + block_size - 1) / block_size;

        std::unique_lock lock(mutex_);

        if (static_cast<int>(free_list_.size()) < num_blocks) {
            evict(num_blocks - static_cast<int>(free_list_.size()));
        }

        if (static_cast<int>(free_list_.size()) < num_blocks) {
            stats_.allocation_failures++;
            return {};
        }

        auto seq_it = sequence_blocks_.find(sequence_id);
        KVCacheBlock* last_block = (seq_it != sequence_blocks_.end() && !seq_it->second.empty()) ? &blocks_[seq_it->second.back()] : nullptr;

        std::vector<KVCacheBlock*> result;
        result.reserve(num_blocks);
        for (int i = 0; i < num_blocks; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();
            invalidate_prefix_entries_for_block(block_idx);

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
            block.prev = last_block;
            block.next = nullptr;
            if (last_block != nullptr) {
                last_block->next = &block;
            }
            last_block = &block;
            block.ref_count = 1;
            block.shared_by.clear();
            if (block.is_attention_sink) {
                const auto sink = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
                if (sink != sink_blocks_.end()) {
                    sink_blocks_.erase(sink);
                }
            }
            block.is_attention_sink = false;
            block.sink_position = -1;

            result.push_back(&block);
            sequence_blocks_[sequence_id].push_back(block_idx);

            stats_.allocated_blocks++;
            stats_.free_blocks--;
        }

        stats_.allocation_requests++;
        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
        return result;
    }

    inline void KVCacheAllocator::prefill_chunk(int64_t sequence_id, const ChunkedPrefill& chunk, const stream::Stream& stream) {
        if (chunk.offset < 0 || chunk.length <= 0) {
            return;
        }
        if (chunk.offset > std::numeric_limits<int>::max() - chunk.length) {
            throw std::invalid_argument("prefill_chunk: offset + length overflows int");
        }
        const int64_t total_tokens = static_cast<int64_t>(chunk.offset) + static_cast<int64_t>(chunk.length);
        size_t elements_per_token = static_cast<size_t>(config_.num_layers);
        const size_t factors[] = {static_cast<size_t>(config_.num_heads), static_cast<size_t>(config_.head_dim)};
        for (const size_t factor : factors) {
            if (elements_per_token > std::numeric_limits<size_t>::max() / factor) {
                throw std::invalid_argument("prefill_chunk: embedding size overflows size_t");
            }
            elements_per_token *= factor;
        }
        if (static_cast<uint64_t>(total_tokens) > std::numeric_limits<size_t>::max() / elements_per_token) {
            throw std::invalid_argument("prefill_chunk: chunk element count overflows size_t");
        }
        const size_t needed_elements = static_cast<size_t>(total_tokens) * elements_per_token;
        if (chunk.embedding.size() < needed_elements) {
            throw std::invalid_argument("prefill_chunk: embedding has " + std::to_string(chunk.embedding.size()) + " elements but chunk offset=" + std::to_string(chunk.offset)
                                        + " length=" + std::to_string(chunk.length) + " needs " + std::to_string(needed_elements));
        }

        std::unique_lock lock(mutex_);

        const int block_size = config_.block_size_tokens;
        const int required_blocks = (chunk.offset + chunk.length + block_size - 1) / block_size;

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            allocate_with_dynamic_size(sequence_id, chunk.offset + chunk.length);
            it = sequence_blocks_.find(sequence_id);
        } else if (static_cast<int>(it->second.size()) < required_blocks) {
            const int missing = required_blocks - static_cast<int>(it->second.size());
            append(sequence_id, missing * block_size);
            it = sequence_blocks_.find(sequence_id);
        }

        if (it == sequence_blocks_.end()) {
            return;
        }

        const int start_block = chunk.offset / block_size;
        const int end_block = std::min(required_blocks, static_cast<int>(it->second.size()));
        if (start_block >= end_block) {
            return;
        }

        std::vector<KVCacheBlock*> chunk_blocks;
        chunk_blocks.reserve(static_cast<size_t>(end_block - start_block));
        for (int b = start_block; b < end_block; ++b) {
            chunk_blocks.push_back(&blocks_[it->second[b]]);
        }

        const float* embedding_data = chunk.embedding.data();
        const size_t embedding_elements_per_token = elements_per_token;
        const size_t bytes_per_token = embedding_elements_per_token * sizeof(float);
        const int tokens_before_in_first_block = chunk.offset % block_size;

        int token_offset = 0;
        for (size_t b = 0; b < chunk_blocks.size() && token_offset < chunk.length; ++b) {
            KVCacheBlock* block = chunk_blocks[b];
            const int block_token_start = (b == 0) ? tokens_before_in_first_block : 0;
            const int space = block->num_tokens - block_token_start;
            if (space <= 0) {
                continue;
            }

            const int tokens_in_block = std::min(space, chunk.length - token_offset);
            if (tokens_in_block <= 0) {
                break;
            }

            const float* src = embedding_data + static_cast<size_t>(chunk.offset + token_offset) * embedding_elements_per_token;
            float* dst = static_cast<float*>(block->data) + static_cast<size_t>(block_token_start) * embedding_elements_per_token;
            CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(tokens_in_block) * bytes_per_token, cudaMemcpyDeviceToDevice, stream.get()));
            token_offset += tokens_in_block;
        }
    }

}  // namespace cuda::memory
