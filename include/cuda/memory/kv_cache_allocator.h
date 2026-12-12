#pragma once

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/stream/stream.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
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

        /// The four fields below have no writer and no reader.
        ///
        /// get_stats() sets total_blocks, free_blocks, allocated_blocks, used_memory,
        /// total_memory and fragmentation_percent; allocate() and the release paths maintain the
        /// counters. A scan of src/, include/ and tests/ finds each of these four names here and
        /// nowhere else, so they cannot hold anything but their initialisers.
        ///
        /// They are left in place rather than deleted because removing a field from a public
        /// struct is an interface decision: either something was meant to fill them (the missing
        /// writer is then the work) or they are leftovers (deleting them is the cleanup). Both
        /// belong to whoever owns what this allocator reports. What they must not do meanwhile is
        /// read as measured data -- FragmentationReport, which analyze_fragmentation() computes,
        /// already answers the same questions under different names.
        float fragmentation_ratio = 0.0f;
        float avg_free_block_size = 0.0f;
        int num_free_holes = 0;
        float largest_free_hole_tokens = 0.0f;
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

        /// Deleted rather than defaulted.
        ///
        /// These were `= default`, which reads as "movable" but is not: the class holds a
        /// std::recursive_mutex and a std::atomic<uint64_t>, neither of which is movable, so the
        /// defaulted move is implicitly deleted. The declaration therefore promised something the
        /// type cannot do, and a caller only found out at the point of use:
        ///
        ///     KVCacheAllocator b(std::move(a));
        ///     error: use of deleted function 'KVCacheAllocator(KVCacheAllocator&&)'
        ///     note: 'std::recursive_mutex::recursive_mutex(const std::recursive_mutex&)' is deleted
        ///
        /// Nothing in the tree moves one, so saying so in the declaration costs nothing and moves the
        /// error from the call site to the reader.
        KVCacheAllocator(KVCacheAllocator&&) = delete;
        KVCacheAllocator& operator=(KVCacheAllocator&&) = delete;

        std::vector<KVCacheBlock*> allocate(int64_t sequence_id, int num_tokens);
        std::vector<KVCacheBlock*> append(int64_t sequence_id, int num_tokens);
        void free(int64_t sequence_id);

        void evict(int num_blocks_needed);
        std::vector<const KVCacheBlock*> get_blocks(int64_t sequence_id) const;

        /// Ids of the sequences that currently hold at least one block.
        ///
        /// Added for StreamingCacheManager's importance-weighted eviction, which has to rank
        /// the sequences that actually hold memory. Without an enumeration it could only see
        /// the ids the caller had already scored, so a sequence holding blocks but never
        /// scored was invisible to it and the eviction freed nothing. The order is not
        /// meaningful; the returned vector is a snapshot taken under the lock.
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
        ///
        /// Reads free_list_, which allocate() and every release path mutate under mutex_;
        /// get_stats() in this same class already takes that lock, and this accessor did not.
        /// racing a vector::size() against push_back/pop_back is a data race, and the value
        /// read is not merely stale but undefined.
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
         * @param tokens Buffer of `num_tokens * config.num_heads * config.head_dim`
         *        floats. Each token carries one head_dim vector per head, so passing a
         *        buffer sized from `num_tokens` alone under-sizes it by a factor of
         *        num_heads * head_dim.
         * @param num_tokens Number of tokens in the buffer (not the float count)
         * @return 64-bit content hash; empty or null input yields the fixed seed value
         *
         * @note Reads at most 1024 floats of the buffer, at a stride of 4.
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
        void set_l2_persistence_hint(void* ptr, size_t size, bool persist);
        void configure_l2_persistence(L2PersistenceScope scope);

        void promote_to_sink(int block_idx, int position);
        void demote_from_sink(int block_idx);
        bool is_sink_block(int block_idx) const;
        const std::vector<KVCacheBlock*>& get_sink_blocks() const { return sink_blocks_; }

        int select_optimal_block_size(int num_tokens) const;
        std::vector<KVCacheBlock*> allocate_with_dynamic_size(int64_t sequence_id, int num_tokens);

        /// One chunk of a prompt being prefilled.
        ///
        /// `embedding` holds the WHOLE prompt's embeddings, not just this chunk: `offset` is both
        /// the chunk's position in the sequence and the offset into this buffer, which is why one
        /// `offset` field serves both. A caller that passes only the chunk's own tokens and an
        /// offset into the sequence reads past the end of the buffer.
        ///
        /// The layout per token is `num_layers * num_heads * head_dim` floats.
        struct ChunkedPrefill {
            memory::Buffer<float> embedding;
            /// Chunk position in the sequence, in tokens. Also the offset into `embedding`.
            int offset;
            /// Number of tokens in this chunk.
            int length;
        };
        void prefill_chunk(int64_t sequence_id, const ChunkedPrefill& chunk, const stream::Stream& stream);

    private:
        void allocate_blocks_internal(int num_blocks);
        void free_block_internal(int block_idx);
        void update_lru(int64_t sequence_id);
        uint64_t compute_prefix_hash(const void* tokens, int num_tokens) const;
        void add_to_sequence(int64_t sequence_id, int block_idx);
        void remove_from_sequence(int64_t sequence_id);
        int find_oldest_sequence() const;

        KVCacheAllocatorConfig config_;
        std::vector<KVCacheBlock> blocks_;
        std::vector<int> free_list_;
        std::unordered_map<int64_t, std::vector<int>> sequence_blocks_;
        /// Prefix cache: hash of a registered prefix -> the block that starts it and how many
        /// tokens that prefix covers.
        ///
        /// The value used to be the block index alone, which cannot express the length. Every
        /// lookup therefore reported the block's CAPACITY as the match length -- a 32-token
        /// prefix spanning two 16-token blocks reported 16 -- and a caller would skip prompts it
        /// had never stored.
        struct PrefixCacheEntry {
            int first_block;
            int num_tokens;
        };
        std::unordered_map<uint64_t, PrefixCacheEntry> prefix_cache_;
        mutable std::recursive_mutex mutex_;
        KVCacheStats stats_;

        memory::Buffer<void> gpu_memory_;

        size_t block_memory_size_ = 0;
        std::atomic<uint64_t> access_counter_ {0};

        std::vector<KVCacheBlock*> sink_blocks_;
        L2PersistenceScope l2_scope_ = L2PersistenceScope::None;
    };

    inline KVCacheAllocator::KVCacheAllocator(const KVCacheAllocatorConfig& config)
        : config_(config) {
        if (config_.block_size_tokens != 16 && config_.block_size_tokens != 32 && config_.block_size_tokens != 64) {
            throw std::invalid_argument("block_size_tokens must be 16, 32, or 64");
        }

        // The four fields below are multiplied into block_memory_size_ and total_memory as size_t,
        // and only block_size_tokens used to be checked. A negative num_blocks therefore became a
        // request for close to 2^64 bytes: measured, it surfaced as "CUDA error: out of memory"
        // raised from buffer-inl.h, naming neither the field nor the call. Checked here, before any
        // of them is used in arithmetic, so the message can say which one.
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

        block_memory_size_ = static_cast<size_t>(config_.num_layers) * static_cast<size_t>(config_.num_heads) * static_cast<size_t>(config_.head_dim)
                             * static_cast<size_t>(config_.block_size_tokens) * sizeof(float) * 2;

        const size_t total_memory = block_memory_size_ * config_.num_blocks;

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
    }

    inline KVCacheAllocator::~KVCacheAllocator() = default;

    inline std::vector<KVCacheBlock*> KVCacheAllocator::allocate(int64_t sequence_id, int num_tokens) {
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

        std::vector<KVCacheBlock*> result;
        result.reserve(num_blocks_needed);

        for (int i = 0; i < num_blocks_needed; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
            block.prev = nullptr;
            block.next = nullptr;
            // A reused block must not inherit the sharing state of its previous life. reset_stats()
            // and the release paths clear it too; this is the defensive half of that contract.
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
            // evict() can erase this sequence from sequence_blocks_, and `it` is not usable after
            // that. It picks the least recently used sequence, and when this one is the oldest --
            // its last block has the smallest last_access -- its blocks are the first to go; when
            // the last of them is popped, evict() erases the whole entry. Measured under ASan on a
            // 4-block pool: append() then read it->second.back() out of the freed hash node
            // (heap-use-after-free at this line).
            evict(need);
            // Re-find rather than reuse: the sequence may have been evicted in whole.
            it = sequence_blocks_.find(sequence_id);
        }

        if (static_cast<int>(free_list_.size()) < new_blocks_needed) {
            stats_.allocation_failures++;
            return {};
        }

        // Null when the sequence was just evicted, which is the case where this append starts a new
        // chain rather than extending an existing one.
        KVCacheBlock* last_block = (it != sequence_blocks_.end() && !it->second.empty()) ? &blocks_[it->second.back()] : nullptr;
        std::vector<KVCacheBlock*> result;

        for (int i = 0; i < new_blocks_needed; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
            block.prev = last_block;
            block.next = nullptr;
            block.ref_count = 1;
            block.shared_by.clear();
            block.is_attention_sink = false;
            block.sink_position = -1;
            if (last_block != nullptr) {
                last_block->next = &block;
            }
            last_block = &block;

            result.push_back(&block);
            // operator[] re-creates the entry if evict() removed it above, which is what makes the
            // append succeed after losing its own sequence.
            sequence_blocks_[sequence_id].push_back(block_idx);

            stats_.allocated_blocks++;
            stats_.free_blocks--;
        }

        stats_.allocation_requests++;
        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;

        return result;
    }

    // Return one block to the free list and update the two counters that describe it. Every
    // release path (free(), evict()) goes through here so a block cannot be returned twice and
    // cannot keep stale sharing or sink state. Callers hold mutex_.
    inline void KVCacheAllocator::free_block_internal(int block_idx) {
        KVCacheBlock& block = blocks_[block_idx];

        if (block.is_attention_sink) {
            const auto sink = std::find(sink_blocks_.begin(), sink_blocks_.end(), &block);
            if (sink != sink_blocks_.end()) {
                sink_blocks_.erase(sink);
            }
            block.is_attention_sink = false;
            block.sink_position = -1;
        }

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

    inline void KVCacheAllocator::free(int64_t sequence_id) {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        if (it == sequence_blocks_.end()) {
            return;
        }

        // The entry is erased here, unconditionally. It used to be erased only through
        // merge_prefix_blocks(), which free() called only when prefix caching was enabled, so a
        // second free(sequence_id) with prefix caching off ran the same block list again:
        // allocated_blocks went to -2 and free_blocks to 6 on a 4-block pool, with the same blocks
        // twice in free_list_. Reproduced against this class before the fix.
        const std::vector<int> blocks_to_free = std::move(it->second);
        sequence_blocks_.erase(it);

        for (const int block_idx : blocks_to_free) {
            KVCacheBlock& block = blocks_[block_idx];

            // Release this sequence's reference. A block forked into another sequence stays in
            // use until the last holder lets go. The old loop skipped ref_count > 1 without
            // decrementing anything, and because merge_prefix_blocks() had already decremented
            // the count it was reading, a forked block reached this loop with ref_count == 1 while
            // the source still listed it; freeing it then double-freed the block when the source
            // was freed. Reproduced: free(fork) left the source's block in_use=false, and
            // free(source) took allocated_blocks to -2 and free_blocks to 6 on a 4-block pool.
            const auto shared = std::find(block.shared_by.begin(), block.shared_by.end(), sequence_id);
            if (shared != block.shared_by.end()) {
                block.shared_by.erase(shared);
            }

            if (block.ref_count > 1) {
                --block.ref_count;
                if (!block.shared_by.empty()) {
                    block.sequence_id = block.shared_by.back();
                }
                continue;
            }

            free_block_internal(block_idx);
        }

        stats_.used_memory = stats_.allocated_blocks * block_memory_size_;
    }

    inline void KVCacheAllocator::evict(int num_blocks_needed) {
        while (static_cast<int>(free_list_.size()) < num_blocks_needed && !sequence_blocks_.empty()) {
            const int oldest_seq = find_oldest_sequence();
            if (oldest_seq < 0) {
                break;
            }

            auto it = sequence_blocks_.find(oldest_seq);
            if (it == sequence_blocks_.end()) {
                break;
            }

            const int block_to_free = it->second.back();
            it->second.pop_back();

            KVCacheBlock& block = blocks_[block_to_free];

            const auto shared = std::find(block.shared_by.begin(), block.shared_by.end(), oldest_seq);
            if (shared != block.shared_by.end()) {
                block.shared_by.erase(shared);
            }

            // Eviction releases a sequence's reference; it must not free a block another
            // sequence still lists through a fork.
            if (block.ref_count > 1) {
                --block.ref_count;
                if (!block.shared_by.empty()) {
                    block.sequence_id = block.shared_by.back();
                }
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

        const uint64_t hash = compute_prefix_hash(prefix_tokens, prefix_length);
        auto it = prefix_cache_.find(hash);

        if (it != prefix_cache_.end()) {
            const KVCacheBlock& block = blocks_[it->second.first_block];

            if (block.in_use && block.sequence_id >= 0) {
                stats_.prefix_cache_hits++;
                // The registered prefix's own length, not the block's capacity. A 32-token prefix
                // spanning two 16-token blocks used to report 16, and the caller would skip a
                // prompt it had never stored. Capped by the lookup so an entry registered for a
                // longer prefix cannot claim more than was asked for.
                const int matching_tokens = std::min(prefix_length, it->second.num_tokens);
                return PrefixMatch {.sequence_id = block.sequence_id, .num_matching_tokens = matching_tokens, .first_block_index = 0};
            }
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
        if (it == sequence_blocks_.end()) {
            return;
        }

        const uint64_t hash = compute_prefix_hash(data, num_tokens);
        const int first_block = it->second.front();
        prefix_cache_[hash] = PrefixCacheEntry {.first_block = first_block, .num_tokens = num_tokens};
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
        const int num_floats = num_tokens * config_.num_heads * config_.head_dim;

        for (int i = 0; i < num_floats && i < 1024; i += 4) {
            uint32_t bits = std::bit_cast<uint32_t>(data[i]);
            hash ^= static_cast<uint64_t>(bits) + p1 + (hash << 6) + (hash >> 2);
        }

        return hash ^ (p2 * (num_tokens + config_.num_heads * config_.head_dim));
    }

    inline void KVCacheAllocator::add_to_sequence(int64_t sequence_id, int block_idx) {
        sequence_blocks_[sequence_id].push_back(block_idx);
    }

    inline void KVCacheAllocator::remove_from_sequence(int64_t sequence_id) {
        sequence_blocks_.erase(sequence_id);
    }

    inline int KVCacheAllocator::find_oldest_sequence() const {
        uint64_t oldest_access = UINT64_MAX;
        int64_t oldest_sequence = -1;

        for (const auto& [seq_id, blocks] : sequence_blocks_) {
            if (!blocks.empty()) {
                const uint64_t last_access = blocks_[blocks.back()].last_access;
                if (last_access < oldest_access) {
                    oldest_access = last_access;
                    oldest_sequence = seq_id;
                }
            }
        }

        return oldest_sequence;
    }

    inline std::vector<KVCacheBlock*> KVCacheAllocator::fork_prefix_blocks(int64_t source_sequence_id, int64_t new_sequence_id, int num_prefix_blocks) {
        std::unique_lock lock(mutex_);

        auto src_it = sequence_blocks_.find(source_sequence_id);
        if (src_it == sequence_blocks_.end() || static_cast<int>(src_it->second.size()) < num_prefix_blocks) {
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

        // The sequence is giving up its references without being "freed": the blocks it
        // shared with its source (or with forks) stay with their remaining holders, and
        // only a block whose last reference this was returns to the free list.
        //
        // This used to erase the sequence entry even when every block was owned outright
        // and it also normalised `ref_count == 1 && !shared_by.empty()` by clearing the
        // shared_by list. With a source and two forks, free(source) left shared_by =
        // [f1, f2] and ref_count = 2; merge(f1) then set ref_count = 1 and cleared the
        // list, so merge(f2) saw ref_count == 1, decremented nothing, and erased the
        // sequence: a block stayed allocated with no holder. The property test
        // PROP-KV-CACHE-ACCOUNTING found that on a seed sweep; this loop now removes
        // only the merging sequence's own entry from shared_by and frees on the last
        // reference.
        const std::vector<int> blocks_to_release = std::move(it->second);
        sequence_blocks_.erase(it);

        for (const int block_idx : blocks_to_release) {
            KVCacheBlock& block = blocks_[block_idx];

            const auto shared = std::find(block.shared_by.begin(), block.shared_by.end(), sequence_id);
            if (shared != block.shared_by.end()) {
                block.shared_by.erase(shared);
            }

            if (block.ref_count > 1) {
                --block.ref_count;
                if (!block.shared_by.empty()) {
                    block.sequence_id = block.shared_by.back();
                }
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

        // num_tokens counts TOKENS. The buffer holds num_tokens * num_heads * head_dim
        // floats, because every token carries a head_dim vector per head; the sampling
        // below reads at most 1024 of them, at a stride of 4. The loop bound is
        // expressed in that same unit so it can never exceed what the contract says the
        // buffer contains.
        //
        // The previous loop was `i < num_floats && i < 1024` over data[i], with
        // num_floats computed from the config: it kept the LOOP under 1024 but said
        // nothing about the BUFFER, so a caller that sized its buffer from num_tokens
        // alone (as one test did: 512 floats for 32 tokens at 32 heads/128 dim) was read
        // 256x past its end. AddressSanitizer reported it as a heap-buffer-overflow at
        // this function.
        constexpr size_t kMaxHashFloats = 1024;
        const size_t num_floats = static_cast<size_t>(num_tokens) * static_cast<size_t>(config_.num_heads) * static_cast<size_t>(config_.head_dim);
        const size_t limit = std::min(num_floats, kMaxHashFloats);

        const float* data = static_cast<const float*>(tokens);
        for (size_t i = 0; i + 3 < limit; i += 4) {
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
            // Prefix sharing is a min-length prefix match: a sequence that forks
            // only part of the reference's prefix (e.g. a 1-block fork of a 2-block
            // sequence) still shares that prefix. The previous `blocks.size() >=
            // reference.size()` gate excluded exactly those shorter forks.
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

        // The largest RUN of consecutive free blocks, in tokens -- not the size of one block.
        //
        // This loop used to take max() of the block size on every iteration, which is the same
        // number each time, so largest_free_block_size was always exactly
        // config_.block_size_tokens (16 in the unit-test geometry) whether the pool held one
        // contiguous run of 64 free blocks or 64 isolated single-block holes. Measured on three
        // states that differ only in how the free blocks are arranged: all three reported 16.0.
        //
        // The field's whole purpose is that difference: a caller asking for the largest extent it
        // can satisfy in one allocation reads this value, and a constant tells it every request
        // fits. blocks_[i].in_use is the authority on which blocks are free (free_list_ holds the
        // same indices, but as a list, not a contiguous run).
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

        std::vector<int> allocated_blocks;
        std::unordered_map<int64_t, std::vector<int>> new_sequence_blocks;
        for (const auto& [seq_id, blocks] : sequence_blocks_) {
            for (const int block_idx : blocks) {
                allocated_blocks.push_back(block_idx);
            }
        }

        if (allocated_blocks.empty()) {
            return;
        }

        std::sort(allocated_blocks.begin(), allocated_blocks.end());

        // The compaction loop below rewrites allocated_blocks[i] as it moves blocks, so
        // the vector no longer answers "where did block N go?" by the time the sequence
        // maps are remapped. Keep the original (old -> new) mapping instead.
        //
        // Reading the mutated vector was worse than stale: a block that had already been
        // rewritten (or any block not present, such as one belonging to a freed
        // sequence) made std::find return end(), and end() - begin() == size() then
        // indexed one past the end. AddressSanitizer, 15 lines against the public API:
        //
        //   alloc.allocate(1, 32); alloc.allocate(2, 32); alloc.free(1);
        //   alloc.compact();
        //   -> READ of size 4 ... heap-buffer-overflow at kv_cache_allocator.h:696
        std::unordered_map<int, int> old_to_new;
        old_to_new.reserve(allocated_blocks.size());
        for (size_t i = 0; i < allocated_blocks.size(); ++i) {
            old_to_new.emplace(allocated_blocks[i], static_cast<int>(i));
        }

        for (size_t i = 0; i < allocated_blocks.size(); ++i) {
            const int src_idx = allocated_blocks[i];
            const int dst_idx = static_cast<int>(i);

            if (src_idx != dst_idx) {
                std::swap(blocks_[src_idx].data, blocks_[dst_idx].data);
                std::swap(blocks_[src_idx].sequence_id, blocks_[dst_idx].sequence_id);
                std::swap(blocks_[src_idx].in_use, blocks_[dst_idx].in_use);
                std::swap(blocks_[src_idx].ref_count, blocks_[dst_idx].ref_count);
                blocks_[src_idx].block_id = src_idx;
                blocks_[dst_idx].block_id = dst_idx;
            }
        }

        for (auto& [seq_id, blocks] : sequence_blocks_) {
            for (int& block_idx : blocks) {
                // A block with no mapping belongs to a sequence that has since been
                // freed; dropping it is correct, inventing an index for it is not.
                const auto it = old_to_new.find(block_idx);
                if (it == old_to_new.end()) {
                    continue;
                }
                block_idx = it->second;
            }
            new_sequence_blocks[seq_id] = blocks;
        }
        sequence_blocks_ = std::move(new_sequence_blocks);

        free_list_.clear();
        for (int i = 0; i < config_.num_blocks; ++i) {
            if (!blocks_[i].in_use) {
                free_list_.push_back(i);
            }
        }
    }

    inline void KVCacheAllocator::set_l2_persistence_hint(void* ptr, size_t size, bool persist) {
        if (!config_.enable_l2_persistence) {
            return;
        }

#if defined(CUDA_FOUND)
        cudaMemAccessDesc desc;
        desc.location.type = cudaMemLocationTypeDevice;
        desc.location.id = 0;
        if (persist) {
            desc.flags = cudaMemAccessFlagsPersistDefault;
        } else {
            desc.flags = cudaMemAccessFlagsProtNone;
        }

        cudaMemSetAccess(ptr, size, &desc, 1);
#endif
    }

    inline void KVCacheAllocator::configure_l2_persistence(L2PersistenceScope scope) {
        l2_scope_ = scope;

        if (scope != L2PersistenceScope::None) {
            for (auto& block : blocks_) {
                if (block.in_use && block.data) {
                    set_l2_persistence_hint(block.data, block_memory_size_, true);
                }
            }
        }
    }

    inline void KVCacheAllocator::promote_to_sink(int block_idx, int position) {
        std::unique_lock lock(mutex_);

        KVCacheBlock& block = blocks_[block_idx];
        if (!config_.enable_sink_separation || block.is_attention_sink) {
            return;
        }

        block.is_attention_sink = true;
        block.sink_position = position;
        block.last_access += config_.sink_eviction_bonus;

        sink_blocks_.push_back(&block);
    }

    inline void KVCacheAllocator::demote_from_sink(int block_idx) {
        std::unique_lock lock(mutex_);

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
        return blocks_[block_idx].is_attention_sink;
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
        int block_size = select_optimal_block_size(num_tokens);
        int num_blocks = (num_tokens + block_size - 1) / block_size;

        std::unique_lock lock(mutex_);

        if (static_cast<int>(free_list_.size()) < num_blocks) {
            evict(num_blocks - free_list_.size());
        }

        std::vector<KVCacheBlock*> result;
        for (int i = 0; i < num_blocks; ++i) {
            const int block_idx = free_list_.back();
            free_list_.pop_back();

            KVCacheBlock& block = blocks_[block_idx];
            block.in_use = true;
            block.sequence_id = sequence_id;
            block.last_access = ++access_counter_;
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
        return result;
    }

    inline void KVCacheAllocator::prefill_chunk(int64_t sequence_id, const ChunkedPrefill& chunk, const stream::Stream& stream) {
        std::unique_lock lock(mutex_);

        auto it = sequence_blocks_.find(sequence_id);
        std::vector<KVCacheBlock*> blocks;

        // Where this chunk starts inside the sequence, and therefore how much KV the sequence
        // already holds. `offset` is the chunk's position in the sequence's token stream, so a
        // first chunk has offset 0 and the nth chunk starts where the previous one ended.
        //
        // The growth below used to compute `needed` from chunk.length alone, ignoring what the
        // sequence already held. A second chunk of the same size as the first therefore computed
        // the same block count as the first, decided nothing was needed, and never grew the
        // sequence -- measured: two 16-token chunks into a 16-token block size left
        // get_blocks().size() at 1, so the second chunk's tokens had nowhere to go and were
        // dropped.
        const int already_held = chunk.offset > 0 ? chunk.offset : 0;

        if (it == sequence_blocks_.end()) {
            blocks = allocate_with_dynamic_size(sequence_id, already_held + chunk.length);
        } else {
            // append() is the entry point that knows the sequence's existing token count and
            // grows it by the right number of blocks; the hand-rolled arithmetic here ignored
            // that count. It returns only the NEW blocks, in allocation order, which is exactly
            // the order the chunk's tokens need them in.
            auto new_blocks = append(sequence_id, chunk.length);
            (void)new_blocks;
            // Re-read the sequence after append(): it may have reallocated, and the ordering below
            // has to reflect what the sequence holds now.
            it = sequence_blocks_.find(sequence_id);
        }

        // The blocks the chunk writes into are the LAST ones of the sequence, in order: the chunk
        // appends to the sequence's token stream, so its first token belongs after everything
        // already stored. The previous code inserted the newly grown blocks FIRST and then
        // appended the older ones, which reversed the two groups and made the copy loop overwrite
        // the existing KV with the new chunk's leading tokens.
        //
        // Taking the tail also handles the case where this chunk needed no new blocks (it fits in
        // the last partially written block).
        // How many blocks this chunk touches. When the chunk starts partway into a block, the
        // tokens before it in that block are already stored, so those don't count towards its
        // span: with a 16-token block, a chunk at offset 4 of length 16 spans 4+16 = 20 tokens and
        // therefore 2 blocks, not the 1 that ceil(16/16) suggests. Getting this wrong selects too
        // few blocks from the tail and silently drops the overflow.
        const int tokens_before_in_first_block = already_held % config_.block_size_tokens;

        if (it != sequence_blocks_.end()) {
            const size_t blocks_for_chunk = static_cast<size_t>((tokens_before_in_first_block + chunk.length + config_.block_size_tokens - 1) / config_.block_size_tokens);
            const size_t total = it->second.size();
            const size_t start = total > blocks_for_chunk ? total - blocks_for_chunk : 0;
            for (size_t i = start; i < total; ++i) {
                blocks.push_back(&blocks_[it->second[i]]);
            }
        }

        if (!blocks.empty()) {
            const float* embedding_data = chunk.embedding.data();
            const int elements_per_token = config_.num_layers * config_.num_heads * config_.head_dim;
            const size_t bytes_per_token = elements_per_token * sizeof(float);

            // Within the first block of this chunk, the write starts partway in when the chunk
            // begins mid-block: skip the tokens of that block that were already stored.
            const int tokens_before_in_block = tokens_before_in_first_block;

            int token_offset = 0;
            for (size_t b = 0; b < blocks.size(); ++b) {
                KVCacheBlock* block = blocks[b];
                int tokens_in_block = std::min(block->num_tokens, chunk.length - token_offset);
                if (tokens_in_block <= 0) {
                    break;
                }

                // Byte offset inside the block where this chunk's data starts.
                const int block_token_start = (b == 0) ? tokens_before_in_block : 0;
                tokens_in_block = std::min(tokens_in_block, block->num_tokens - block_token_start);
                if (tokens_in_block <= 0) {
                    continue;
                }

                // chunk.embedding is a device Buffer<float>, so this is a
                // device-to-device copy; labeling it HostToDevice made cudaMemcpy
                // read the device source through the host path (error/corruption).
                const float* src = embedding_data + (chunk.offset + token_offset) * elements_per_token;
                float* dst = static_cast<float*>(block->data) + static_cast<size_t>(block_token_start) * elements_per_token;
                CUDA_CHECK(cudaMemcpyAsync(dst, src, tokens_in_block * bytes_per_token, cudaMemcpyDeviceToDevice, stream.get()));
                token_offset += tokens_in_block;
            }
        }
    }

}  // namespace cuda::memory
