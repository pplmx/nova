#pragma once

#include <utility>

#include "cuda/algo/flash_attention.h"
#include "cuda/memory/kv_cache_allocator.h"
#include "cuda/stream/stream.h"
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace cuda::inference {

    struct Sequence {
        int64_t id;
        int64_t created_at;
        int num_tokens;
        int max_tokens;
        std::vector<int> block_table;

        Sequence(int64_t sequence_id, int max_toks)
            : id(sequence_id),
              created_at(0),
              num_tokens(0),
              max_tokens(max_toks) {}
    };

    struct BlockManagerConfig {
        int max_model_len = 8192;
        int block_size = 16;
        int num_cpu_blocks = 2048;
        int num_gpu_blocks = 4096;
        bool enable_cuda_graph = true;

        memory::KVCacheAllocatorConfig kv_cache_config {
            .num_heads = 32, .head_dim = 128, .block_size_tokens = 16, .num_blocks = 4096, .num_layers = 32, .eviction_threshold_pct = 10, .enable_prefix_caching = true};

        algo::FlashAttentionConfig attention_config {
            .num_heads = 32, .num_kv_heads = 32, .head_dim = 128, .seq_len = 512, .batch_size = 1, .dropout_rate = 0.0f, .causal = true, .is_fp16 = false};
    };

    class BlockManager {
    public:
        explicit BlockManager(const BlockManagerConfig& config);
        ~BlockManager();

        BlockManager(const BlockManager&) = delete;
        BlockManager& operator=(const BlockManager&) = delete;
        BlockManager(BlockManager&&) = default;
        BlockManager& operator=(BlockManager&&) = default;

        Sequence* create_sequence(int64_t sequence_id, int max_tokens);
        void append_tokens(int64_t sequence_id, int num_tokens);

        /// Allocate any blocks missing from the sequence's table up to its max_tokens capacity.
        void allocate_remaining_blocks(int64_t sequence_id);

        Sequence* get_sequence(int64_t sequence_id);
        const Sequence* get_sequence(int64_t sequence_id) const;
        void free_sequence(int64_t sequence_id);

        /// Publish the listed sequences' block tables to the GPU and run self-attention.
        /// The runtime batch is sequence_ids.size(); query/output hold one
        /// [seq_len][num_heads][head_dim] slice per sequence. Only sequences with no stored KV
        /// tokens and num_heads == num_kv_heads are supported; GQA/MQA and stored KV throw
        /// because no K/V inputs or KV-cache block layout are wired into attention yet.
        /// Each sequence table must fit its slot (ceil(max_model_len / block_size) ints);
        /// building longer tables is allowed, but publishing one is rejected.
        /// @throws std::out_of_range if a table exceeds its slot or a slot index is past
        ///         num_cpu_blocks
        /// @throws std::runtime_error if a sequence is missing, has stored KV tokens, or the
        ///         attention config uses GQA/MQA
        void forward_batch(const std::vector<int64_t>& sequence_ids, const memory::Buffer<float>& query, memory::Buffer<float>& output, const stream::Stream& stream);

        void sync_block_tables(const stream::Stream& stream);
        void maybe_evict();
        int get_num_free_blocks() const;
        memory::KVCacheAllocator* get_kv_cache() const { return kv_cache_.get(); }

        std::vector<std::pair<int64_t, Sequence*>> get_active_sequences() const;

    private:
        void allocate_blocks_for_sequence(Sequence* seq, int num_blocks);
        void validate_block_index(int block_idx) const;
        void update_block_table_gpu(Sequence* seq, const stream::Stream& stream);
        /// Sync each live sequence's table/num_tokens with the allocator after eviction.
        void reconcile_live_sequences_locked();

        BlockManagerConfig config_;
        std::unordered_map<int64_t, std::unique_ptr<Sequence>> sequences_;
        std::unordered_map<int64_t, int> sequence_to_index_;
        // Block-table slots freed by free_sequence, reused by the next
        // create_sequence.
        std::vector<int> free_indices_;
        mutable std::shared_mutex sequence_mutex_;

        std::unique_ptr<memory::KVCacheAllocator> kv_cache_;
        std::unique_ptr<algo::FlashAttention> attention_;

        memory::Buffer<int> block_table_gpu_;
        int max_blocks_per_sequence_;
        int num_allocated_sequences_ = 0;
        std::vector<cudaEvent_t> pending_sync_events_;
        cudaEvent_t last_update_event_ = nullptr;
    };

}  // namespace cuda::inference
