#include "cuda/memory/streaming_cache_manager.h"
#include "cuda/device/error.h"
#include <algorithm>
#include <cmath>

namespace cuda::memory {

    namespace {

        /// Rejects negative block counts; zero is a legal no-op.
        void validate_block_count(int num_blocks, const char* fn) {
            if (num_blocks < 0) {
                throw std::invalid_argument(std::string(fn) + ": num_blocks must not be negative, got " + std::to_string(num_blocks));
            }
        }

        /// Validates prefetch and eviction policy settings at construction.
        void validate_streaming_config(const StreamingCacheConfig& config, const char* fn) {
            if (config.prefetch_ahead_blocks < 1) {
                throw std::invalid_argument(std::string(fn) + ": prefetch_ahead_blocks must be at least 1, got " + std::to_string(config.prefetch_ahead_blocks));
            }
            if (config.eviction_policy != 0 && config.eviction_policy != 1) {
                throw std::invalid_argument(std::string(fn) + ": eviction_policy must be 0 (LRU) or 1 (importance-weighted), got " + std::to_string(config.eviction_policy));
            }
            if (config.eviction_batch_size < 1) {
                throw std::invalid_argument(std::string(fn) + ": eviction_batch_size must be at least 1, got " + std::to_string(config.eviction_batch_size));
            }
        }

    }  // namespace

    // allocator must outlive this manager and must not be null.
    StreamingCacheManager::StreamingCacheManager(KVCacheAllocator* allocator, const StreamingCacheConfig& config)
        : allocator_(allocator),
          config_(config) {
        validate_streaming_config(config_, "StreamingCacheManager");

        if (allocator_ == nullptr) {
            throw std::invalid_argument("StreamingCacheManager: allocator must not be null");
        }
    }

    void StreamingCacheManager::prefetch_async(int64_t sequence_id, int num_tokens_ahead) {
        if (num_tokens_ahead < 0) {
            throw std::invalid_argument("StreamingCacheManager::prefetch_async: num_tokens_ahead must not be negative, got " + std::to_string(num_tokens_ahead));
        }
        if (!config_.enable_prefetch || num_tokens_ahead == 0) {
            return;
        }

        // +1 ensures at least one block is prefetched.
        const int prefetch_blocks = std::min(num_tokens_ahead / allocator_->get_block_size_tokens() + 1,
                                             config_.prefetch_ahead_blocks  // Cap at configured maximum
        );
        if (prefetch_blocks <= 0) {
            return;
        }

        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        PrefetchRequest request {.sequence_id = sequence_id, .num_tokens_ahead = prefetch_blocks * allocator_->get_block_size_tokens(), .completed = false};
        pending_prefetch_.push_back(request);
    }

    // Importance-weighted eviction frees lowest-importance sequences; falls back to LRU.
    void StreamingCacheManager::evict_importance_weighted(int num_blocks) {
        validate_block_count(num_blocks, "StreamingCacheManager::evict_importance_weighted");
        if (num_blocks == 0) {
            return;
        }

        if (!config_.enable_async_eviction || config_.eviction_policy != 1) {
            allocator_->evict(num_blocks);
            return;
        }

        // Rank sequences holding blocks by importance; unweighted sequences default to 1.0.
        struct Candidate {
            int64_t sequence_id;
            float importance;
        };
        std::vector<Candidate> candidates;
        for (const int64_t seq_id : allocator_->get_sequence_ids()) {
            candidates.push_back(Candidate {.sequence_id = seq_id, .importance = get_importance(seq_id)});
        }

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.importance < b.importance) {
                return true;
            }
            if (b.importance < a.importance) {
                return false;
            }
            return a.sequence_id < b.sequence_id;  // deterministic order for equal weights
        });

        const int free_blocks_before = allocator_->get_num_free_blocks();
        const auto freed_so_far = [&]() { return allocator_->get_num_free_blocks() - free_blocks_before; };
        const int batch = std::max(1, config_.eviction_batch_size);

        // Evict in batches from the lowest-importance sequences first, stopping at the deficit.
        while (freed_so_far() < num_blocks && !candidates.empty()) {
            bool progressed = false;
            for (const auto& candidate : candidates) {
                const int remaining = num_blocks - freed_so_far();
                if (remaining <= 0) {
                    break;
                }
                const int want = std::min(remaining, batch);
                const int freed = allocator_->evict_sequence_blocks(candidate.sequence_id, want);
                if (freed > 0) {
                    progressed = true;
                }
            }
            if (!progressed) {
                break;
            }
        }

        // Let the allocator's LRU free any remaining shortfall.
        const int freed = freed_so_far();
        if (freed < num_blocks) {
            allocator_->evict(num_blocks - freed);
        }
    }

    // True when async eviction is enabled and the free block ratio drops below 10%.
    bool StreamingCacheManager::should_evict_async() const {
        if (!config_.enable_async_eviction) {
            return false;
        }

        const int free_blocks = allocator_->get_num_free_blocks();
        const int total_blocks = allocator_->get_stats().total_blocks;
        const float free_ratio = total_blocks > 0 ? static_cast<float>(free_blocks) / total_blocks : 0.0f;

        return free_ratio < 0.1f;
    }

    // Higher importance means less likely to be evicted.
    void StreamingCacheManager::update_importance(int64_t sequence_id, float importance) {
        if (!std::isfinite(importance)) {
            throw std::invalid_argument("StreamingCacheManager::update_importance: importance must be finite");
        }
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        importance_weights_[sequence_id] = importance;
    }

    // Returns the default 1.0f for sequences without an explicit weight.
    float StreamingCacheManager::get_importance(int64_t sequence_id) const {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        auto it = importance_weights_.find(sequence_id);
        return it != importance_weights_.end() ? it->second : 1.0f;
    }

    // Execute pending prefetch requests and clear the queue.
    void StreamingCacheManager::sync_prefetch() {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);

        for (auto& request : pending_prefetch_) {
            if (!request.completed) {
                if (request.num_tokens_ahead > 0) {
                    allocator_->append(request.sequence_id, request.num_tokens_ahead);
                }
                request.completed = true;
            }
        }

        pending_prefetch_.clear();
    }

    size_t StreamingCacheManager::pending_prefetch_count() const {
        std::lock_guard<std::mutex> lock(prefetch_mutex_);
        return pending_prefetch_.size();
    }

}  // namespace cuda::memory
