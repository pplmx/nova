#pragma once

#include <utility>

/**
 * @file stream_manager.h
 * @brief Stream lifecycle management with priority configuration
 */

#include <algorithm>
#include <cuda_runtime.h>

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "cuda/stream/stream.h"

namespace cuda::async {

    struct StreamConfig {
        unsigned int priority = 0;
        unsigned int flags = cudaStreamNonBlocking;
    };

    struct PriorityRange {
        int min_priority;
        int max_priority;
    };

    /// Bounds ordered for std::clamp: min_priority is the lowest number (highest priority).
    inline PriorityRange get_stream_priority_range() {
        int least_priority = 0;
        int greatest_priority = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));

        PriorityRange range;
        // cudaDeviceGetStreamPriorityRange returns greatest priority second.
        range.min_priority = greatest_priority;
        range.max_priority = least_priority;
        return range;
    }

    class StreamManager {
    public:
        StreamManager() = default;

        /// Drop every cached stream, destroying handles; call while the CUDA context is alive.
        void release() {
            std::lock_guard<std::mutex> lock(mutex_);
            streams_.clear();
            priority_to_index_.clear();
        }

        /// Drop cached handles without destroying streams: the CUDA context may already be gone.
        ~StreamManager() {
            for (auto& stream : streams_) {
                (void)stream.release();
            }
            streams_.clear();
            priority_to_index_.clear();
        }

        StreamManager(const StreamManager&) = delete;
        StreamManager& operator=(const StreamManager&) = delete;
        StreamManager(StreamManager&&) = delete;
        StreamManager& operator=(StreamManager&&) = delete;

        cudaStream_t get_stream(int requested_priority = 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto range = get_stream_priority_range();
            const int clamped_priority = std::clamp(requested_priority, range.min_priority, range.max_priority);

            auto it = priority_to_index_.find(clamped_priority);
            if (it != priority_to_index_.end()) {
                return streams_[it->second]->get();
            }

            auto stream = std::make_unique<cuda::stream::Stream>(clamped_priority, cudaStreamNonBlocking);
            cudaStream_t handle = stream->get();

            // Publish the map entry only after the vector push succeeds, so a throwing
            // push_back cannot leave an index that does not exist in streams_.
            const size_t index = streams_.size();
            streams_.push_back(std::move(stream));
            priority_to_index_[clamped_priority] = index;

            return handle;
        }

        /// Pre-create up to num_streams streams spread over the priority range,
        /// capped so no requested priority exceeds max_priority (clamped to range).
        void initialize(int num_streams, int max_priority = 0) {
            if (num_streams <= 0) {
                return;
            }
            auto range = get_stream_priority_range();
            const int capped_max = std::clamp(max_priority, range.min_priority, range.max_priority);
            const int64_t range_size = static_cast<int64_t>(capped_max) - range.min_priority + 1;

            for (int i = 0; i < num_streams; ++i) {
                const int offset = static_cast<int>((range_size * i) / num_streams);
                const int priority = range.min_priority + offset;
                get_stream(priority);
            }
        }

        void synchronize_all() {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& stream : streams_) {
                stream->synchronize();
            }
        }

        std::vector<bool> query_all() const {
            std::lock_guard<std::mutex> lock(mutex_);
            std::vector<bool> results;
            results.reserve(streams_.size());
            for (const auto& stream : streams_) {
                results.push_back(stream->query());
            }
            return results;
        }

        cudaStream_t get_high_priority_stream() {
            auto range = get_stream_priority_range();
            return get_stream(range.min_priority);
        }

        cudaStream_t get_low_priority_stream() {
            auto range = get_stream_priority_range();
            return get_stream(range.max_priority);
        }

        size_t num_streams() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return streams_.size();
        }

    private:
        mutable std::mutex mutex_;
        std::vector<std::unique_ptr<cuda::stream::Stream>> streams_;
        std::unordered_map<int, size_t> priority_to_index_;
    };

    inline StreamManager& global_stream_manager() {
        static StreamManager manager;
        return manager;
    }

}  // namespace cuda::async
