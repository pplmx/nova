#include "cuda/production/priority_stream.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <utility>

namespace cuda::production {

    namespace {

        struct StreamPriorityRange {
            int highest;  // numerically smallest
            int lowest;   // numerically largest
        };

        StreamPriorityRange query_stream_priority_range() {
            int least_priority = PriorityStreamPool::MAX_PRIORITY;
            int greatest_priority = PriorityStreamPool::MIN_PRIORITY;
            if (cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) != cudaSuccess) {
                (void)cudaGetLastError();
                return {PriorityStreamPool::MIN_PRIORITY, PriorityStreamPool::MAX_PRIORITY};
            }
            if (greatest_priority > least_priority) {
                std::swap(greatest_priority, least_priority);
            }
            return {greatest_priority, least_priority};
        }

        int cuda_priority_for(StreamPriority priority, const StreamPriorityRange& range) {
            switch (priority) {
                case StreamPriority::High:
                    return range.highest;
                case StreamPriority::Low:
                    return range.lowest;
                case StreamPriority::Normal:
                default:
                    return std::clamp(0, range.highest, range.lowest);
            }
        }

    }  // namespace

    PriorityStreamPool::PriorityStreamPool(size_t pool_size)
        : pool_size_(pool_size) {
        low_priority_pool_ = create_streams(pool_size_, StreamPriority::Low);
        normal_priority_pool_ = create_streams(pool_size_, StreamPriority::Normal);
        high_priority_pool_ = create_streams(pool_size_, StreamPriority::High);
    }

    std::vector<PriorityStream> PriorityStreamPool::create_streams(size_t count, StreamPriority priority) {
        std::vector<PriorityStream> streams;
        streams.reserve(count);

        const StreamPriorityRange range = query_stream_priority_range();
        const int cuda_priority = cuda_priority_for(priority, range);

        for (size_t i = 0; i < count; ++i) {
            cudaStream_t stream = nullptr;

            cudaError_t err = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, cuda_priority);
            if (err == cudaSuccess && stream != nullptr) {
                streams.emplace_back(stream, priority);
            } else if (err != cudaSuccess) {
                // Do not leave a sticky driver error for the next caller; acquire()
                // still reports creation failures when the pool is empty.
                (void)cudaGetLastError();
            }
        }

        return streams;
    }

    PriorityStream PriorityStreamPool::acquire(StreamPriority priority) {
        std::lock_guard<std::mutex> lock(mutex_);

        auto& pool = (priority == StreamPriority::Low) ? low_priority_pool_ : (priority == StreamPriority::High) ? high_priority_pool_ : normal_priority_pool_;

        if (!pool.empty()) {
            auto stream = pool.back();
            pool.pop_back();
            return stream;
        }

        cudaStream_t new_stream = nullptr;
        const int cuda_priority = cuda_priority_for(priority, query_stream_priority_range());

        CUDA_CHECK(cudaStreamCreateWithPriority(&new_stream, cudaStreamNonBlocking, cuda_priority));

        return PriorityStream(new_stream, priority);
    }

    void PriorityStreamPool::release(PriorityStream stream) {
        if (!stream) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);

        auto& pool = (stream.priority() == StreamPriority::Low) ? low_priority_pool_ : (stream.priority() == StreamPriority::High) ? high_priority_pool_ : normal_priority_pool_;

        // Ignore a stream already in the pool to avoid double destroy on cleanup.
        for (const auto& existing : pool) {
            if (existing.get() == stream.get()) {
                return;
            }
        }

        if (pool.size() < pool_size_ * 2) {
            CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            pool.push_back(stream);
        } else {
            CUDA_CHECK(cudaStreamDestroy(stream.get()));
        }
    }

    size_t PriorityStreamPool::available_count(StreamPriority priority) const {
        std::lock_guard<std::mutex> lock(mutex_);

        const auto& pool = (priority == StreamPriority::Low) ? low_priority_pool_ : (priority == StreamPriority::High) ? high_priority_pool_ : normal_priority_pool_;

        return pool.size();
    }

    size_t PriorityStreamPool::total_available() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return low_priority_pool_.size() + normal_priority_pool_.size() + high_priority_pool_.size();
    }

    void PriorityStreamPool::cleanup() {
        std::vector<PriorityStream> streams;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            streams.reserve(low_priority_pool_.size() + normal_priority_pool_.size() + high_priority_pool_.size());
            streams.insert(streams.end(), low_priority_pool_.begin(), low_priority_pool_.end());
            streams.insert(streams.end(), normal_priority_pool_.begin(), normal_priority_pool_.end());
            streams.insert(streams.end(), high_priority_pool_.begin(), high_priority_pool_.end());
            // Drop ownership before destroying so a partial failure can never double-destroy
            // handles during a later cleanup or destructor call.
            low_priority_pool_.clear();
            normal_priority_pool_.clear();
            high_priority_pool_.clear();
        }

        cudaError_t first_error = cudaSuccess;
        for (const auto& stream : streams) {
            if (!stream) {
                continue;
            }
            const cudaError_t status = cudaStreamDestroy(stream.get());
            if (status != cudaSuccess) {
                if (first_error == cudaSuccess) {
                    first_error = status;
                }
                (void)cudaGetLastError();
            }
        }
        if (first_error != cudaSuccess) {
            throw device::CudaException(first_error, __FILE__, __LINE__);
        }
    }

}  // namespace cuda::production
