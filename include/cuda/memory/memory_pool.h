#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <limits>
#include <stdexcept>

#include "buffer.h"

namespace cuda::memory {

    class MemoryPool {
    public:
        struct Config {
            Config() = default;
            size_t block_size = 1 << 20;
            size_t max_blocks = 16;
            bool preallocate = true;
        };

        struct PoolMetrics {
            size_t hits = 0;
            size_t misses = 0;
            size_t fragmentation_bytes = 0;
            double fragmentation_percent = 0.0;
            size_t peak_allocated_bytes = 0;
            int num_active_streams = 0;
        };

        explicit MemoryPool();
        explicit MemoryPool(const Config& config);
        ~MemoryPool();

        MemoryPool(const MemoryPool&) = delete;
        MemoryPool& operator=(const MemoryPool&) = delete;

        MemoryPool(MemoryPool&& other) noexcept;
        MemoryPool& operator=(MemoryPool&& other) noexcept;

        void* allocate(size_t bytes, int stream_id = -1);
        /// Allocate storage aligned to @p alignment (a power of two); alignment padding is
        /// included in the block's occupied span and excluded from total_allocated().
        void* allocate_aligned(size_t bytes, size_t alignment, int stream_id = -1);
        void deallocate(void* ptr);

        /// Bytes currently handed out.
        size_t total_allocated() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return total_allocated_;
        }

        /// Bytes still available in preallocated blocks.
        size_t total_available() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return total_available_;
        }

        /// Size of the block list.
        size_t num_blocks() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return blocks_.size();
        }
        /// Number of live allocations.
        size_t num_allocations() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return allocation_map_.size();
        }

        PoolMetrics get_metrics() const;
        /// Reclaims unused block tails by releasing and reallocating each used block.
        ///
        /// @warning Does nothing while any allocation is live: reallocation invalidates every
        /// pointer returned by allocate() and allocation_map_.
        void defragment();

        /// Bytes currently handed out, grouped by the stream_id each allocation was made with.
        std::unordered_map<int, size_t> get_allocations_by_stream() const;

        /// Synchronise the default stream.
        void synchronize();

        void set_throw_on_failure(bool throw_on_failure);
        bool get_throw_on_failure() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return throw_on_failure_;
        }

        /// Release every block, throwing on cudaFree failure.
        void clear();

        /// Release every block without throwing; used by noexcept teardown paths.
        void release_noexcept() noexcept;

    private:
        struct Block {
            void* ptr = nullptr;
            size_t size = 0;
            size_t offset = 0;
            /// Largest offset reached since the last defragment(); survives offset rewinding.
            size_t high_water = 0;
            int stream_id = -1;
        };

        struct AllocationInfo {
            size_t block_idx;
            int stream_id;
            /// Bytes handed out by the matching allocate().
            size_t bytes;
        };

        Config config_;
        std::vector<Block> blocks_;
        std::unordered_map<void*, AllocationInfo> allocation_map_;
        mutable std::mutex mutex_;
        size_t total_allocated_ = 0;
        size_t total_available_ = 0;
        size_t peak_allocated_bytes_ = 0;
        size_t hits_ = 0;
        size_t misses_ = 0;
        bool throw_on_failure_ = true;

        Block* allocate_block();
        Block* find_block_for_size(size_t bytes, size_t alignment);
        void* allocate_aligned_impl(size_t bytes, size_t alignment, int stream_id);
        void recompute_available_locked();
    };

    class ScopedMemoryPool {
    public:
        ScopedMemoryPool() = default;
        explicit ScopedMemoryPool(const MemoryPool::Config& config)
            : pool_(config) {}

        ~ScopedMemoryPool() = default;

        ScopedMemoryPool(const ScopedMemoryPool&) = delete;
        ScopedMemoryPool& operator=(const ScopedMemoryPool&) = delete;

        ScopedMemoryPool(ScopedMemoryPool&& other) noexcept = default;
        ScopedMemoryPool& operator=(ScopedMemoryPool&& other) noexcept = default;

        void* allocate(size_t bytes) { return pool_.allocate(bytes); }

        void deallocate(void* ptr) { pool_.deallocate(ptr); }

        template <typename T>
        T* allocate(size_t count) {
            if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
                throw std::length_error("ScopedMemoryPool::allocate: element count overflows byte size");
            }
            return static_cast<T*>(pool_.allocate_aligned(count * sizeof(T), alignof(T)));
        }

        template <typename T>
        void deallocate(T* ptr) {
            pool_.deallocate(ptr);
        }

        MemoryPool& get() { return pool_; }
        const MemoryPool& get() const { return pool_; }

    private:
        MemoryPool pool_;
    };

}  // namespace cuda::memory
