#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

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
        void deallocate(void* ptr, size_t bytes);

        /// Bytes currently handed out. Reads total_allocated_, which allocate() and deallocate()
        /// update under mutex_, so this takes the same lock: an unsynchronised read of a non-atomic
        /// size_t against a concurrent write is a data race, and this class already locks in
        /// num_allocations() for exactly that reason.
        size_t total_allocated() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return total_allocated_;
        }

        /// Bytes still available in preallocated blocks. Same locking rationale as above.
        size_t total_available() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return total_available_;
        }

        /// Size of the block list. blocks_ is grown by allocate_block() under mutex_.
        size_t num_blocks() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return blocks_.size();
        }
        /// Number of live allocations.
        ///
        /// allocation_map_ is written by allocate() and deallocate() under mutex_; reading
        /// its size from outside that lock races with them. get_metrics() in this class
        /// already takes a lock for the fields it reports, so this accessor was the
        /// inconsistent one.
        size_t num_allocations() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return allocation_map_.size();
        }

        PoolMetrics get_metrics() const;
        /// Releases and reallocates each used block, shrinking it to the bytes in use.
        ///
        /// @warning Does nothing while any allocation is live, and cannot be made to: the body frees
        /// each used block and allocates a replacement, which moves the memory every pointer returned
        /// by allocate() refers to. allocation_map_ keeps the old addresses, so deallocate() would
        /// stop finding them too. Measured before the guard: defragment() moved a block holding 1000
        /// used bytes, cudaMemcpy from the caller's pointer returned cudaErrorInvalidValue, and
        /// because Block::size was left at the old block_size the pool then advertised 4096 free bytes
        /// in a 1000-byte block and served allocate(3000) out of memory that did not exist.
        ///
        /// Call it when the pool holds no live allocations -- between phases, or after releasing
        /// everything -- and it reclaims the unused tail of each block.
        void defragment();

        /// Bytes currently handed out, grouped by the stream_id each allocation was made with.
        std::unordered_map<int, size_t> get_allocations_by_stream() const;

        /**
         * @brief Synchronise the device
         *
         * @warning The @p stream_id argument has no effect, and cannot have one: the pool records a
         * caller-supplied integer per allocation (see get_allocations_by_stream()) but never holds
         * the cudaStream_t it names, so there is nothing to synchronise. The body has always
         * ignored it and synchronised stream 0.
         *
         * Kept rather than changed because the parameter is part of the signature callers compile
         * against, and because widening it to take a cudaStream_t is a design decision rather than
         * a fix. What it does NOT do is synchronise "the stream you allocated on" -- do not read it
         * that way. Pass the real stream to cudaStreamSynchronize instead.
         */
        void synchronize_stream(int stream_id);

        void set_throw_on_failure(bool throw_on_failure);
        bool get_throw_on_failure() const { return throw_on_failure_; }

        /**
         * @brief Release every block, reporting failures through a CUDA exception
         *
         * Safe to call from ordinary code, where a failed cudaFree is worth surfacing.
         */
        void clear();

        /**
         * @brief Release every block without throwing
         *
         * The destructor and the move assignment operator are the callers: both are noexcept, so an
         * exception escaping them calls std::terminate. clear() throws on a cudaFree error, which
         * is reachable -- measured, a cudaFree of a block allocated before cudaDeviceReset() returns
         * "invalid argument". Freeing during teardown must not be able to kill the process, so the
         * error is dropped here. The blocks are released either way; a cudaFree that fails leaves
         * memory owned by a context that is already gone.
         */
        void release_noexcept() noexcept;

    private:
        struct Block {
            void* ptr = nullptr;
            size_t size = 0;
            size_t offset = 0;
            /// Largest offset this block has reached since the last defragment(). deallocate()
            /// rewinds offset to zero when the block empties, so offset alone cannot tell
            /// defragment() how much of the block was ever used.
            size_t high_water = 0;
            int stream_id = -1;
        };

        struct AllocationInfo {
            size_t block_idx;
            int stream_id;
            /// Bytes handed out by the matching allocate(). Recorded so deallocate() does not
            /// have to trust the size the caller passes back: the pool frees by subtracting
            /// from the block's bump offset, and an overstated size underflows that offset
            /// into a huge value that later reads as free space.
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
        void free_block(Block& block);
        Block* find_block_for_size(size_t bytes);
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

        void deallocate(void* ptr, size_t bytes) { pool_.deallocate(ptr, bytes); }

        template <typename T>
        T* allocate(size_t count) {
            return static_cast<T*>(pool_.allocate(count * sizeof(T)));
        }

        template <typename T>
        void deallocate(T* ptr, size_t count) {
            pool_.deallocate(ptr, count * sizeof(T));
        }

        MemoryPool& get() { return pool_; }
        const MemoryPool& get() const { return pool_; }

    private:
        MemoryPool pool_;
    };

}  // namespace cuda::memory
