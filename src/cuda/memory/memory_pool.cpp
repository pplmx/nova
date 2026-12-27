#include "cuda/memory/memory_pool.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "cuda/device/error.h"

namespace cuda::memory {

    MemoryPool::MemoryPool()
        : MemoryPool(Config()) {}

    MemoryPool::MemoryPool(const Config& config)
        : config_(config) {
        if (config_.preallocate) {
            // Preallocation is setup, not request misses; free partial blocks if an allocation fails.
            try {
                for (size_t i = 0; i < config_.max_blocks; ++i) {
                    (void)allocate_block();
                }
            } catch (...) {
                for (auto& block : blocks_) {
                    if (block.ptr != nullptr) {
                        (void)cudaFree(block.ptr);
                        block.ptr = nullptr;
                    }
                }
                blocks_.clear();
                throw;
            }
        }
    }

    MemoryPool::~MemoryPool() {
        release_noexcept();
    }

    MemoryPool::MemoryPool(MemoryPool&& other) noexcept
        : config_(other.config_),
          blocks_(std::move(other.blocks_)),
          allocation_map_(std::move(other.allocation_map_)),
          total_allocated_(other.total_allocated_),
          total_available_(other.total_available_),
          // Counters and failure policy move with the blocks.
          peak_allocated_bytes_(other.peak_allocated_bytes_),
          hits_(other.hits_),
          misses_(other.misses_),
          throw_on_failure_(other.throw_on_failure_) {
        other.blocks_.clear();
        other.allocation_map_.clear();
        other.total_allocated_ = 0;
        other.total_available_ = 0;
        other.peak_allocated_bytes_ = 0;
        other.hits_ = 0;
        other.misses_ = 0;
    }

    MemoryPool& MemoryPool::operator=(MemoryPool&& other) noexcept {
        if (this != &other) {
            release_noexcept();
            config_ = other.config_;
            blocks_ = std::move(other.blocks_);
            allocation_map_ = std::move(other.allocation_map_);
            total_allocated_ = other.total_allocated_;
            total_available_ = other.total_available_;
            peak_allocated_bytes_ = other.peak_allocated_bytes_;
            hits_ = other.hits_;
            misses_ = other.misses_;
            throw_on_failure_ = other.throw_on_failure_;
            other.blocks_.clear();
            other.allocation_map_.clear();
            other.total_allocated_ = 0;
            other.total_available_ = 0;
            other.peak_allocated_bytes_ = 0;
            other.hits_ = 0;
            other.misses_ = 0;
        }
        return *this;
    }

    MemoryPool::Block* MemoryPool::allocate_block() {
        if (blocks_.size() >= config_.max_blocks) {
            return nullptr;
        }

        void* ptr = nullptr;
        const cudaError_t alloc_status = cudaMalloc(&ptr, config_.block_size);
        if (alloc_status != cudaSuccess) {
            (void)cudaGetLastError();
            if (throw_on_failure_) {
                throw ::cuda::device::CudaException(alloc_status, __FILE__, __LINE__);
            }
            return nullptr;
        }

        Block block;
        block.ptr = ptr;
        block.size = config_.block_size;
        block.offset = 0;
        block.high_water = 0;

        // Free the new block if push_back throws.
        try {
            blocks_.push_back(block);
        } catch (...) {
            (void)cudaFree(ptr);
            throw;
        }
        total_available_ += config_.block_size;

        return &blocks_.back();
    }

    void MemoryPool::recompute_available_locked() {
        total_available_ = 0;
        for (const auto& block : blocks_) {
            if (block.ptr && block.offset <= block.size) {
                total_available_ += block.size - block.offset;
            }
        }
    }

    MemoryPool::Block* MemoryPool::find_block_for_size(size_t bytes, size_t alignment) {
        const auto aligned_offset = [bytes](const Block& block, size_t offset, size_t align, size_t* out_offset) -> bool {
            if (!block.ptr || offset > block.size) {
                return false;
            }
            const uintptr_t address = reinterpret_cast<uintptr_t>(static_cast<char*>(block.ptr) + offset);
            const uintptr_t mask = static_cast<uintptr_t>(align - 1);
            const uintptr_t aligned = (address + mask) & ~mask;
            if (aligned < address) {
                return false;
            }
            const size_t padding = static_cast<size_t>(aligned - address);
            if (padding > block.size - offset || bytes > block.size - offset - padding) {
                return false;
            }
            *out_offset = offset + padding;
            return true;
        };

        for (auto& block : blocks_) {
            size_t offset = 0;
            if (aligned_offset(block, block.offset, alignment, &offset)) {
                return &block;
            }
        }

        // A block shrunk by defragment() can be restored to the configured size while it has
        // no live allocations, so later larger requests still fit without a new block.
        for (auto& block : blocks_) {
            if (!block.ptr || block.offset != 0 || block.size >= config_.block_size || bytes > config_.block_size) {
                continue;
            }
            void* new_ptr = nullptr;
            const cudaError_t alloc_status = cudaMalloc(&new_ptr, config_.block_size);
            if (alloc_status != cudaSuccess) {
                (void)cudaGetLastError();
                if (throw_on_failure_) {
                    throw ::cuda::device::CudaException(alloc_status, __FILE__, __LINE__);
                }
                continue;
            }
            const cudaError_t free_status = cudaFree(block.ptr);
            if (free_status != cudaSuccess) {
                (void)cudaFree(new_ptr);
                (void)cudaGetLastError();
                if (throw_on_failure_) {
                    throw ::cuda::device::CudaException(free_status, __FILE__, __LINE__);
                }
                continue;
            }
            block.ptr = new_ptr;
            block.size = config_.block_size;
            recompute_available_locked();
            size_t offset = 0;
            if (aligned_offset(block, 0, alignment, &offset)) {
                return &block;
            }
        }
        return nullptr;
    }

    void* MemoryPool::allocate(size_t bytes, int stream_id) {
        return allocate_aligned_impl(bytes, 1, stream_id);
    }

    void* MemoryPool::allocate_aligned(size_t bytes, size_t alignment, int stream_id) {
        return allocate_aligned_impl(bytes, alignment, stream_id);
    }

    void* MemoryPool::allocate_aligned_impl(size_t bytes, size_t alignment, int stream_id) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (bytes == 0) {
            return nullptr;
        }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::invalid_argument("MemoryPool::allocate_aligned: alignment must be a non-zero power of two");
        }
        if (alignment > config_.block_size) {
            throw std::invalid_argument("MemoryPool: alignment " + std::to_string(alignment) + " exceeds block size " + std::to_string(config_.block_size));
        }

        // Check size before allocate_block() updates total_available_.
        if (bytes > config_.block_size) {
            if (!throw_on_failure_) {
                return nullptr;
            }
            throw std::runtime_error("MemoryPool: request of " + std::to_string(bytes) + " bytes exceeds the block size of " + std::to_string(config_.block_size) + " bytes");
        }

        Block* block = find_block_for_size(bytes, alignment);

        if (block) {
            ++hits_;
        } else {
            ++misses_;
            block = allocate_block();
            if (!block) {
                if (!throw_on_failure_) {
                    return nullptr;
                }
                throw std::runtime_error("MemoryPool: failed to allocate block");
            }
            // A freshly cudaMalloc'd block has sufficient base alignment for normal typed
            // requests; check the requested span anyway so a huge alignment cannot overrun.
            const uintptr_t address = reinterpret_cast<uintptr_t>(block->ptr);
            const uintptr_t mask = static_cast<uintptr_t>(alignment - 1);
            const uintptr_t aligned = (address + mask) & ~mask;
            if (aligned < address || static_cast<size_t>(aligned - address) > block->size || bytes > block->size - static_cast<size_t>(aligned - address)) {
                throw std::runtime_error("MemoryPool: newly allocated block cannot satisfy the requested alignment");
            }
        }

        const uintptr_t address = reinterpret_cast<uintptr_t>(static_cast<char*>(block->ptr) + block->offset);
        const uintptr_t mask = static_cast<uintptr_t>(alignment - 1);
        const uintptr_t aligned = (address + mask) & ~mask;
        const size_t offset = block->offset + static_cast<size_t>(aligned - address);
        void* result = static_cast<char*>(block->ptr) + offset;
        const size_t previous_offset = block->offset;
        try {
            allocation_map_[result] = {static_cast<size_t>(block - blocks_.data()), stream_id, bytes};
        } catch (...) {
            block->offset = previous_offset;
            throw;
        }
        block->offset = offset + bytes;
        block->high_water = std::max(block->high_water, block->offset);
        block->stream_id = stream_id;
        total_allocated_ += bytes;
        recompute_available_locked();

        peak_allocated_bytes_ = std::max(peak_allocated_bytes_, total_allocated_);

        return result;
    }

    void MemoryPool::deallocate(void* ptr) {
        if (!ptr) {
            return;
        }

        std::lock_guard<std::mutex> lock(mutex_);

        auto it = allocation_map_.find(ptr);
        if (it == allocation_map_.end()) {
            return;
        }

        size_t block_idx = it->second.block_idx;
        if (block_idx >= blocks_.size()) {
            return;
        }

        Block& block = blocks_[block_idx];

        const size_t released = it->second.bytes;

        if (ptr >= block.ptr && ptr < static_cast<char*>(block.ptr) + block.size) {
            if (total_allocated_ >= released) {
                total_allocated_ -= released;
            } else {
                total_allocated_ = 0;
            }

            allocation_map_.erase(it);

            // Rewind the bump offset only when no live allocations remain in this block.
            // Freeing an interior allocation leaves an unreclaimable hole below offset;
            // total_available_ is derived from block tails, not incremented by released.
            size_t live_in_block = 0;
            for (const auto& entry : allocation_map_) {
                if (entry.second.block_idx == block_idx) {
                    ++live_in_block;
                }
            }
            if (live_in_block == 0) {
                block.offset = 0;
                block.stream_id = -1;
            }
            recompute_available_locked();
        } else {
            allocation_map_.erase(it);
        }
    }

    void MemoryPool::clear() {
        std::lock_guard<std::mutex> lock(mutex_);

        // Walk every block before throwing the first free failure.
        cudaError_t first_error = cudaSuccess;
        for (auto& block : blocks_) {
            if (block.ptr) {
                const cudaError_t status = cudaFree(block.ptr);
                if (status != cudaSuccess && first_error == cudaSuccess) {
                    first_error = status;
                }
            }
        }

        blocks_.clear();
        allocation_map_.clear();
        total_allocated_ = 0;
        total_available_ = 0;
        hits_ = 0;
        misses_ = 0;

        if (first_error != cudaSuccess) {
            throw ::cuda::device::CudaException(first_error, __FILE__, __LINE__);
        }
    }

    void MemoryPool::release_noexcept() noexcept {
        std::lock_guard<std::mutex> lock(mutex_);

        for (auto& block : blocks_) {
            if (block.ptr) {
                // Not CUDA_CHECK: a destroyed context returns invalid argument and throwing would terminate.
                (void)cudaFree(block.ptr);
            }
        }

        blocks_.clear();
        allocation_map_.clear();
        total_allocated_ = 0;
        total_available_ = 0;
        hits_ = 0;
        misses_ = 0;
    }

    MemoryPool::PoolMetrics MemoryPool::get_metrics() const {
        // Uses mutex_ because this walks blocks_, which allocate_block() grows under mutex_.
        std::lock_guard<std::mutex> lock(mutex_);

        PoolMetrics metrics;
        metrics.hits = hits_;
        metrics.misses = misses_;
        metrics.peak_allocated_bytes = peak_allocated_bytes_;

        std::unordered_set<int> active_streams;
        std::vector<size_t> live_bytes(blocks_.size(), 0);
        size_t total_block_space = 0;
        size_t total_fragmentation = 0;
        for (const auto& block : blocks_) {
            if (block.ptr) {
                total_block_space += block.size;
            }
        }

        for (const auto& [ptr, info] : allocation_map_) {
            (void)ptr;
            if (info.block_idx < blocks_.size()) {
                live_bytes[info.block_idx] += info.bytes;
            }
            if (info.stream_id >= 0) {
                active_streams.insert(info.stream_id);
            }
        }
        metrics.num_active_streams = static_cast<int>(active_streams.size());

        for (size_t i = 0; i < blocks_.size(); ++i) {
            const auto& block = blocks_[i];
            if (!block.ptr) {
                continue;
            }
            // Space below the bump pointer that is not live is unreclaimable until the
            // block is fully empty; the tail above offset is still available.
            if (block.offset > live_bytes[i]) {
                total_fragmentation += block.offset - live_bytes[i];
            }
        }
        metrics.fragmentation_bytes = total_fragmentation;
        if (total_block_space > 0) {
            metrics.fragmentation_percent = static_cast<double>(total_fragmentation) / static_cast<double>(total_block_space) * 100.0;
        }

        return metrics;
    }

    void MemoryPool::defragment() {
        std::lock_guard<std::mutex> lock(mutex_);

        // Defragmentation moves blocks, so it is only allowed when no allocations are live.
        if (!allocation_map_.empty()) {
            return;
        }

        // Shrink each used block to its high-water mark.
        for (auto& block : blocks_) {
            if (!block.ptr || block.high_water == 0) {
                continue;
            }
            if (block.high_water < block.size) {
                const size_t used_size = block.high_water;
                void* new_ptr = nullptr;
                CUDA_CHECK(cudaMalloc(&new_ptr, used_size));
                const cudaError_t copy_status = cudaMemcpy(new_ptr, block.ptr, used_size, cudaMemcpyDeviceToDevice);
                if (copy_status != cudaSuccess) {
                    (void)cudaFree(new_ptr);
                    CUDA_CHECK(copy_status);
                }
                const cudaError_t free_status = cudaFree(block.ptr);
                if (free_status != cudaSuccess) {
                    (void)cudaFree(new_ptr);
                    CUDA_CHECK(free_status);
                }
                block.ptr = new_ptr;
                block.size = used_size;
            }
            block.offset = 0;
            block.high_water = 0;
        }

        total_available_ = 0;
        for (const auto& block : blocks_) {
            if (block.ptr) {
                total_available_ += (block.size - block.offset);
            }
        }
    }

    std::unordered_map<int, size_t> MemoryPool::get_allocations_by_stream() const {
        std::lock_guard<std::mutex> lock(mutex_);

        std::unordered_map<int, size_t> result;
        for (const auto& [ptr, info] : allocation_map_) {
            (void)ptr;
            // Match get_metrics(): the default stream id (-1) is not counted as an active stream.
            if (info.stream_id < 0 || info.block_idx >= blocks_.size()) {
                continue;
            }
            result[info.stream_id] += info.bytes;
        }
        return result;
    }

    void MemoryPool::synchronize() {
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }

    void MemoryPool::set_throw_on_failure(bool throw_on_failure) {
        std::lock_guard<std::mutex> lock(mutex_);
        throw_on_failure_ = throw_on_failure;
    }

}  // namespace cuda::memory
