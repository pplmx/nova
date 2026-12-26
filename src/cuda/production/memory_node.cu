#include "cuda/production/memory_node.h"
#include <algorithm>

namespace cuda::production {

    MemoryNode GraphMemoryManager::add_device_allocation(cudaGraph_t cuda_graph, size_t size) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, size));

        // Anchor the allocation with a no-op node; graph memcpy nodes cannot source host memory.
        // Free the buffer if adding the node or recording the allocation throws.
        cudaGraphNode_t node {};
        const size_t old_size = allocations_.size();
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({ptr, size, MemoryType::Device, nullptr});
        } catch (...) {
            allocations_.resize(old_size);
            (void)cudaFree(ptr);
            ++released_count_;
            throw;
        }
        total_allocated_ += size;

        return MemoryNode(node, MemoryType::Device, ptr, size);
    }

    MemoryNode GraphMemoryManager::add_host_allocation(cudaGraph_t cuda_graph, size_t size) {
        void* host_ptr = nullptr;
        CUDA_CHECK(cudaMallocHost(&host_ptr, size));

        void* device_ptr = nullptr;
        try {
            CUDA_CHECK(cudaMalloc(&device_ptr, size));
        } catch (...) {
            (void)cudaFreeHost(host_ptr);
            ++released_count_;
            throw;
        }

        // Free both buffers if the graph node or either push_back throws.
        cudaGraphNode_t node {};
        const size_t old_size = allocations_.size();
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({host_ptr, size, MemoryType::HostPinned, device_ptr});
            allocations_.push_back({device_ptr, size, MemoryType::Device, host_ptr});
        } catch (...) {
            allocations_.resize(old_size);
            (void)cudaFreeHost(host_ptr);
            (void)cudaFree(device_ptr);
            released_count_ += 2;
            throw;
        }
        total_allocated_ += size * 2;

        return MemoryNode(node, MemoryType::HostPinned, host_ptr, size);
    }

    MemoryNode GraphMemoryManager::add_managed_allocation(cudaGraph_t cuda_graph, size_t size) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocManaged(&ptr, size));

        cudaGraphNode_t node {};
        const size_t old_size = allocations_.size();
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({ptr, size, MemoryType::Managed, nullptr});
        } catch (...) {
            allocations_.resize(old_size);
            (void)cudaFree(ptr);
            ++released_count_;
            throw;
        }
        total_allocated_ += size;

        return MemoryNode(node, MemoryType::Managed, ptr, size);
    }

    void GraphMemoryManager::release_allocation(void* ptr, MemoryType fallback_type) {
        const auto it = std::find_if(allocations_.begin(), allocations_.end(), [ptr](const Allocation& a) { return a.ptr == ptr; });
        if (it == allocations_.end()) {
            switch (fallback_type) {
                case MemoryType::HostPinned:
                    CUDA_CHECK(cudaFreeHost(ptr));
                    break;
                case MemoryType::Device:
                case MemoryType::Managed:
                    CUDA_CHECK(cudaFree(ptr));
                    break;
            }
            return;
        }

        const Allocation target = *it;
        const Allocation* peer = nullptr;
        if (target.peer != nullptr) {
            const auto peer_it = std::find_if(allocations_.begin(), allocations_.end(), [&](const Allocation& a) { return a.ptr == target.peer; });
            if (peer_it != allocations_.end()) {
                peer = &*peer_it;
            }
        }

        auto free_one = [&](const Allocation& alloc) -> cudaError_t {
            if (alloc.type == MemoryType::HostPinned) {
                return cudaFreeHost(alloc.ptr);
            }
            return cudaFree(alloc.ptr);
        };

        cudaError_t error = free_one(target);
        const bool target_freed = (error == cudaSuccess);
        if (target_freed) {
            total_allocated_ -= target.size;
            ++released_count_;
        }
        const bool has_peer = peer != nullptr;
        const void* peer_address = has_peer ? peer->ptr : nullptr;
        bool peer_freed = false;
        if (has_peer) {
            const Allocation peer_copy = *peer;
            const cudaError_t peer_error = free_one(peer_copy);
            peer_freed = (peer_error == cudaSuccess);
            if (peer_freed) {
                total_allocated_ -= peer_copy.size;
                ++released_count_;
            } else if (error == cudaSuccess) {
                error = peer_error;
            }
        }

        // Keep entries whose free failed so accounting stays accurate and cleanup()
        // can retry them; only erase allocations that were actually released.
        allocations_.erase(
            std::remove_if(
                allocations_.begin(), allocations_.end(), [&](const Allocation& a) { return (target_freed && a.ptr == target.ptr) || (peer_freed && a.ptr == peer_address); }),
            allocations_.end());

        if (error != cudaSuccess) {
            throw ::cuda::device::CudaException(error, __FILE__, __LINE__);
        }
    }

    void GraphMemoryManager::free_device(void* ptr) {
        release_allocation(ptr, MemoryType::Device);
    }

    void GraphMemoryManager::free_host(void* ptr) {
        release_allocation(ptr, MemoryType::HostPinned);
    }

    void GraphMemoryManager::free_managed(void* ptr) {
        release_allocation(ptr, MemoryType::Managed);
    }

    void GraphMemoryManager::cleanup() noexcept {
        for (const auto& alloc : allocations_) {
            if (alloc.type == MemoryType::HostPinned) {
                (void)cudaFreeHost(alloc.ptr);
            } else {
                (void)cudaFree(alloc.ptr);
            }
            ++released_count_;
        }
        allocations_.clear();
        total_allocated_ = 0;
    }

}  // namespace cuda::production
