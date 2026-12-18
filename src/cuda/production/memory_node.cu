#include "cuda/production/memory_node.h"
#include <algorithm>

namespace cuda::production {

    MemoryNode GraphMemoryManager::add_device_allocation(cudaGraph_t cuda_graph, size_t size) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, size));

        // Anchor the allocation with a no-op node; graph memcpy nodes cannot source host memory.
        // Free the buffer if adding the node or recording the allocation throws.
        cudaGraphNode_t node {};
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({ptr, size, MemoryType::Device});
        } catch (...) {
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
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({host_ptr, size, MemoryType::HostPinned});
            allocations_.push_back({device_ptr, size, MemoryType::Device});
        } catch (...) {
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
        try {
            CUDA_CHECK(cudaGraphAddEmptyNode(&node, cuda_graph, nullptr, 0));
            allocations_.push_back({ptr, size, MemoryType::Managed});
        } catch (...) {
            (void)cudaFree(ptr);
            ++released_count_;
            throw;
        }
        total_allocated_ += size;

        return MemoryNode(node, MemoryType::Managed, ptr, size);
    }

    void GraphMemoryManager::free_device(void* ptr) {
        CUDA_CHECK(cudaFree(ptr));
        allocations_.erase(std::remove_if(allocations_.begin(), allocations_.end(), [ptr](const Allocation& a) { return a.ptr == ptr; }), allocations_.end());
    }

    void GraphMemoryManager::free_host(void* ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
        allocations_.erase(std::remove_if(allocations_.begin(), allocations_.end(), [ptr](const Allocation& a) { return a.ptr == ptr; }), allocations_.end());
    }

    void GraphMemoryManager::free_managed(void* ptr) {
        CUDA_CHECK(cudaFree(ptr));
        allocations_.erase(std::remove_if(allocations_.begin(), allocations_.end(), [ptr](const Allocation& a) { return a.ptr == ptr; }), allocations_.end());
    }

    void GraphMemoryManager::cleanup() {
        for (const auto& alloc : allocations_) {
            switch (alloc.type) {
                case MemoryType::Device:
                    cudaFree(alloc.ptr);
                    break;
                case MemoryType::HostPinned:
                    cudaFreeHost(alloc.ptr);
                    break;
                case MemoryType::Managed:
                    cudaFree(alloc.ptr);
                    break;
            }
        }
        allocations_.clear();
        total_allocated_ = 0;
    }

}  // namespace cuda::production
