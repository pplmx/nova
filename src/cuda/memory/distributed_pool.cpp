#include "cuda/memory/distributed_pool.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <cstring>
#include <sstream>

#include "cuda/device/error.h"
#include "cuda/logging/logger.hpp"

namespace cuda::memory {

    namespace {

        /// Restores the calling thread's device on scope exit, including exceptional exits.
        class DeviceRestore {
        public:
            DeviceRestore() {
                if (cudaGetDevice(&previous_) == cudaSuccess) {
                    had_previous_ = true;
                } else {
                    (void)cudaGetLastError();
                }
            }

            ~DeviceRestore() {
                if (had_previous_) {
                    (void)cudaSetDevice(previous_);
                }
            }

            void select(int device) { CUDA_CHECK(cudaSetDevice(device)); }

            DeviceRestore(const DeviceRestore&) = delete;
            DeviceRestore& operator=(const DeviceRestore&) = delete;

        private:
            int previous_ = -1;
            bool had_previous_ = false;
        };

    }  // namespace

    DistributedMemoryPool::DistributedMemoryPool() {
        initialize_pools();
    }

    DistributedMemoryPool::DistributedMemoryPool(const Config& config)
        : config_(config) {
        initialize_pools();
    }

    DistributedMemoryPool::~DistributedMemoryPool() {
        clear_noexcept();
    }

    DistributedMemoryPool::DistributedMemoryPool(DistributedMemoryPool&& other) noexcept
        : config_(std::move(other.config_)),
          pools_(std::move(other.pools_)),
          ownership_map_(std::move(other.ownership_map_)) {}

    DistributedMemoryPool& DistributedMemoryPool::operator=(DistributedMemoryPool&& other) noexcept {
        if (this != &other) {
            clear_noexcept();
            config_ = std::move(other.config_);
            pools_ = std::move(other.pools_);
            ownership_map_ = std::move(other.ownership_map_);
        }
        return *this;
    }

    void DistributedMemoryPool::initialize_pools() {
        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));

        if (device_count == 0) {
            throw std::runtime_error("No CUDA devices available");
        }

        pools_.reserve(device_count);

        // cudaMalloc acts on the current device, so select each device before building its pool.
        // Restore the caller's device even if construction throws.
        DeviceRestore restore;

        for (int i = 0; i < device_count; ++i) {
            restore.select(i);

            MemoryPool::Config pool_config;
            pool_config.block_size = config_.block_size;
            pool_config.max_blocks = config_.max_blocks_per_device;

            pools_.emplace_back(pool_config);
        }

        // Device memory figures are queried live, not cached.
    }

    // Query free and total memory for one device, restoring the caller's device afterwards.
    DistributedMemoryPool::DeviceMemory DistributedMemoryPool::query_device_memory(int device_id) const {
        size_t free_mem = 0;
        size_t total_mem = 0;

        DeviceRestore restore;
        // cudaMemGetInfo reports the current device only.
        restore.select(device_id);
        CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

        return DeviceMemory {.free_bytes = free_mem, .total_bytes = total_mem};
    }

    void* DistributedMemoryPool::allocate(size_t bytes, int device_id, int stream_id) {
        if (device_id < 0 || device_id >= device_count()) {
            NOVA_LOG_ERROR("component=memory_pool", ("Invalid device ID: " + std::to_string(device_id)).c_str());
            throw std::invalid_argument("Invalid device ID: " + std::to_string(device_id));
        }

        // cudaMalloc inside the pool acts on the calling thread's current device, which
        // may differ from the device whose pool is receiving the request after clear() or
        // lazy growth. Hold ownership_mutex_ across pool allocation and publication so a
        // concurrent clear() cannot free the block before it appears in ownership_map_.
        std::lock_guard<std::mutex> lock(ownership_mutex_);
        void* ptr = nullptr;
        {
            DeviceRestore restore;
            restore.select(device_id);
            ptr = pools_[device_id].allocate(bytes, stream_id);
            if (ptr == nullptr) {
                return nullptr;
            }

            OwnershipRecord record;
            record.ptr = ptr;
            record.bytes = bytes;
            record.owning_device = device_id;
            record.requesting_device = device_id;

            try {
                ownership_map_[ptr] = record;
            } catch (...) {
                pools_[device_id].deallocate(ptr);
                throw;
            }
        }

        NOVA_LOG_INFO("operation=allocate", ("bytes=" + std::to_string(bytes) + " device=" + std::to_string(device_id) + " stream=" + std::to_string(stream_id)).c_str());

        return ptr;
    }

    void* DistributedMemoryPool::allocate_auto(size_t bytes, int stream_id) {
        if (config_.enable_auto_allocation) {
            return allocate(bytes, get_best_device(), stream_id);
        }
        return allocate(bytes, 0, stream_id);
    }

    // Query live free memory per device and return the device with the most.
    int DistributedMemoryPool::get_best_device() const {
        int best_device = 0;
        size_t max_free = 0;

        for (int i = 0; i < device_count(); ++i) {
            const size_t free_on_device = query_device_memory(i).free_bytes;
            if (free_on_device > max_free) {
                max_free = free_on_device;
                best_device = i;
            }
        }

        return best_device;
    }

    void DistributedMemoryPool::deallocate(void* ptr) {
        std::lock_guard<std::mutex> lock(ownership_mutex_);

        auto it = ownership_map_.find(ptr);
        if (it == ownership_map_.end()) {
            throw std::invalid_argument("Attempt to deallocate unknown pointer");
        }

        const OwnershipRecord& record = it->second;

        pools_[record.owning_device].deallocate(ptr);
        ownership_map_.erase(it);
    }

    OwnershipRecord DistributedMemoryPool::get_ownership(void* ptr) const {
        std::lock_guard<std::mutex> lock(ownership_mutex_);

        auto it = ownership_map_.find(ptr);
        if (it == ownership_map_.end()) {
            return {nullptr, 0, -1, -1};
        }
        return it->second;
    }

    bool DistributedMemoryPool::owns_pointer(void* ptr) const {
        std::lock_guard<std::mutex> lock(ownership_mutex_);
        return ownership_map_.find(ptr) != ownership_map_.end();
    }

    DevicePoolMetrics DistributedMemoryPool::get_device_metrics(int device_id) const {
        if (device_id < 0 || device_id >= device_count()) {
            throw std::invalid_argument("Invalid device ID");
        }

        DevicePoolMetrics metrics;
        metrics.device_id = device_id;
        metrics.allocated_bytes = pools_[device_id].total_allocated();

        const DeviceMemory memory = query_device_memory(device_id);
        metrics.total_memory = memory.total_bytes;
        metrics.free_memory = memory.free_bytes;
        // Driver-free memory plus this pool's unallocated blocks; handed-out blocks are
        // not available to a new request until the caller returns them.
        metrics.available_bytes = memory.free_bytes + pools_[device_id].total_available();
        metrics.num_allocations = static_cast<int>(pools_[device_id].num_allocations());
        metrics.local_metrics = pools_[device_id].get_metrics();

        return metrics;
    }

    std::vector<DevicePoolMetrics> DistributedMemoryPool::get_all_metrics() const {
        std::vector<DevicePoolMetrics> all_metrics;
        all_metrics.reserve(device_count());

        for (int i = 0; i < device_count(); ++i) {
            all_metrics.push_back(get_device_metrics(i));
        }

        return all_metrics;
    }

    void DistributedMemoryPool::clear() {
        std::lock_guard<std::mutex> lock(ownership_mutex_);

        ownership_map_.clear();
        for (size_t i = 0; i < pools_.size(); ++i) {
            DeviceRestore restore;
            restore.select(static_cast<int>(i));
            pools_[i].clear();
        }
    }

    void DistributedMemoryPool::clear_noexcept() noexcept {
        std::lock_guard<std::mutex> lock(ownership_mutex_);

        ownership_map_.clear();
        int original_device = -1;
        const bool had_original = cudaGetDevice(&original_device) == cudaSuccess;
        if (!had_original) {
            (void)cudaGetLastError();
        }
        for (size_t i = 0; i < pools_.size(); ++i) {
            (void)cudaSetDevice(static_cast<int>(i));
            pools_[i].release_noexcept();
        }
        if (had_original) {
            (void)cudaSetDevice(original_device);
        }
    }

}  // namespace cuda::memory
