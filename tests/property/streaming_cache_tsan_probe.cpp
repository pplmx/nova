// Observation point for PROP-STREAMING-CACHE-NO-TSAN-RACE.
// Updater rewrites importance weights while evictor ranks candidates; TSan checks the lock.
#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/memory/streaming_cache_manager.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

int main() {
    cuda::memory::KVCacheAllocatorConfig allocator_config;
    allocator_config.num_layers = 1;
    allocator_config.num_heads = 1;
    allocator_config.head_dim = 1;
    allocator_config.block_size_tokens = 32;
    allocator_config.num_blocks = 4;
    allocator_config.enable_prefix_caching = false;
    allocator_config.enable_dynamic_block_sizing = false;
    cuda::memory::KVCacheAllocator allocator(allocator_config);

    cuda::memory::StreamingCacheConfig cache_config;
    cache_config.enable_prefetch = false;
    cache_config.enable_async_eviction = true;
    cache_config.eviction_policy = 1;
    cuda::memory::StreamingCacheManager manager(&allocator, cache_config);

    constexpr int64_t kSequences = 4;
    for (int64_t sequence = 0; sequence < kSequences; ++sequence) {
        allocator.allocate(sequence, allocator_config.block_size_tokens);
        manager.update_importance(sequence, static_cast<float>(sequence));
    }

    // The threads line up before the hammering starts so their accesses overlap from the first
    // iteration instead of one thread finishing its whole run before the other begins.
    std::atomic<bool> start {false};
    std::atomic<bool> stop {false};

    std::thread updater([&manager, &start, &stop] {
        while (!start.load(std::memory_order_acquire)) {}
        float value = 0.0f;
        while (!stop.load(std::memory_order_acquire)) {
            for (int64_t sequence = 0; sequence < kSequences; ++sequence) {
                // Distinct values keep the ranking changing and make every assignment a real
                // write to the map node the comparator reads.
                manager.update_importance(sequence, value);
                value += 1.0f;
            }
        }
    });

    std::thread evictor([&allocator, &manager, &start, &stop, block_tokens = allocator_config.block_size_tokens] {
        while (!start.load(std::memory_order_acquire)) {}
        while (!stop.load(std::memory_order_acquire)) {
            // Drop and re-create one block per sequence so each round ranks four live candidates.
            for (int64_t sequence = 0; sequence < kSequences; ++sequence) {
                allocator.free(sequence);
            }
            for (int64_t sequence = 0; sequence < kSequences; ++sequence) {
                allocator.allocate(sequence, block_tokens);
            }
            manager.evict_importance_weighted(1);
        }
    });

    start.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    stop.store(true, std::memory_order_release);
    updater.join();
    evictor.join();
    return 0;
}
