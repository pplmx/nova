// Observation point for PROP-KV-COMPACT-NO-OUT-OF-BOUNDS.
// Runs the compact sequence under libstdc++ debug containers so the out-of-bounds index aborts.
#include <cuda/memory/kv_cache_allocator.h>

int main() {
    cuda::memory::KVCacheAllocatorConfig config;
    // Smallest pool that still moves a block: one block per sequence, four blocks total, so
    // sequence 2's single block has a lower free slot to move into after sequence 1 is freed.
    config.num_layers = 1;
    config.num_heads = 1;
    config.head_dim = 1;
    config.block_size_tokens = 32;
    config.num_blocks = 4;
    config.enable_prefix_caching = false;
    config.enable_sink_separation = false;
    config.enable_dynamic_block_sizing = false;

    cuda::memory::KVCacheAllocator allocator(config);

    allocator.allocate(1, 32);
    allocator.allocate(2, 32);
    allocator.free(1);
    allocator.compact();
    return 0;
}
