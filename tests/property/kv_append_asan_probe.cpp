// Observation point for PROP-KV-APPEND-NO-USE-AFTER-FREE.
// Runs append under ASan to catch use-after-free of an evicted sequence's map entry.
// Needs protect_shadow_gap=0 on CUDA hosts so cudaMalloc does not fail with OOM.
#include <cuda/memory/kv_cache_allocator.h>

int main() {
    cuda::memory::KVCacheAllocatorConfig config;
    // The geometry the KV cache suite uses, narrowed to the four-block pool the defect needs.
    config.num_heads = 4;
    config.head_dim = 64;
    config.block_size_tokens = 16;
    config.num_blocks = 4;
    config.num_layers = 1;
    config.enable_prefix_caching = false;
    config.enable_sink_separation = false;

    cuda::memory::KVCacheAllocator allocator(config);

    // Sequence 1 takes a single block and is then left alone, so it is the LRU victim.
    if (allocator.allocate(1, 16).size() != 1) {
        return 2;
    }
    // Sequence 2 takes the remaining three blocks, marking them most recently used.
    if (allocator.allocate(2, 48).size() != 3) {
        return 3;
    }
    // Appending needs a fourth block, so eviction runs and this sequence is the victim.
    if (allocator.append(1, 16).size() != 1) {
        return 4;
    }
    if (allocator.get_blocks(1).size() != 1) {
        return 5;
    }
    return 0;
}
