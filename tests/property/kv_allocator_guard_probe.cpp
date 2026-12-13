// Observation point for PROP-KV-COMPACT-NO-OUT-OF-BOUNDS.
//
// 8498d33c6f fixed two out-of-bounds reads in KVCacheAllocator. The compact() one was
// ASan-only in a normal build: the remap loop answered "where did block N move to?" by
// reading back allocated_blocks after the move loop had rewritten its entries, so a block
// that had moved made std::find return end(), and end() - begin() == size() indexed one
// past the last element. The read returns the adjacent heap word and execution continues,
// so a property running in property_fixes cannot observe it.
//
// This executable is the property's observation point. It performs the public sequence
// from the fix commit's report -- allocate(1, 32), allocate(2, 32), free(1), compact() --
// and is compiled with the libstdc++ debug containers, whose operator[] checks the
// subscript and aborts on the one-past-the-end index. Exit status 0 means nothing fired.
// It is a separate target because _GLIBCXX_DEBUG changes the container ABI and must not
// leak into property_fixes.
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
