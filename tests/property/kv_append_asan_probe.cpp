// Observation point for PROP-KV-APPEND-NO-USE-AFTER-FREE.
//
// 2547029895 fixed KVCacheAllocator::append() reading sequence_blocks_ through an iterator
// that evict() can invalidate. append() looked the sequence up once and then called evict(),
// which frees the least recently used sequence's blocks one at a time and erases the map
// entry when the last of them is popped. The sequence being appended to can be that victim,
// so everything after the call read a freed hash node. A normal build reads the adjacent
// heap word and continues, which is why the fix commit calls the defect ASan-only.
//
// This executable is the property's observation point. It performs the public sequence from
// the fix commit's report -- a four-block pool, sequence 1 holding one block, sequence 2 the
// other three, then append(1, 16) -- and is compiled with -fsanitize=address, which reports
// the heap-use-after-free and exits non-zero. Exit status 0 means nothing fired. It is a
// separate target because the ASan runtime must not leak into property_fixes.
//
// The probe allocates device memory, so the ASan runtime needs protect_shadow_gap=0 on a CUDA
// host: with the default shadow layout cudaMalloc fails with "out of memory" for every case,
// which would read as a probe failure unrelated to the defect. The property below adds that
// option along with detect_leaks=0 when it execs this binary.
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
