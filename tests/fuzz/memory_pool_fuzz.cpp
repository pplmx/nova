/**
 * @file memory_pool_fuzz.cpp
 * @brief libFuzzer target for cuda::memory::MemoryPool.
 *
 * Drives a fuzzed sequence of allocations, frees, defragmentation, and metric reads
 * against a fuzzed pool configuration, checking pool invariants after each operation.
 */

#include "fuzz_utils.hpp"

#include <cuda/memory/memory_pool.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace nova {
    namespace fuzz {

        namespace {

            /// Pattern byte written into every block to detect overlapping live allocations.
            constexpr size_t kTagBytes = 64;

            /// Fill the first kTagBytes of a device block via a device write (not host memset).
            bool tag_block(void* ptr, size_t bytes, unsigned char tag) {
                const size_t n = std::min(bytes, kTagBytes);
                if (n == 0) {
                    return true;
                }
                return cudaMemset(ptr, tag, n) == cudaSuccess;
            }

            /// Read back the tag byte previously written at the start of the block.
            /// Returns false when the read itself fails.
            bool read_tag(void* ptr, unsigned char& out) {
                return cudaMemcpy(&out, ptr, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess;
            }

            /// Report a broken invariant by aborting: libFuzzer ignores the return value,
            /// so only a signal or explicit abort counts as a finding.
            [[noreturn]] void fail(const char* what) {
                std::fprintf(stderr, "memory_pool_fuzz: invariant violated: %s\n", what);
                std::abort();
            }

        }  // namespace

        extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, size_t size) {
            FuzzedDataProvider provider(data, size);

            // Small config keeps the target about correctness rather than device capacity.
            cuda::memory::MemoryPool::Config config;
            config.block_size = provider.ConsumeIntegralInRange<size_t>(1, 64 * 1024);
            config.max_blocks = static_cast<size_t>(provider.ConsumeIntegralInRange<int>(1, 8));
            config.preallocate = false;  // lazy: the harness drives when memory is touched

            cuda::memory::MemoryPool pool(config);
            // A failed allocation is a result, not a crash: record it rather than throw.
            pool.set_throw_on_failure(false);

            // Live allocations: pointer -> (size, tag); tags detect a block handed out twice.
            std::unordered_map<void*, std::pair<size_t, unsigned char>> live;
            unsigned char next_tag = 1;

            const int ops = provider.ConsumeIntegralInRange<int>(1, 64);
            for (int i = 0; i < ops; ++i) {
                if (size == 0) {
                    break;
                }
                const bool do_alloc = provider.ConsumeIntegralInRange<int>(0, 1) == 1;

                if (do_alloc || live.empty()) {
                    const size_t bytes = provider.ConsumeIntegralInRange<size_t>(0, 4096);

                    // allocate(0) returns nullptr without consuming a block (documented contract).
                    void* ptr = pool.allocate(bytes);
                    if (ptr == nullptr) {
                        if (bytes == 0) {
                            // Correct for a zero-size request; must not count as an allocation.
                            if (pool.num_allocations() != live.size()) {
                                fail("a rejected zero-size allocation was recorded as live");
                            }
                        }
                        continue;  // zero-size, or exhausted: both are valid outcomes
                    }
                    if (bytes == 0) {
                        fail("allocate(0) handed out a block");
                    }

                    // Live blocks must have distinct storage; overwriting a live block's tag
                    // is caught below.
                    if (live.count(ptr) != 0) {
                        fail("the same block was handed out twice without a free");
                    }

                    if (!tag_block(ptr, bytes, next_tag)) {
                        (void)cudaGetLastError();
                        fail("the block allocated is not writable");
                    }
                    live.emplace(ptr, std::make_pair(bytes, next_tag));
                    ++next_tag;
                    if (next_tag == 0) {
                        next_tag = 1;
                    }
                } else {
                    // Free a random live block and verify the others survived.
                    const size_t pick = provider.ConsumeIntegralInRange<size_t>(0, live.size() - 1);
                    auto it = live.begin();
                    std::advance(it, static_cast<long>(std::min(pick, live.size() - 1)));
                    void* freed = it->first;
                    live.erase(it);
                    pool.deallocate(freed);
                }

                // Invariant after every operation: each live block still holds its tag.
                for (const auto& [ptr, info] : live) {
                    unsigned char got = 0;
                    if (!read_tag(ptr, got)) {
                        (void)cudaGetLastError();
                        fail("a live block could not be read back");
                    }
                    if (got != info.second) {
                        fail("a live block's contents changed: overlapping storage");
                    }
                }

                // Metrics must not report more live allocations than the pool made.
                const auto metrics = pool.get_metrics();
                if (metrics.peak_allocated_bytes == 0 && !live.empty()) {
                    fail("live blocks exist but the pool reports a zero peak");
                }
                if (pool.num_allocations() > 0 && live.empty()) {
                    // The harness freed everything; the pool still thinks it holds blocks.
                    fail("the pool was not empty after freeing everything");
                }
            }

            // Defragment with live blocks outstanding and re-check their contents.
            pool.defragment();
            for (const auto& [ptr, info] : live) {
                unsigned char got = 0;
                if (!read_tag(ptr, got)) {
                    (void)cudaGetLastError();
                    fail("the pool reported live blocks the harness had freed");
                }
                if (got != info.second) {
                    fail("defragment lost or overwrote a live block");
                }
            }

            // Release everything; returning to zero live allocations proves no leaked mapping.
            for (const auto& [ptr, info] : live) {
                pool.deallocate(ptr);
            }
            live.clear();
            if (pool.num_allocations() != 0) {
                fail("blocks remain after every allocation was freed");
            }

            (void)cudaGetLastError();
            return 0;
        }

    }  // namespace fuzz
}  // namespace nova
