// Observation point for PROP-MEMORY-POOL-NO-TSAN-ACCESSOR-RACE.
//
// f93a649595 made MemoryPool::num_allocations() take mutex_. allocation_map_ is inserted into and
// erased from by allocate()/deallocate() under that mutex, and get_metrics() already locked for
// the state it reports, so the accessor was the inconsistent one: it returned
// allocation_map_.size() with no lock held. A count sampled that way races the map's element-count
// updates, and the ordinary build shows nothing -- the count is a correct-looking integer either
// way -- while property_fixes is not instrumented for it. The observation point is this
// ThreadSanitizer executable, which compiles src/cuda/memory/memory_pool.cpp into itself: linking the
// ordinary library would leave the racing map accesses uninstrumented and report nothing.
//
// Two threads allocate and release one small buffer at a time while two others sample
// num_allocations(), so the readers' unlocked size() runs against live insert/erase traffic. On
// the pre-fix accessor ThreadSanitizer reports the data race and the process exits 66; with the
// lock the run is clean and exits 0. The property execs this probe and requires a clean exit.
//
// The pool is preallocated (16 blocks of 1 MiB) so the writers never take a cudaMalloc of their
// own inside the loop: 2 writers x 20000 x 256 B is 10.24 MiB worst case, below the pool's total,
// even if deallocate() never gets to rewind a block's offset. Keeping cudaMalloc out of the hot
// path also keeps the sanitizer's report about the map rather than the allocator.
#include <cuda/memory/memory_pool.h>

#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace {

    constexpr int kWriters = 2;
    constexpr int kReaders = 2;
    constexpr int kAllocationsPerWriter = 20000;
    constexpr size_t kBytesPerAllocation = 256;

}  // namespace

int main() {
    cuda::memory::MemoryPool::Config config;
    config.block_size = 1 << 20;
    config.max_blocks = 16;
    config.preallocate = true;
    cuda::memory::MemoryPool pool(config);

    // The threads line up before the hammering starts so their accesses overlap from the first
    // iteration instead of one thread finishing its whole run before the others begin.
    std::atomic<bool> start {false};
    std::atomic<int> writers_running {kWriters};
    std::atomic<int> failed_allocations {0};
    std::atomic<size_t> samples {0};
    std::atomic<size_t> observed_counts {0};

    std::vector<std::thread> threads;
    threads.reserve(kWriters + kReaders);
    for (int writer = 0; writer < kWriters; ++writer) {
        threads.emplace_back([&pool, &start, &writers_running, &failed_allocations] {
            while (!start.load(std::memory_order_acquire)) {}
            for (int allocation = 0; allocation < kAllocationsPerWriter; ++allocation) {
                void* const ptr = pool.allocate(kBytesPerAllocation);
                if (ptr == nullptr) {
                    failed_allocations.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                pool.deallocate(ptr, kBytesPerAllocation);
            }
            writers_running.fetch_sub(1, std::memory_order_release);
        });
    }
    for (int reader = 0; reader < kReaders; ++reader) {
        threads.emplace_back([&pool, &start, &writers_running, &samples, &observed_counts] {
            while (!start.load(std::memory_order_acquire)) {}
            // Consume what the accessor returns and publish the total: a reader that discards the
            // value lets the compiler delete the unlocked size() call outright, and then there is
            // no access left for ThreadSanitizer to report.
            size_t observed = 0;
            // Sample at least once even if the writers finish first, so a reader that loses the
            // scheduling race reports a zero-sample probe instead of silently passing.
            do {
                observed += pool.num_allocations();
                samples.fetch_add(1, std::memory_order_relaxed);
            } while (writers_running.load(std::memory_order_acquire) != 0);
            observed_counts.fetch_add(observed, std::memory_order_relaxed);
        });
    }

    start.store(true, std::memory_order_release);
    for (std::thread& thread : threads) {
        thread.join();
    }

    if (failed_allocations.load() != 0 || samples.load() == 0) {
        return 1;
    }

    // The accessor still has to report the map honestly once the threads are gone: an
    // implementation that answered a constant would also be race-free.
    void* const first = pool.allocate(kBytesPerAllocation);
    void* const second = pool.allocate(kBytesPerAllocation);
    if (first == nullptr || second == nullptr || pool.num_allocations() != 2) {
        return 1;
    }
    pool.deallocate(first, kBytesPerAllocation);
    pool.deallocate(second, kBytesPerAllocation);
    if (pool.num_allocations() != 0) {
        return 1;
    }
    return 0;
}
