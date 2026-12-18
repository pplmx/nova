// Observation point for PROP-MEMORY-POOL-NO-TSAN-ACCESSOR-RACE.
// Writers allocate/release while readers sample num_allocations(); TSan reports unlocked map access.
// The pool is preallocated so writers do not call cudaMalloc inside the loop.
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
                pool.deallocate(ptr);
            }
            writers_running.fetch_sub(1, std::memory_order_release);
        });
    }
    for (int reader = 0; reader < kReaders; ++reader) {
        threads.emplace_back([&pool, &start, &writers_running, &samples, &observed_counts] {
            while (!start.load(std::memory_order_acquire)) {}
            // Publish the sampled value so the compiler cannot eliminate the unlocked access.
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
    pool.deallocate(first);
    pool.deallocate(second);
    if (pool.num_allocations() != 0) {
        return 1;
    }
    return 0;
}
