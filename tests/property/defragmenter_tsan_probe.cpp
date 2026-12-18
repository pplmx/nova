// Observation point for PROP-MEMORY-DEFRAGMENTER-NO-TSAN-RACE.
// One writer mutates blocks_ while seven readers walk it; TSan reports the races.
#include <cuda/memory_opt/memory_optimizer.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

int main() {
    cuda::memory_opt::MemoryDefragmenter defragmenter(0);

    constexpr int kReaders = 7;
    constexpr int kRounds = 16;
    constexpr int kBlocksPerRound = 64;
    std::atomic<bool> start {false};
    std::vector<std::thread> threads;
    threads.reserve(kReaders + 1);

    // The writer grows and drains distinct non-dereferenced addresses so blocks_ changes size
    // while readers walk it; 4 KiB stride keeps gap arithmetic non-degenerate.
    threads.emplace_back([&defragmenter, &start] {
        while (!start.load(std::memory_order_acquire)) {}
        std::vector<void*> live;
        live.reserve(kBlocksPerRound);
        for (int round = 0; round < kRounds; ++round) {
            for (int index = 0; index < kBlocksPerRound; ++index) {
                const auto address = static_cast<std::uintptr_t>(round * kBlocksPerRound + index + 1) * 4096;
                void* const ptr = reinterpret_cast<void*>(address);
                defragmenter.register_allocation(ptr, 1024);
                live.push_back(ptr);
                if ((index & 7) == 0) {
                    defragmenter.defragment();
                }
            }
            for (void* ptr : live) {
                defragmenter.unregister_allocation(ptr);
            }
            live.clear();
        }
    });

    for (int reader = 0; reader < kReaders; ++reader) {
        threads.emplace_back([&defragmenter, &start] {
            while (!start.load(std::memory_order_acquire)) {}
            for (int iteration = 0; iteration < kRounds * kBlocksPerRound; ++iteration) {
                (void)defragmenter.get_fragment_count();
                (void)defragmenter.get_total_fragmentation();
                (void)defragmenter.get_largest_free_block();
            }
        });
    }

    start.store(true, std::memory_order_release);
    for (std::thread& thread : threads) {
        thread.join();
    }
    return 0;
}
