// Observation point for PROP-MEMORY-DEFRAGMENTER-NO-TSAN-RACE.
//
// 3aad3411e1 fixed MemoryDefragmenter: register_allocation() pushed into blocks_,
// unregister_allocation() erased from it, defragment() sorted it in place and the three
// accessors walked it, all with no lock and with no mutex even declared. A normal run cannot see
// that -- a torn block list only reports a wrong fragmentation number -- and property_fixes is
// not instrumented for it either. The observation point is this ThreadSanitizer executable, which
// compiles src/cuda/memory_opt/memory_optimizer.cpp into itself: linking the ordinary library
// would leave the racing accesses uninstrumented and report nothing. The property execs this
// probe and requires a clean exit.
//
// One thread mutates the block list while seven threads read the fragmentation accessors, which
// is the harness the fix commit measured ("one thread calling the accessors in a loop and another
// registering 20000 allocations"). The split matters: with several threads pushing into blocks_
// at once, the pre-fix vector metadata can corrupt far enough to abort inside operator new before
// ThreadSanitizer prints a race, and the observation then depends on which corruption happens
// first. One mutator and accessor-only readers report the data race on every run instead.
//
// On the pre-fix code the reader iterating blocks_ races the writer's push_back()/erase()/sort()
// and ThreadSanitizer reports the data race (or the use-after-free that follows it), so the
// process exits 66; with the mutex the run is clean and exits 0.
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

    // The writer grows a set of distinct, never dereferenced addresses and drains it again each
    // round, so blocks_ keeps changing size while the readers walk it. The 4 KiB stride keeps the
    // free-gap arithmetic non-degenerate, like real allocations would be.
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
