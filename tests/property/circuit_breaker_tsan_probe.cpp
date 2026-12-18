// Observation point for PROP-CIRCUIT-BREAKER-NO-TSAN-RACE.
// Eight threads hammer one breaker; TSan reports races in circuit_breaker's shared state.
#include <cuda/error/retry.hpp>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

int main() {
    // Short threshold/timeout cycles the state machine so all shared members are touched.
    nova::error::circuit_breaker breaker(nova::error::circuit_breaker_config {
        .failure_threshold = 4,
        .reset_timeout = std::chrono::milliseconds(1),
        .half_open_success_threshold = 2,
    });

    constexpr int kThreads = 8;
    constexpr int kIterations = 10000;
    std::atomic<bool> start {false};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int thread_index = 0; thread_index < kThreads; ++thread_index) {
        threads.emplace_back([&breaker, &start, thread_index] {
            // Line the threads up before the hammering starts: the first access from every thread
            // should overlap rather than trail behind the earlier threads' whole loop.
            while (!start.load(std::memory_order_acquire)) {}
            for (int iteration = 0; iteration < kIterations; ++iteration) {
                const bool allowed = breaker.allow_request();
                if ((iteration + thread_index) % 2 == 0) {
                    breaker.record_failure();
                } else if (allowed) {
                    breaker.record_success();
                }
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (std::thread& thread : threads) {
        thread.join();
    }
    return 0;
}
