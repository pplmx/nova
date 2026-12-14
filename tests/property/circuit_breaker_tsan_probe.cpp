// Observation point for PROP-CIRCUIT-BREAKER-NO-TSAN-RACE.
//
// 980bde46f8 fixed the data races in circuit_breaker: allow_request(), record_success() and
// record_failure() read and wrote state_, failure_count_, success_count_ and last_failure_time_
// with nothing synchronising the threads retry_executor calls them from. The class is declared in
// the header but defined in src/cuda/error/retry.cpp, so ThreadSanitizer only sees those accesses
// when that translation unit is compiled with -fsanitize=thread; an executable that merely links
// the ordinary library reports nothing. CMakeProperty compiles retry.cpp into this probe for that
// reason and runs it from the property, which requires a clean exit.
//
// Eight threads hammer one breaker, alternating successes and failures so the circuit moves
// through closed, open and half-open and every shared member is touched. On the pre-fix code
// ThreadSanitizer reports the races and exits 66; with the mutex the run is clean and exits 0.
#include <cuda/error/retry.hpp>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

int main() {
    // A low threshold plus a short reset timeout makes the state machine cycle during the run, so
    // the transitions write state_ and the half-open counters instead of only incrementing
    // failure_count_.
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
