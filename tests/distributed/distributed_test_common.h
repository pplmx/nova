/**
 * @file distributed_test_common.h
 * @brief Shared thread-per-rank multi-GPU test harness.
 *
 * One thread per visible device, pinned with cudaSetDevice, all entering the collective.
 * The bounded barrier times out with RankBarrierTimeout instead of hanging.
 */

#pragma once

#include "cuda/device/error.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace cuda::distributed::test {

    // Keeps rank threads entering the collective together; NCCL collectives are per-rank,
    // so a straggler would burn safe_stream_wait's timeout.
    class RankBarrier {
    public:
        explicit RankBarrier(int count, std::chrono::milliseconds timeout = std::chrono::seconds(120))
            : total_(count),
              timeout_(timeout) {}

        // True when every rank arrived; false (timeout) when a rank is missing.
        // Callers must not proceed past the barrier on a timeout.
        bool wait() {
            std::unique_lock<std::mutex> lk(mutex_);
            ++arrived_;
            const bool released = cv_.wait_for(lk, timeout_, [this] { return arrived_ >= total_; });
            cv_.notify_all();
            return released;
        }

    private:
        std::mutex mutex_;
        std::condition_variable cv_;
        int total_;
        int arrived_ = 0;
        std::chrono::milliseconds timeout_;
    };

    // Thrown inside run_per_rank when the rank barrier times out (a rank thread
    // died before reaching the barrier). Distinct type so tests that deliberately
    // exercise failure paths can tell a harness malfunction from an op error.
    class RankBarrierTimeout : public std::runtime_error {
    public:
        RankBarrierTimeout(int arrived, int total)
            : std::runtime_error("rank barrier timed out: only " + std::to_string(arrived) + "/" + std::to_string(total) + " ranks reached it (a rank thread likely died "
                                 + "before entering the collective)") {}
    };

    // Self-healing multi-GPU/NCCL readiness gate: the shared NcclContext is process-wide and
    // never destroyed, so a broken context is healed via destroy()+initialize() rather than
    // silently skipping every later test. Callers check device count first.
    inline bool heal_and_ready(cuda::nccl::NcclContext& ctx) {
        if (ctx.broken()) {
            ctx.destroy();
            try {
                ctx.initialize();
            } catch (const std::exception&) {
                return false;
            }
        }
        return ctx.has_nccl();
    }

    // Runs per_rank on one thread per visible device, each pinned via cudaSetDevice (per-thread
    // state). Thread exceptions are collected and rethrown after all join; a rank dying
    // before the barrier surfaces as RankBarrierTimeout.
    template <typename F>
    void run_per_rank(int device_count, F&& per_rank) {
        RankBarrier barrier(device_count);
        std::vector<std::thread> threads;
        threads.reserve(device_count);
        std::atomic<bool> barrier_timed_out {false};
        std::mutex error_mutex;
        std::exception_ptr first_error;
        for (int d = 0; d < device_count; ++d) {
            threads.emplace_back([d, &barrier, &barrier_timed_out, &per_rank, &error_mutex, &first_error]() {
                bool failed = false;
                try {
                    CUDA_CHECK(cudaSetDevice(d));
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                    }
                    failed = true;
                }
                // Always signal the barrier so a failed rank does not hang the others.
                if (!barrier.wait()) {
                    // Another rank died before reaching the barrier: record timeout and skip.
                    barrier_timed_out.store(true, std::memory_order_release);
                    return;
                }
                if (failed) {
                    return;
                }
                try {
                    per_rank(d);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        if (barrier_timed_out.load(std::memory_order_acquire)) {
            std::rethrow_exception(std::make_exception_ptr(RankBarrierTimeout(0, device_count)));
        }
        if (first_error) {
            std::rethrow_exception(first_error);
        }
    }

}  // namespace cuda::distributed::test
