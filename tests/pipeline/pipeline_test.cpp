#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "cuda/comm/comm_error_recovery.h"
#include "cuda/pipeline/p2p_primitives.h"
#include "cuda/pipeline/pipeline_scheduler.h"
#include "cuda/pipeline/stage_balance.h"

using namespace cuda::pipeline;

namespace {

    bool peer_pair_available() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
            (void)cudaGetLastError();
            return false;
        }
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, 0, 1) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return can_access != 0;
    }

    void CUDART_CB block_stream_callback(cudaStream_t, cudaError_t, void* user_data) {
        auto* release = static_cast<std::atomic<bool>*>(user_data);
        while (!release->load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

}  // namespace

class PipelineTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(PipelineTest, BubbleOverheadSingleStage) {
    ::cuda::nccl::NcclContext ctx;
    ctx.initialize();

    PipelineScheduler scheduler(ctx, 1, 8, 32);

    EXPECT_FLOAT_EQ(scheduler.bubble_overhead_percent(), 0.0f);
}

TEST_F(PipelineTest, BubbleOverheadMultipleStages) {
    ::cuda::nccl::NcclContext ctx;
    ctx.initialize();

    PipelineScheduler scheduler(ctx, 4, 16, 32);
    float overhead = scheduler.bubble_overhead_percent();

    EXPECT_GE(overhead, 0.0f);
    EXPECT_LE(overhead, 25.0f);
}

// PipelineScheduler must expose microbatch_size() like num_stages()/num_microbatches().
TEST_F(PipelineTest, MicrobatchSizeIsReadableBack) {
    ::cuda::nccl::NcclContext ctx;
    ctx.initialize();

    PipelineScheduler scheduler(ctx, 4, 16, 32);

    EXPECT_EQ(scheduler.microbatch_size(), 32) << "the value the constructor validated must be readable back";
    EXPECT_EQ(scheduler.num_stages(), 4);
    EXPECT_EQ(scheduler.num_microbatches(), 16);
}

TEST_F(PipelineTest, RecommendMicrobatches) {
    int recommended = recommend_microbatches(4);
    EXPECT_GE(recommended, 16);
}

TEST_F(PipelineTest, ScheduleTypeEnum) {
    EXPECT_EQ(static_cast<int>(ScheduleType::OneForwardOneBackward), 0);
    EXPECT_EQ(static_cast<int>(ScheduleType::Interleaved), 1);
}

// schedule_1f1b must run every (stage, microbatch) exactly once in both directions
// in a dependency-safe order.
TEST_F(PipelineTest, Schedule1F1BCoversEveryStageMicrobatchOnce) {
    ::cuda::nccl::NcclContext ctx;
    ctx.initialize();

    const int K = 4;
    const int M = 8;
    PipelineScheduler scheduler(ctx, K, M, 32);

    std::vector<std::pair<int, int>> forwards;
    std::vector<std::pair<int, int>> backwards;
    scheduler.set_forward_fn([&](int s, int mb) { forwards.emplace_back(s, mb); });
    scheduler.set_backward_fn([&](int s, int mb) { backwards.emplace_back(s, mb); });

    scheduler.set_schedule_type(ScheduleType::OneForwardOneBackward);
    scheduler.run();

    const size_t total = static_cast<size_t>(K) * M;
    ASSERT_EQ(forwards.size(), total);
    ASSERT_EQ(backwards.size(), total);

    for (int s = 0; s < K; ++s) {
        for (int mb = 0; mb < M; ++mb) {
            EXPECT_EQ(std::count(forwards.begin(), forwards.end(), std::make_pair(s, mb)), 1) << "forward (stage " << s << ", mb " << mb << ")";
            EXPECT_EQ(std::count(backwards.begin(), backwards.end(), std::make_pair(s, mb)), 1) << "backward (stage " << s << ", mb " << mb << ")";
        }
    }
}

TEST_F(PipelineTest, ScheduleInterleavedCoversEveryStageMicrobatchOnce) {
    ::cuda::nccl::NcclContext ctx;
    ctx.initialize();

    const int K = 3;
    const int M = 6;
    PipelineScheduler scheduler(ctx, K, M, 32);

    std::vector<std::pair<int, int>> forwards;
    std::vector<std::pair<int, int>> backwards;
    scheduler.set_forward_fn([&](int s, int mb) { forwards.emplace_back(s, mb); });
    scheduler.set_backward_fn([&](int s, int mb) { backwards.emplace_back(s, mb); });

    scheduler.set_schedule_type(ScheduleType::Interleaved);
    scheduler.run();

    const size_t total = static_cast<size_t>(K) * M;
    ASSERT_EQ(forwards.size(), total);
    ASSERT_EQ(backwards.size(), total);
    for (int s = 0; s < K; ++s) {
        for (int mb = 0; mb < M; ++mb) {
            EXPECT_EQ(std::count(forwards.begin(), forwards.end(), std::make_pair(s, mb)), 1);
            EXPECT_EQ(std::count(backwards.begin(), backwards.end(), std::make_pair(s, mb)), 1);
        }
    }
}

TEST_F(PipelineTest, StageBalanceValidator) {
    StageBalanceValidator validator;

    validator.profile_stage(0, 10.0f);
    validator.profile_stage(1, 10.5f);
    validator.profile_stage(2, 9.8f);
    validator.profile_stage(3, 10.2f);

    EXPECT_TRUE(validator.is_balanced());
    EXPECT_LT(validator.variance_percent(), 5.0f);
    EXPECT_FLOAT_EQ(validator.average_time_ms(), 10.125f);
}

TEST_F(PipelineTest, StageBalanceValidatorUnbalanced) {
    StageBalanceValidator validator;

    validator.profile_stage(0, 10.0f);
    validator.profile_stage(1, 15.0f);
    validator.profile_stage(2, 10.0f);

    EXPECT_FALSE(validator.is_balanced());
    EXPECT_GT(validator.variance_percent(), 20.0f);
}

TEST_F(PipelineTest, StageBalanceValidatorSuggestRebalance) {
    StageBalanceValidator validator;

    validator.profile_stage(0, 10.0f);
    validator.profile_stage(1, 15.0f);
    validator.profile_stage(2, 10.0f);

    if (!validator.is_balanced()) {
        auto suggestions = validator.suggest_rebalance();
        EXPECT_FALSE(suggestions.empty());
    }
}

TEST_F(PipelineTest, StageBalanceValidatorGetTime) {
    StageBalanceValidator validator;

    validator.profile_stage(0, 10.0f);
    validator.profile_stage(2, 15.0f);

    EXPECT_FLOAT_EQ(validator.get_time(0), 10.0f);
    EXPECT_FLOAT_EQ(validator.get_time(1), 0.0f);
    EXPECT_FLOAT_EQ(validator.get_time(2), 15.0f);
}

TEST_F(PipelineTest, StageBalanceValidatorReset) {
    StageBalanceValidator validator;

    validator.profile_stage(0, 10.0f);
    validator.reset();

    EXPECT_EQ(validator.stage_count(), 0u);
    EXPECT_TRUE(validator.is_balanced());
}

// StageBalanceValidator contracts: negative indices, unprofiled gaps, and NaN times
// must be rejected/handled.

TEST_F(PipelineTest, StageBalanceRejectsANegativeStageIndex) {
    StageBalanceValidator validator;
    validator.profile_stage(0, 10.0f);
    validator.profile_stage(2, 12.0f);

    // Before the guard this wrote one float before the vector's first element.
    EXPECT_THROW(validator.profile_stage(-1, 5.0f), std::invalid_argument) << "a negative index is not a stage";
    EXPECT_THROW(validator.profile_stage(-100, 5.0f), std::invalid_argument);

    // And the rejection must not disturb what was already recorded.
    EXPECT_EQ(validator.stage_count(), 3u);
    EXPECT_FLOAT_EQ(validator.get_time(0), 10.0f);
    EXPECT_FLOAT_EQ(validator.get_time(2), 12.0f);
}

TEST_F(PipelineTest, StageBalanceRejectsNonFiniteAndNegativeTimes) {
    StageBalanceValidator validator;

    EXPECT_THROW(validator.profile_stage(0, -1.0f), std::invalid_argument) << "a negative duration is not a time";
    EXPECT_THROW(validator.profile_stage(0, std::nanf("")), std::invalid_argument) << "NaN must not reach the statistics";
    EXPECT_THROW(validator.profile_stage(0, std::numeric_limits<float>::infinity()), std::invalid_argument);
    EXPECT_THROW(validator.profile_stage(0, -std::numeric_limits<float>::infinity()), std::invalid_argument);

    // None of those may leave a half-recorded stage behind.
    EXPECT_EQ(validator.profiled_stage_count(), 0u);
    EXPECT_FLOAT_EQ(validator.variance_percent(), 0.0f);
}

// The statistics run over profiled stages only. Two equal 10 ms stages profiled as 0 and 5
// are perfectly balanced; averaging in the unprofiled gaps 1..4 made them look 141% apart.
TEST_F(PipelineTest, StageBalanceIgnoresUnprofiledGaps) {
    StageBalanceValidator validator;
    validator.profile_stage(0, 10.0f);
    validator.profile_stage(5, 10.0f);

    EXPECT_EQ(validator.stage_count(), 6u) << "the index range reaches past the highest stage profiled";
    EXPECT_EQ(validator.profiled_stage_count(), 2u) << "but only two stages were actually profiled";

    EXPECT_FLOAT_EQ(validator.average_time_ms(), 10.0f);
    EXPECT_FLOAT_EQ(validator.variance_percent(), 0.0f);
    EXPECT_TRUE(validator.is_balanced());
}

// A gap holds 0.0f, so it would otherwise be reported as the fastest stage.
TEST_F(PipelineTest, StageBalanceSlowestAndFastestIgnoreUnprofiledGaps) {
    StageBalanceValidator validator;
    validator.profile_stage(2, 20.0f);
    validator.profile_stage(4, 10.0f);

    EXPECT_EQ(validator.slowest_stage(), 2);
    EXPECT_EQ(validator.fastest_stage(), 4) << "stage 0 is unprofiled, not the fastest stage";
}

// get_time() on a gap must report "not profiled" consistently, which is 0.0f.
TEST_F(PipelineTest, StageBalanceGetTimeReportsZeroForAnUnprofiledGap) {
    StageBalanceValidator validator;
    validator.profile_stage(2, 7.0f);

    EXPECT_FLOAT_EQ(validator.get_time(0), 0.0f);
    EXPECT_FLOAT_EQ(validator.get_time(1), 0.0f);
    EXPECT_FLOAT_EQ(validator.get_time(2), 7.0f);
    EXPECT_FLOAT_EQ(validator.get_time(3), 0.0f);
}

// Re-profiling replaces; it does not add a stage.
TEST_F(PipelineTest, StageBalanceReprofilingReplacesTheTime) {
    StageBalanceValidator validator;
    validator.profile_stage(0, 10.0f);
    validator.profile_stage(0, 20.0f);

    EXPECT_EQ(validator.profiled_stage_count(), 1u);
    EXPECT_FLOAT_EQ(validator.get_time(0), 20.0f);
    EXPECT_FLOAT_EQ(validator.average_time_ms(), 20.0f);
}

// reset() must clear the profiled flags too, or a later query would read stale ones.
TEST_F(PipelineTest, StageBalanceResetClearsTheProfiledState) {
    StageBalanceValidator validator;
    validator.profile_stage(0, 10.0f);
    validator.profile_stage(1, 30.0f);
    ASSERT_EQ(validator.profiled_stage_count(), 2u);

    validator.reset();

    EXPECT_EQ(validator.stage_count(), 0u);
    EXPECT_EQ(validator.profiled_stage_count(), 0u);
    EXPECT_FLOAT_EQ(validator.variance_percent(), 0.0f);
    EXPECT_TRUE(validator.is_balanced()) << "an empty profile has nothing to be unbalanced about";

    // And the validator must be usable again afterwards.
    validator.profile_stage(0, 5.0f);
    EXPECT_EQ(validator.profiled_stage_count(), 1u);
    EXPECT_FLOAT_EQ(validator.get_time(0), 5.0f);
}

// PipelineScheduler must reject non-positive num_microbatches and num_stages.

TEST_F(PipelineTest, SchedulerRejectsANonPositiveStageCount) {
    auto& ctx = cuda::nccl::NcclContext::instance();

    EXPECT_THROW(PipelineScheduler(ctx, 0, 8, 1), std::invalid_argument);
    EXPECT_THROW(PipelineScheduler(ctx, -3, 8, 1), std::invalid_argument);
    EXPECT_NO_THROW(PipelineScheduler(ctx, 1, 8, 1));
}

TEST_F(PipelineTest, SchedulerRejectsANonPositiveMicrobatchCount) {
    auto& ctx = cuda::nccl::NcclContext::instance();

    EXPECT_THROW(PipelineScheduler(ctx, 4, 0, 1), std::invalid_argument) << "zero microbatches would report a 100% bubble";
    EXPECT_THROW(PipelineScheduler(ctx, 4, -2, 1), std::invalid_argument);
    EXPECT_NO_THROW(PipelineScheduler(ctx, 4, 1, 1));
}

TEST_F(PipelineTest, SchedulerRejectsANonPositiveMicrobatchSize) {
    auto& ctx = cuda::nccl::NcclContext::instance();

    EXPECT_THROW(PipelineScheduler(ctx, 4, 8, 0), std::invalid_argument);
    EXPECT_THROW(PipelineScheduler(ctx, 4, 8, -1), std::invalid_argument);
}

// The bubble estimate itself, on inputs that are now guaranteed valid.
TEST_F(PipelineTest, SchedulerBubbleOverheadMatchesThe1F1BFormula) {
    auto& ctx = cuda::nccl::NcclContext::instance();

    {
        PipelineScheduler scheduler(ctx, 4, 8, 1);
        // (K - 1) / (M + K - 1) = 3 / 11
        EXPECT_NEAR(scheduler.bubble_overhead_percent(), 300.0f / 11.0f, 1e-4f);
    }
    {
        PipelineScheduler scheduler(ctx, 1, 8, 1);
        EXPECT_FLOAT_EQ(scheduler.bubble_overhead_percent(), 0.0f) << "a single stage has no bubble";
    }
    {
        // More microbatches amortise the same fixed fill/drain cost.
        PipelineScheduler narrower(ctx, 4, 8, 1);
        PipelineScheduler wider(ctx, 4, 64, 1);
        EXPECT_LT(wider.bubble_overhead_percent(), narrower.bubble_overhead_percent());
    }
}

// Every (stage, microbatch) pair must run forward once and backward once.
TEST_F(PipelineTest, SchedulerRunsEveryStageAndMicrobatchOnce) {
    auto& ctx = cuda::nccl::NcclContext::instance();
    constexpr int stages = 4;
    constexpr int microbatches = 3;

    std::vector<int> forward_calls(static_cast<size_t>(stages) * microbatches, 0);
    std::vector<int> backward_calls(static_cast<size_t>(stages) * microbatches, 0);

    PipelineScheduler scheduler(ctx, stages, microbatches, 1);
    scheduler.set_forward_fn([&](int stage, int mb) { ++forward_calls[static_cast<size_t>(stage) * microbatches + mb]; });
    scheduler.set_backward_fn([&](int stage, int mb) { ++backward_calls[static_cast<size_t>(stage) * microbatches + mb]; });
    scheduler.run();

    for (int stage = 0; stage < stages; ++stage) {
        for (int mb = 0; mb < microbatches; ++mb) {
            const size_t i = static_cast<size_t>(stage) * microbatches + mb;
            EXPECT_EQ(forward_calls[i], 1) << "forward at stage " << stage << ", microbatch " << mb;
            EXPECT_EQ(backward_calls[i], 1) << "backward at stage " << stage << ", microbatch " << mb;
        }
    }
}

TEST_F(PipelineTest, SchedulerHandlesCallerDeviceSwitchAroundEventOperations) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "requires at least two CUDA devices";
    }
    int original_device = 0;
    ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    {
        auto& ctx = cuda::nccl::NcclContext::instance();
        PipelineScheduler scheduler(ctx, 2, 2, 1);
        std::atomic<int> callback_device {-1};
        scheduler.set_forward_fn([&](int, int) {
            int device = -1;
            if (cudaGetDevice(&device) == cudaSuccess) {
                callback_device.store(device, std::memory_order_relaxed);
            }
        });
        scheduler.set_backward_fn([](int, int) {});

        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        EXPECT_NO_THROW(scheduler.run());
        EXPECT_NO_THROW(scheduler.wait());
        int current_device = -1;
        ASSERT_EQ(cudaGetDevice(&current_device), cudaSuccess);
        EXPECT_EQ(current_device, 1);
        EXPECT_EQ(callback_device.load(std::memory_order_relaxed), 1);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    int after_destruction_device = -1;
    ASSERT_EQ(cudaGetDevice(&after_destruction_device), cudaSuccess);
    EXPECT_EQ(after_destruction_device, 1);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(original_device), cudaSuccess);
}

TEST_F(PipelineTest, WaitBlocksOnWorkQueuedByCallbackOnTheExecutionDevice) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "requires at least two CUDA devices";
    }
    int original_device = 0;
    ASSERT_EQ(cudaGetDevice(&original_device), cudaSuccess);
    struct DeviceRestore {
        int device;
        ~DeviceRestore() { (void)cudaSetDevice(device); }
    } restore {original_device};
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

    auto& ctx = cuda::nccl::NcclContext::instance();
    PipelineScheduler scheduler(ctx, 1, 1, 1);
    std::atomic<bool> release {false};
    std::atomic<bool> callback_added {false};
    scheduler.set_forward_fn([&](int, int) {
        if (cudaStreamAddCallback(nullptr, block_stream_callback, &release, 0) == cudaSuccess) {
            callback_added.store(true, std::memory_order_release);
        } else {
            (void)cudaGetLastError();
        }
    });
    scheduler.set_backward_fn([](int, int) {});
    struct ReleaseGuard {
        std::atomic<bool>& flag;
        ~ReleaseGuard() { flag.store(true, std::memory_order_release); }
    } release_guard {release};

    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    ASSERT_NO_THROW(scheduler.run());
    if (!callback_added.load(std::memory_order_acquire)) {
        GTEST_SKIP() << "cudaStreamAddCallback is unavailable";
    }

    std::atomic<bool> returned {false};
    std::thread waiter([&] {
        scheduler.wait();
        returned.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool returned_while_blocked = returned.load(std::memory_order_acquire);
    release.store(true, std::memory_order_release);
    waiter.join();

    EXPECT_FALSE(returned_while_blocked) << "wait() returned before the blocking work queued on the execution device's stream completed";
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
}

// With no callbacks the schedule does nothing, but it must still report completion rather
// than leaving wait() to block on an event that was never recorded.
TEST_F(PipelineTest, SchedulerCompletesWhenNoCallbacksAreSet) {
    auto& ctx = cuda::nccl::NcclContext::instance();
    PipelineScheduler scheduler(ctx, 4, 8, 1);

    EXPECT_NO_THROW(scheduler.run());
    EXPECT_NO_THROW(scheduler.wait());
}

// The recommendation helper must keep scaling with the stage count and never fall below its
// own floor.
TEST_F(PipelineTest, RecommendMicrobatchesScalesWithStages) {
    EXPECT_GE(recommend_microbatches(1), 16);
    EXPECT_GE(recommend_microbatches(4), 16);
    EXPECT_GT(recommend_microbatches(8), recommend_microbatches(4));
    EXPECT_GE(recommend_microbatches(2), recommend_microbatches(1)) << "a deeper pipeline needs at least as many microbatches";
}

TEST(PipelineP2PTest, ZeroByteRegistrationStillEnforcesTheSizeLimit) {
    if (!peer_pair_available()) {
        GTEST_SKIP() << "no peer access between devices 0 and 1";
    }

    const size_t source_bytes = sizeof(float);
    void* source = nullptr;
    void* destination = nullptr;
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&source, source_bytes), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&destination, source_bytes), cudaSuccess);

    P2PSendRecv p2p(0, 1);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    p2p.recv_async(destination, 0, nullptr);

    EXPECT_THROW(p2p.send_async(source, source_bytes, nullptr), std::runtime_error) << "a zero-byte receive registration must not accept a larger send";
    EXPECT_NO_THROW(p2p.send_async(source, 0, nullptr));
    p2p.wait_send();
    p2p.wait_recv();

    (void)cudaSetDevice(1);
    (void)cudaFree(destination);
    (void)cudaSetDevice(0);
    (void)cudaFree(source);
    (void)cudaGetLastError();
}

TEST(PipelineP2PTest, WaitRecvWaitsForCopyIssuedByALaterSend) {
    if (!peer_pair_available()) {
        GTEST_SKIP() << "no peer access between devices 0 and 1";
    }

    constexpr size_t kCount = 1024;
    const size_t bytes = kCount * sizeof(float);
    void* source = nullptr;
    void* destination = nullptr;
    cudaStream_t src_stream = nullptr;
    cudaStream_t dst_stream = nullptr;

    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&source, bytes), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&src_stream), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&destination, bytes), cudaSuccess);
    ASSERT_EQ(cudaStreamCreate(&dst_stream), cudaSuccess);
    ASSERT_EQ(cudaMemset(destination, 0, bytes), cudaSuccess);

    std::vector<float> expected(kCount, 3.25f);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(source, expected.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

    std::atomic<bool> release {false};
    ASSERT_EQ(cudaStreamAddCallback(src_stream, block_stream_callback, &release, 0), cudaSuccess);

    P2PSendRecv p2p(0, 1);
    p2p.recv_async(destination, bytes, dst_stream);
    p2p.send_async(source, bytes, src_stream);

    std::atomic<bool> started {false};
    std::atomic<bool> returned {false};
    std::thread waiter([&] {
        started.store(true, std::memory_order_release);
        p2p.wait_recv();
        returned.store(true, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool returned_while_blocked = returned.load(std::memory_order_acquire);
    release.store(true, std::memory_order_release);
    waiter.join();
    p2p.wait_send();

    EXPECT_FALSE(returned_while_blocked) << "wait_recv returned before the peer copy completed";

    ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
    std::vector<float> received(kCount, 0.0f);
    ASSERT_EQ(cudaMemcpy(received.data(), destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(received, expected);

    ASSERT_EQ(cudaStreamDestroy(dst_stream), cudaSuccess);
    ASSERT_EQ(cudaFree(destination), cudaSuccess);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(src_stream), cudaSuccess);
    ASSERT_EQ(cudaFree(source), cudaSuccess);
    (void)cudaGetLastError();
}

TEST(PipelineCommMonitorTest, StalledStreamBecomesUnhealthyWithoutAnErrorCallback) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "CUDA not available";
    }

    std::atomic<bool> release {false};
    if (cudaStreamAddCallback(stream, block_stream_callback, &release, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaStreamDestroy(stream);
        GTEST_SKIP() << "cudaStreamAddCallback is unavailable";
    }

    auto& monitor = nova::comm::HealthMonitor::instance();
    monitor.stop();
    monitor.set_check_interval(std::chrono::milliseconds(1));
    monitor.set_timeout_threshold(std::chrono::seconds(0));
    monitor.set_stall_confirmations(1);
    monitor.set_error_callback(nullptr);

    int comm_marker = 0;
    monitor.register_comm(&comm_marker, stream);
    monitor.start();

    bool became_unhealthy = false;
    for (int attempt = 0; attempt < 500; ++attempt) {
        const auto status = monitor.get_status(&comm_marker);
        if (status && !status->is_healthy && status->is_stalled) {
            became_unhealthy = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    release.store(true, std::memory_order_release);
    monitor.stop();
    monitor.unregister_comm(&comm_marker);
    monitor.set_check_interval(std::chrono::milliseconds(1000));
    monitor.set_timeout_threshold(std::chrono::seconds(60));
    monitor.set_stall_confirmations(3);
    (void)cudaStreamSynchronize(stream);
    (void)cudaStreamDestroy(stream);
    (void)cudaGetLastError();

    EXPECT_TRUE(became_unhealthy) << "health state must update even when no error callback is registered";
}
