#include <cuda_runtime.h>
#include <cublas_v2.h>

/**
 * @file distributed_ops_test.cu
 * @brief Tests for multi-GPU distributed operations (all-reduce, broadcast, all-gather, barrier).
 *
 * Multi-GPU cases run via the thread-per-rank harness; single-GPU fallback cases verify
 * the code path on single-GPU CI runners.
 */

#include <gtest/gtest.h>

#include "cuda/distributed/reduce.h"
#include "cuda/distributed/broadcast.h"
#include "cuda/distributed/all_gather.h"
#include "cuda/distributed/barrier.h"
#include "cuda/distributed/common.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "cuda/device/error.h"
#include "cuda/nccl/nccl_context.h"

#include "distributed_test_common.h"

using namespace cuda::distributed;
using namespace cuda::mesh;

// Thread-per-rank harness (RankBarrier + run_per_rank) lives in distributed_test_common.h;
// its bounded barrier fails with RankBarrierTimeout instead of hanging.
using cuda::distributed::test::RankBarrierTimeout;
using cuda::distributed::test::run_per_rank;

namespace {

    void fill_linear(float* data, size_t count, float base) {
        for (size_t i = 0; i < count; ++i) {
            data[i] = base + static_cast<float>(i);
        }
    }

    bool arrays_near(const float* a, const float* b, size_t count, float tol = 1e-3f) {
        for (size_t i = 0; i < count; ++i) {
            if (std::abs(a[i] - b[i]) > tol) {
                return false;
            }
        }
        return true;
    }

    // Gate + NCCL bootstrap for multi-GPU tests: true when >=2 GPUs, NCCL build, and shared
    // NcclContext is initialized (self-healing a broken context first). GTEST_SKIP must be
    // issued by callers.
    bool multigpu_nccl_ready() {
        if (DeviceMesh::instance().device_count() < 2) {
            return false;
        }
        const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
        if (nccl_env == nullptr || std::string(nccl_env) != "1") {
            return false;
        }
        auto& ctx = cuda::nccl::NcclContext::instance();
        try {
            ctx.initialize();
        } catch (const std::exception&) {
            return false;
        }
        return cuda::distributed::test::heal_and_ready(ctx);
    }

}  // namespace

// Test fixtures

class DistributedReduceTest : public ::testing::Test {
protected:
    void SetUp() override { DeviceMesh::instance().initialize(); }
};

class DistributedBroadcastTest : public ::testing::Test {
protected:
    void SetUp() override { DeviceMesh::instance().initialize(); }
};

class DistributedAllGatherTest : public ::testing::Test {
protected:
    void SetUp() override { DeviceMesh::instance().initialize(); }
};

class MeshBarrierTest : public ::testing::Test {
protected:
    void SetUp() override { DeviceMesh::instance().initialize(); }
};

// DistributedReduce tests

TEST_F(DistributedReduceTest, NeedsMultiGpu) {
    int device_count = DeviceMesh::instance().device_count();
    EXPECT_EQ(DistributedReduce::needs_multi_gpu(), device_count > 1);
}

TEST_F(DistributedReduceTest, SingleGpuFallback) {
    auto& mesh = DeviceMesh::instance();
    int n = mesh.device_count();

    if (n > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 256;
    std::vector<float> h_send(count, 1.0f);
    std::vector<float> h_expected(count, 1.0f);

    cuda::memory::Buffer<float> d_send(count);
    cuda::memory::Buffer<float> d_recv(count);

    d_send.copy_from(h_send.data(), count);

    DistributedReduce::all_reduce(d_send.data(), d_recv.data(), count, ReductionOp::Sum);

    std::vector<float> h_result(count);
    d_recv.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], h_expected[i]);
    }
}

TEST_F(DistributedReduceTest, SingleGpuMin) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 128;
    std::vector<float> h_send(count, 5.0f);
    std::vector<float> h_expected(count, 5.0f);

    cuda::memory::Buffer<float> d_send(count);
    cuda::memory::Buffer<float> d_recv(count);

    d_send.copy_from(h_send.data(), count);

    DistributedReduce::all_reduce(d_send.data(), d_recv.data(), count, ReductionOp::Min);

    std::vector<float> h_result(count);
    d_recv.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], h_expected[i]);
    }
}

TEST_F(DistributedReduceTest, SingleGpuMax) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 128;
    std::vector<float> h_send(count, 3.0f);
    std::vector<float> h_expected(count, 3.0f);

    cuda::memory::Buffer<float> d_send(count);
    cuda::memory::Buffer<float> d_recv(count);

    d_send.copy_from(h_send.data(), count);

    DistributedReduce::all_reduce(d_send.data(), d_recv.data(), count, ReductionOp::Max);

    std::vector<float> h_result(count);
    d_recv.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], h_expected[i]);
    }
}

// DistributedBroadcast tests

TEST_F(DistributedBroadcastTest, SingleGpuFallback) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 256;
    std::vector<float> h_data(count, 7.0f);

    cuda::memory::Buffer<float> d_data(count);
    d_data.copy_from(h_data.data(), count);

    DistributedBroadcast::broadcast(d_data.data(), count, 0);

    std::vector<float> h_result(count);
    d_data.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], 7.0f);
    }
}

TEST_F(DistributedBroadcastTest, SingleGpuBroadcastNonRoot) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 100;
    std::vector<float> h_data(count, 42.0f);

    cuda::memory::Buffer<float> d_data(count);
    d_data.copy_from(h_data.data(), count);

    // Single GPU, root doesn't matter
    DistributedBroadcast::broadcast(d_data.data(), count, 5);

    std::vector<float> h_result(count);
    d_data.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], 42.0f);
    }
}

// DistributedAllGather tests

TEST_F(DistributedAllGatherTest, SingleGpuFallback) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 128;
    std::vector<float> h_send(count, 5.0f);

    cuda::memory::Buffer<float> d_send(count);
    cuda::memory::Buffer<float> d_recv(count);

    d_send.copy_from(h_send.data(), count);

    DistributedAllGather::all_gather(d_send.data(), d_recv.data(), count);

    std::vector<float> h_result(count);
    d_recv.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], 5.0f);
    }
}

TEST_F(DistributedAllGatherTest, SingleGpuDataPreserved) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    const size_t count = 64;
    std::vector<float> h_send(count);
    for (size_t i = 0; i < count; ++i) {
        h_send[i] = static_cast<float>(i);
    }

    cuda::memory::Buffer<float> d_send(count);
    cuda::memory::Buffer<float> d_recv(count);

    d_send.copy_from(h_send.data(), count);

    DistributedAllGather::all_gather(d_send.data(), d_recv.data(), count);

    std::vector<float> h_result(count);
    d_recv.copy_to(h_result.data(), count);

    for (size_t i = 0; i < count; ++i) {
        EXPECT_FLOAT_EQ(h_result[i], static_cast<float>(i));
    }
}

// MeshBarrier tests

TEST_F(MeshBarrierTest, SingleGpuBarrier) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    MeshBarrier barrier;
    EXPECT_NO_THROW(barrier.synchronize());
}

TEST_F(MeshBarrierTest, NoDeadlock) {
    auto& mesh = DeviceMesh::instance();
    int n = mesh.device_count();

    // Verifies no deadlock: 10 back-to-back barriers with every rank entering each one; on
    // multi-GPU each rank is an NCCL collective participant.
    MeshBarrier barrier;

    if (n <= 1) {
        for (int iteration = 0; iteration < 10; ++iteration) {
            EXPECT_NO_THROW(barrier.synchronize());
        }
        return;
    }

    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }

    run_per_rank(n, [&](int) {
        for (int iteration = 0; iteration < 10; ++iteration) {
            barrier.synchronize();
        }
    });
}

TEST_F(MeshBarrierTest, AsyncBarrier) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    MeshBarrier barrier;
    cudaStream_t stream;

    CUDA_CHECK(cudaStreamCreate(&stream));
    EXPECT_NO_THROW(barrier.synchronize_async(stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_F(MeshBarrierTest, IsBarriering) {
    auto& mesh = DeviceMesh::instance();
    if (mesh.device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    MeshBarrier barrier;
    EXPECT_FALSE(barrier.is_barriering());
}

// MeshStreams tests

TEST(MeshStreamsTest, Singleton) {
    auto& instance1 = MeshStreams::instance();
    auto& instance2 = MeshStreams::instance();
    EXPECT_EQ(&instance1, &instance2);
}

TEST(MeshStreamsTest, SingleGpuInitialization) {
    MeshStreams& streams = MeshStreams::instance();

    streams.initialize(1);

    EXPECT_TRUE(streams.initialized());
    EXPECT_EQ(streams.device_count(), 1);

    EXPECT_NE(streams.get_stream(0), nullptr);
    EXPECT_NE(streams.get_event(0), nullptr);
}

// DeviceMesh integration test

TEST(DeviceMeshIntegration, MultiGpuAvailable) {
    auto& mesh = DeviceMesh::instance();
    mesh.initialize();

    int n = mesh.device_count();
    EXPECT_GE(n, 1);

    if (n > 1) {
        EXPECT_TRUE(mesh.can_access_peer(0, 0));  // Self access always works

        // Check that at least some peer access exists
        bool has_any_peer_access = false;
        for (int i = 0; i < n && !has_any_peer_access; ++i) {
            for (int j = i + 1; j < n && !has_any_peer_access; ++j) {
                if (mesh.can_access_peer(i, j)) {
                    has_any_peer_access = true;
                }
            }
        }
        // Systems without P2P support may return false; the fallback path handles it.
    }
}

// MeshBarrier multi-GPU tests: assert rendezvous semantics — a rank is not released
// until every rank has reached the barrier.

// Rendezvous check shared by the barrier tests: each rank sets reached[d] before
// entering; after the barrier every rank asserts all reached[] flags are set.
// released[d] is set only after that check passes.
TEST_F(MeshBarrierTest, MultiGpu_BarrierRendezvous) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int n = DeviceMesh::instance().device_count();

    std::vector<std::atomic<bool>> reached(n);
    std::vector<std::atomic<bool>> released(n);
    for (int d = 0; d < n; ++d) {
        reached[d].store(false);
        released[d].store(false);
    }

    run_per_rank(n, [&](int d) {
        // Stagger rank arrival (rank d sleeps d*15ms); a correct barrier still waits for
        // the slow rank.
        if (d > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(d * 15));
        }
        reached[d].store(true, std::memory_order_release);

        MeshBarrier barrier;
        EXPECT_NO_THROW(barrier.synchronize());

        // Rendezvous assertion: every rank must have reached the barrier.
        for (int r = 0; r < n; ++r) {
            EXPECT_TRUE(reached[r].load(std::memory_order_acquire)) << "rank " << d << " released before rank " << r << " reached the barrier";
        }
        released[d].store(true, std::memory_order_release);
    });

    // All ranks must eventually release (no deadlock).
    for (int d = 0; d < n; ++d) {
        EXPECT_TRUE(released[d].load()) << "rank " << d << " never released";
    }
}

// Async variant: each rank posts the barrier on its own stream and synchronizes it
// before the rendezvous check.
TEST_F(MeshBarrierTest, MultiGpu_SynchronizeAsyncRendezvous) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int n = DeviceMesh::instance().device_count();

    std::vector<std::atomic<bool>> reached(n);
    std::vector<std::atomic<bool>> released(n);
    for (int d = 0; d < n; ++d) {
        reached[d].store(false);
        released[d].store(false);
    }

    run_per_rank(n, [&](int d) {
        if (d > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(d * 15));
        }
        reached[d].store(true, std::memory_order_release);

        MeshBarrier barrier;
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        EXPECT_NO_THROW(barrier.synchronize_async(stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamDestroy(stream));

        for (int r = 0; r < n; ++r) {
            EXPECT_TRUE(reached[r].load(std::memory_order_acquire)) << "rank " << d << " (synchronize_async) released before rank " << r << " reached";
        }
        released[d].store(true, std::memory_order_release);
    });

    for (int d = 0; d < n; ++d) {
        EXPECT_TRUE(released[d].load()) << "rank " << d << " never released";
    }
}

// On multi-GPU, synchronize_devices() accepts only the full NCCL group; a proper
// subset must throw rather than silently device-sync.
TEST_F(MeshBarrierTest, MultiGpu_SynchronizeSubsetThrows) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int n = DeviceMesh::instance().device_count();

    std::vector<int> subset = {0};
    run_per_rank(n, [&](int) {
        MeshBarrier barrier;
        EXPECT_THROW(barrier.synchronize_devices(subset), cuda::nccl::NcclException);
    });
}

// Same rendezvous check through synchronize_devices() on the full mesh.
TEST_F(MeshBarrierTest, MultiGpu_SynchronizeDevicesRendezvous) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int n = DeviceMesh::instance().device_count();

    std::vector<int> devices(n);
    for (int d = 0; d < n; ++d) {
        devices[d] = d;
    }
    std::vector<std::atomic<bool>> reached(n);
    std::vector<std::atomic<bool>> released(n);
    for (int d = 0; d < n; ++d) {
        reached[d].store(false);
        released[d].store(false);
    }

    run_per_rank(n, [&](int d) {
        if (d > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(d * 15));
        }
        reached[d].store(true, std::memory_order_release);

        MeshBarrier barrier;
        EXPECT_NO_THROW(barrier.synchronize_devices(devices));

        for (int r = 0; r < n; ++r) {
            EXPECT_TRUE(reached[r].load(std::memory_order_acquire)) << "rank " << d << " (synchronize_devices) released before rank " << r << " reached";
        }
        released[d].store(true, std::memory_order_release);
    });

    for (int d = 0; d < n; ++d) {
        EXPECT_TRUE(released[d].load()) << "rank " << d << " never released";
    }
}

// DistributedReduce: each rank contributes base (r+1) plus i; every rank must end
// with the group sum n(n+1)/2 + n*i.
TEST_F(DistributedReduceTest, MultiGpu_AllReduceDistinctData) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int device_count = DeviceMesh::instance().device_count();
    const size_t count = 64;
    std::vector<std::vector<float>> h_results(device_count, std::vector<float>(count));
    run_per_rank(device_count, [&](int d) {
        std::vector<float> h_send(count);
        fill_linear(h_send.data(), count, static_cast<float>(d + 1));
        cuda::memory::Buffer<float> d_send(count);
        cuda::memory::Buffer<float> d_recv(count);
        d_send.copy_from(h_send.data(), count);

        DistributedReduce::all_reduce(d_send.data(), d_recv.data(), count, ReductionOp::Sum);

        d_recv.copy_to(h_results[d].data(), count);
    });

    // Expected group sum for element i: sum_{r=0..n-1}((r+1)+i) = n(n+1)/2 + n*i.
    std::vector<float> h_expected(count);
    for (size_t i = 0; i < count; ++i) {
        h_expected[i] = static_cast<float>(device_count * (device_count + 1) / 2) + static_cast<float>(device_count) * static_cast<float>(i);
    }
    for (int rank = 0; rank < device_count; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(h_results[rank].data(), h_expected.data(), count)) << "all-reduce result on rank " << rank << " != group sum";
    }
}

TEST_F(DistributedReduceTest, MultiGpu_AllReduceInPlace) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int device_count = DeviceMesh::instance().device_count();
    const size_t count = 32;
    std::vector<std::vector<float>> h_results(device_count, std::vector<float>(count));
    run_per_rank(device_count, [&](int d) {
        std::vector<float> h_send(count);
        fill_linear(h_send.data(), count, static_cast<float>(d + 1));
        cuda::memory::Buffer<float> d_buf(count);
        d_buf.copy_from(h_send.data(), count);

        DistributedReduce::all_reduce(d_buf.data(), d_buf.data(), count, ReductionOp::Sum);

        d_buf.copy_to(h_results[d].data(), count);
    });

    std::vector<float> h_expected(count);
    for (size_t i = 0; i < count; ++i) {
        h_expected[i] = static_cast<float>(device_count * (device_count + 1) / 2) + static_cast<float>(device_count) * static_cast<float>(i);
    }
    for (int rank = 0; rank < device_count; ++rank) {
        SCOPED_TRACE("in-place rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(h_results[rank].data(), h_expected.data(), count)) << "in-place all-reduce result on rank " << rank << " != group sum";
    }
}

// DistributedAllGather: each rank contributes distinct data; every rank receives blocks
// concatenated in rank order.
TEST_F(DistributedAllGatherTest, MultiGpu_AllGatherDistinctData) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int device_count = DeviceMesh::instance().device_count();
    const size_t count = 64;
    std::vector<std::vector<float>> h_results(device_count, std::vector<float>(count * device_count));
    run_per_rank(device_count, [&](int d) {
        std::vector<float> h_send(count);
        fill_linear(h_send.data(), count, static_cast<float>(d + 1));
        cuda::memory::Buffer<float> d_send(count);
        cuda::memory::Buffer<float> d_recv(count * device_count);
        d_send.copy_from(h_send.data(), count);

        DistributedAllGather::all_gather(d_send.data(), d_recv.data(), count);

        d_recv.copy_to(h_results[d].data(), count * device_count);
    });

    // Expected gather: block r holds (r+1)+i.
    for (int rank = 0; rank < device_count; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        for (int r = 0; r < device_count; ++r) {
            for (size_t i = 0; i < count; ++i) {
                const float expect = static_cast<float>(r + 1) + static_cast<float>(i);
                if (std::abs(h_results[rank][r * count + i] - expect) > 1e-3f) {
                    FAIL() << "all-gather on rank " << rank << ": block " << r << " elem " << i << " = " << h_results[rank][r * count + i] << " expected " << expect;
                }
            }
        }
    }
}

// DistributedBroadcast: root's data must reach every rank.
TEST_F(DistributedBroadcastTest, MultiGpu_BroadcastDistinctData) {
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "Requires >= 2 GPUs with NCCL_TESTS_AVAILABLE=1";
    }
    const int device_count = DeviceMesh::instance().device_count();
    const size_t count = 64;
    const float root_value = 7.0f;
    std::vector<std::vector<float>> h_results(device_count, std::vector<float>(count));
    run_per_rank(device_count, [&](int d) {
        std::vector<float> h_data(count);
        fill_linear(h_data.data(), count, static_cast<float>(d + 1));
        if (d == 0) {
            std::fill(h_data.begin(), h_data.end(), root_value);
        }
        cuda::memory::Buffer<float> d_data(count);
        d_data.copy_from(h_data.data(), count);

        DistributedBroadcast::broadcast(d_data.data(), count, 0);

        d_data.copy_to(h_results[d].data(), count);
    });

    for (int rank = 0; rank < device_count; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        for (size_t i = 0; i < count; ++i) {
            if (std::abs(h_results[rank][i] - root_value) > 1e-3f) {
                FAIL() << "broadcast on rank " << rank << ": elem " << i << " = " << h_results[rank][i] << " expected " << root_value;
            }
        }
    }
}

TEST_F(DistributedReduceTest, SingleGpuRejectsUnsupportedDtypeAndNullPointers) {
    if (DeviceMesh::instance().device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    cuda::memory::Buffer<float> send(4);
    cuda::memory::Buffer<float> recv(4);
    EXPECT_THROW(DistributedReduce::all_reduce(send.data(), recv.data(), 4, ReductionOp::Sum, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedReduce::all_reduce_async(send.data(), recv.data(), 4, ReductionOp::Sum, nullptr, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedReduce::all_reduce(nullptr, recv.data(), 4, ReductionOp::Sum), std::invalid_argument);
    EXPECT_THROW(DistributedReduce::all_reduce(send.data(), nullptr, 4, ReductionOp::Sum), std::invalid_argument);
    EXPECT_NO_THROW(DistributedReduce::all_reduce(nullptr, nullptr, 0, ReductionOp::Sum));
}

TEST_F(DistributedAllGatherTest, SingleGpuRejectsUnsupportedDtypeAndNullPointers) {
    if (DeviceMesh::instance().device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    cuda::memory::Buffer<float> send(4);
    cuda::memory::Buffer<float> recv(4);
    EXPECT_THROW(DistributedAllGather::all_gather(send.data(), recv.data(), 4, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedAllGather::all_gather_async(send.data(), recv.data(), 4, nullptr, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedAllGather::all_gather(nullptr, recv.data(), 4), std::invalid_argument);
    EXPECT_THROW(DistributedAllGather::all_gather(send.data(), nullptr, 4), std::invalid_argument);
    EXPECT_NO_THROW(DistributedAllGather::all_gather(nullptr, nullptr, 0));
}

TEST_F(DistributedBroadcastTest, SingleGpuRejectsUnsupportedDtypeAndNullData) {
    if (DeviceMesh::instance().device_count() > 1) {
        GTEST_SKIP() << "Requires single GPU";
    }

    cuda::memory::Buffer<float> data(4);
    EXPECT_THROW(DistributedBroadcast::broadcast(data.data(), 4, 0, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedBroadcast::broadcast_async(data.data(), 4, 0, nullptr, CUDA_C_64F), std::invalid_argument);
    EXPECT_THROW(DistributedBroadcast::broadcast(nullptr, 4, 0), std::invalid_argument);
    EXPECT_NO_THROW(DistributedBroadcast::broadcast(nullptr, 0, 0));
}

// Each MultiGpu_* data-op test posts a genuine per-rank NCCL collective from one
// thread per device.
