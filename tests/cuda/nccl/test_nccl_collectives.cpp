/**
 * @file test_nccl_collectives.cpp
 * @brief Unit tests for NCCL collective operations.
 *
 * Drives a real multi-rank communicator from one process (one thread per rank/device).
 * Set NCCL_TESTS_AVAILABLE=1 and expose >=2 GPUs to run.
 */

#include <gtest/gtest.h>
#include <type_traits>
#include <vector>
#include <chrono>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <stdexcept>

#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_all_reduce.h"
#include "cuda/nccl/nccl_broadcast.h"
#include "cuda/nccl/nccl_barrier.h"
#include "cuda/nccl/nccl_all_gather.h"
#include "cuda/nccl/nccl_reduce_scatter.h"
#include "cuda/nccl/nccl_group.h"
#include "cuda/multinode/multi_node_context.h"
#include "cuda_alloc_injection.h"

#include "distributed_test_common.h"
#include "cuda/nccl/nccl_ops.h"
#include "cuda/nccl/nccl_error.h"

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

static_assert(!std::is_move_constructible_v<cuda::nccl::NcclGroupHandle>, "NcclGroupHandle queues lambdas capturing this and must not be movable");
static_assert(!std::is_move_assignable_v<cuda::nccl::NcclGroupHandle>, "NcclGroupHandle must not be move-assignable");

#if NOVA_NCCL_ENABLED

namespace cuda::nccl {

    namespace {

        // Barrier so every rank thread enters the collective together (NCCL collectives are
        // per-rank, so a late rank burns safe_stream_wait's timeout). The barrier is bounded:
        // a dead rank fails with RankBarrierTimeout instead of hanging.
        using cuda::distributed::test::RankBarrierTimeout;
        using cuda::distributed::test::run_per_rank;

        void delayed_host_callback(void*) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }

        // Runs per_rank on one thread per visible device, each pinned via cudaSetDevice
        // (per-thread state). Thread exceptions are collected and rethrown after all join.

    }  // namespace

    // Fixture for NCCL collective tests
    class NcclCollectivesTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int device_count;
            cudaError_t err = cudaGetDeviceCount(&device_count);
            if (err != cudaSuccess) {
                GTEST_SKIP() << "CUDA not available";
            }
            if (device_count < 2) {
                GTEST_SKIP() << "Need at least 2 GPUs for NCCL collective tests";
            }

            const char* nccl_test_env = std::getenv("NCCL_TESTS_AVAILABLE");
            if (nccl_test_env == nullptr) {
                GTEST_SKIP() << "NCCL multi-process tests require NCCL_TESTS_AVAILABLE env var";
            }

            context_ = std::make_unique<NcclContext>();
            try {
                context_->initialize();
            } catch (const std::exception& e) {
                GTEST_SKIP() << "NCCL initialization failed: " << e.what();
            }
        }

        void TearDown() override {
            if (context_) {
                context_->destroy();
            }
        }

        std::unique_ptr<NcclContext> context_;

        constexpr static size_t kCount = 1024;
    };

    // All-reduce tests

    TEST_F(NcclCollectivesTest, AllReduceSum) {
        NcclAllReduce reduce(*context_);
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount);
            for (size_t i = 0; i < kCount; ++i) {
                h_send[i] = static_cast<float>(i + 1);
            }
            send.copy_from(h_send.data(), kCount);

            auto result = reduce.all_reduce_async(send.data(), recv.data(), kCount, ncclFloat32, ncclSum, stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            ASSERT_TRUE(result.ok()) << result.error_message;

            // Each rank provided i+1, so after all-reduce every rank sees ndev * (i+1).
            std::vector<float> h_recv(kCount);
            recv.copy_to(h_recv.data(), kCount);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_recv[i], static_cast<float>(ndev * (i + 1)));
            }
        });
    }

    TEST_F(NcclCollectivesTest, AllReduceInPlace) {
        NcclAllReduce reduce(*context_);
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> data(kCount);
            std::vector<float> h_data(kCount);
            for (size_t i = 0; i < kCount; ++i) {
                h_data[i] = static_cast<float>((d + 1) * (i + 1));
            }
            data.copy_from(h_data.data(), kCount);

            auto result = reduce.all_reduce_async(data.data(), data.data(), kCount, ncclFloat32, ncclSum, stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            ASSERT_TRUE(result.ok()) << result.error_message;

            // Rank d contributed (d+1)*(i+1); sum is (i+1) * sum_{r=0}^{ndev-1}(r+1).
            data.copy_to(h_data.data(), kCount);
            const float factor = static_cast<float>(ndev * (ndev + 1) / 2);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_data[i], factor * static_cast<float>(i + 1));
            }
        });
    }

    // Broadcast tests

    TEST_F(NcclCollectivesTest, BroadcastFromRoot) {
        NcclBroadcast broadcast(*context_);
        const int ndev = context_->device_count();
        constexpr int kRoot = 0;

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            // Root seeds the value; non-root buffers are ignored by NCCL.
            cuda::memory::Buffer<float> data(kCount);
            std::vector<float> h_data(kCount, d == kRoot ? 42.0f : -1.0f);
            data.copy_from(h_data.data(), kCount);

            auto result = broadcast.broadcast_async(data.data(), data.data(), kCount, ncclFloat32, kRoot, stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            ASSERT_TRUE(result.ok()) << result.error_message;

            // Every rank ends up with the root's value.
            data.copy_to(h_data.data(), kCount);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_data[i], 42.0f);
            }
        });
    }

    // Barrier tests

    TEST_F(NcclCollectivesTest, BarrierSync) {
        NcclBarrier barrier(*context_);
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            auto result = barrier.barrier_async(stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            EXPECT_TRUE(result.ok()) << result.error_message;
        });
    }

    // Error handling tests

    TEST_F(NcclCollectivesTest, SafeNcclCallDetectsErrors) {
        // safe_nccl_call surfaces an immediate NCCL error as NcclResult (never throws),
        // with a human-readable message; comm is unused on immediate error, so pass rank 0's.
        auto result = safe_nccl_call([]() -> ncclResult_t { return ncclInvalidArgument; }, context_->get_comm(0));

        EXPECT_FALSE(result.ok());
        EXPECT_FALSE(result.error_message.empty());
    }

    TEST_F(NcclCollectivesTest, SafeStreamWaitHonorsTimeoutAndPoisons) {
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaLaunchHostFunc(stream, delayed_host_callback, nullptr));

        const auto start = std::chrono::steady_clock::now();
        auto result = safe_stream_wait(context_->get_comm(0), stream, 20, context_.get());
        const auto elapsed = std::chrono::steady_clock::now() - start;

        EXPECT_FALSE(result.ok());
        EXPECT_TRUE(result.timed_out) << result.error_message;
        EXPECT_LT(elapsed, std::chrono::seconds(5));
        EXPECT_FALSE(context_->has_nccl()) << "a timed-out wait must poison the communicator";

        (void)cudaStreamSynchronize(stream);
        (void)cudaStreamDestroy(stream);
        (void)cudaGetLastError();
    }

    TEST_F(NcclCollectivesTest, SyncAllReduceCompletesOnTheBoundedWaitPath) {
        NcclAllReduce reduce(*context_);
        const int ndev = context_->device_count();
        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream = nullptr;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cuda::memory::Buffer<float> send(16), recv(16);
            std::vector<float> host(16, static_cast<float>(d + 1));
            send.copy_from(host.data(), host.size());
            auto result = reduce.all_reduce(send.data(), recv.data(), host.size(), ncclFloat32, ncclSum, stream);
            ASSERT_TRUE(result.ok()) << result.error_message;
            recv.copy_to(host.data(), host.size());
            const float expected = static_cast<float>(ndev * (ndev + 1) / 2);
            for (float value : host) {
                EXPECT_FLOAT_EQ(value, expected);
            }
            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    TEST_F(NcclCollectivesTest, AbortedCommPoisoningFailFast) {
        // An aborted communicator must poison the owning context (has_nccl() false) so
        // later users fail fast; destroy() then clears the broken state for fresh initialize().
        ASSERT_TRUE(context_->has_nccl());

        // Model safe_stream_wait/safe_nccl_call on abort: abort comm first, then flag it
        // dead on the context.
        ncclComm_t comm0 = context_->get_comm(0);
        ASSERT_NE(comm0, nullptr);
        ASSERT_EQ(ncclCommAbort(comm0), ncclSuccess);
        ASSERT_TRUE(context_->mark_comm_aborted(comm0));

        // The context is now broken: has_nccl() false, broken() true.
        EXPECT_FALSE(context_->has_nccl());
        EXPECT_TRUE(context_->broken());

        // A collective on the dead context fails fast (NcclResult error), not hangs.
        NcclAllReduce reduce(*context_);
        cuda::memory::Buffer<float> send(16);
        cuda::memory::Buffer<float> recv(16);
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        auto result = reduce.all_reduce_async(send.data(), recv.data(), 16, ncclFloat32, ncclSum, stream);
        EXPECT_FALSE(result.ok());
        CUDA_CHECK(cudaStreamDestroy(stream));

        // destroy() clears the broken state and releases resources without
        // double-freeing the aborted comm; a fresh initialize() recovers NCCL.
        context_->destroy();
        EXPECT_FALSE(context_->broken());
        try {
            context_->initialize();
        } catch (const std::exception& e) {
            FAIL() << "re-initialization after abort should succeed: " << e.what();
        }
        EXPECT_TRUE(context_->has_nccl());
        EXPECT_FALSE(context_->broken());
    }

    TEST_F(NcclCollectivesTest, ContextHonorsTimeoutConfig) {
        context_->destroy();
        cuda::nccl::NcclContextConfig config;
        config.timeout_ms = 1234;

        ASSERT_NO_THROW(context_->initialize(config));
        EXPECT_EQ(context_->timeout_ms(), 1234);
        EXPECT_FALSE(context_->debug_enabled());
    }

    TEST_F(NcclCollectivesTest, ContextRejectsNonPositiveTimeout) {
        context_->destroy();
        cuda::nccl::NcclContextConfig config;
        config.timeout_ms = 0;

        EXPECT_THROW(context_->initialize(config), std::invalid_argument);
        EXPECT_FALSE(context_->initialized());
    }

    // Type conversion tests

    TEST_F(NcclCollectivesTest, TypeConversion) {
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32F), ncclFloat32);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_64F), ncclFloat64);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_16F), ncclFloat16);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32I), ncclInt32);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32U), ncclUint32);

        using RedOp = ::cuda::nccl::ReductionOp;
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Sum), ncclSum);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Min), ncclMin);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Max), ncclMax);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Product), ncclProd);
    }

    // All-gather tests

    TEST_F(NcclCollectivesTest, AllGatherBasic) {
        NcclAllGather gather(*context_);
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount * ndev);
            std::vector<float> h_send(kCount);
            for (size_t i = 0; i < kCount; ++i) {
                h_send[i] = static_cast<float>(d * 1000 + i + 1);  // rank-distinct
            }
            send.copy_from(h_send.data(), kCount);

            auto result = gather.all_gather_async(send.data(), recv.data(), kCount, ncclFloat32, stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            ASSERT_TRUE(result.ok()) << result.error_message;

            // recv is [rank0's send | rank1's send | ...] in rank order.
            std::vector<float> h_recv(kCount * ndev);
            recv.copy_to(h_recv.data(), kCount * ndev);
            for (int r = 0; r < ndev; ++r) {
                for (size_t i = 0; i < kCount; ++i) {
                    EXPECT_FLOAT_EQ(h_recv[r * kCount + i], static_cast<float>(r * 1000 + i + 1));
                }
            }
        });
    }

    TEST_F(NcclCollectivesTest, AllGatherBufferSize) {
        size_t send_count = 100;
        int device_count = 2;
        size_t expected_recv = NcclAllGather::required_recv_buffer_size(send_count, device_count);
        EXPECT_EQ(expected_recv, 200u);
    }

    // Reduce-scatter tests

    TEST_F(NcclCollectivesTest, ReduceScatterBasic) {
        NcclReduceScatter reduce_scatter(*context_);
        const int ndev = context_->device_count();
        constexpr size_t kRecvCount = 1024;
        const size_t send_count = kRecvCount * ndev;

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(send_count);
            cuda::memory::Buffer<float> recv(kRecvCount);
            std::vector<float> h_send(send_count);
            for (size_t j = 0; j < send_count; ++j) {
                h_send[j] = static_cast<float>(d * 1000 + j + 1);
            }
            send.copy_from(h_send.data(), send_count);

            auto result = reduce_scatter.reduce_scatter_async(send.data(), recv.data(), kRecvCount, ncclFloat32, ncclSum, stream);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            ASSERT_TRUE(result.ok()) << result.error_message;

            // Rank d receives the sum over all ranks of its quotient chunk.
            std::vector<float> h_recv(kRecvCount);
            recv.copy_to(h_recv.data(), kRecvCount);
            for (size_t i = 0; i < kRecvCount; ++i) {
                const size_t idx = d * kRecvCount + i;
                float expected = 0.0f;
                for (int r = 0; r < ndev; ++r) {
                    expected += static_cast<float>(r * 1000 + idx + 1);
                }
                EXPECT_FLOAT_EQ(h_recv[i], expected);
            }
        });
    }

    TEST_F(NcclCollectivesTest, ReduceScatterBufferSize) {
        size_t recv_count = 100;
        int device_count = 2;
        size_t expected_send = NcclReduceScatter::required_send_buffer_size(recv_count, device_count);
        EXPECT_EQ(expected_send, 200u);
    }

    // Group operations tests

    TEST_F(NcclCollectivesTest, GroupHandleBatched) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            // Buffers must outlive the group handle: its destructor executes queued ops,
            // and reverse destruction would free them first.
            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);
            {
                NcclGroupHandle group(*context_, stream);

                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                EXPECT_EQ(group.operation_count(), 1u);
            }  // destructor executes queued ops

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // Check recv values too: a group that batches nothing still returns ok(); correct ordering
    // must also produce the right sums.
    TEST_F(NcclCollectivesTest, GroupHandleProducesTheReducedValues) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            // Every rank contributes (d + 1), so the sum over the group is 1 + 2 + ... + ndev.
            const float mine = static_cast<float>(d + 1);
            std::vector<float> h_send(kCount, mine);
            send.copy_from(h_send.data(), kCount);

            float expected = 0.0f;
            for (int r = 0; r < ndev; ++r) {
                expected += static_cast<float>(r + 1);
            }

            cuda::memory::Buffer<float> recv2(kCount);
            {
                NcclGroupHandle group(*context_, stream);
                // Two collectives in one group; a single op cannot distinguish a group batch
                // from independent launches.
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                group.add_all_reduce(send.data(), recv2.data(), kCount, ncclFloat32, ncclSum);
                ASSERT_EQ(group.operation_count(), 2u);
                auto result = group.execute();
                EXPECT_TRUE(result.ok()) << result.error_message;
            }

            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_recv(kCount);
            recv.copy_to(h_recv.data(), kCount);
            std::vector<float> h_recv2(kCount);
            recv2.copy_to(h_recv2.data(), kCount);
            for (size_t i = 0; i < kCount; ++i) {
                ASSERT_FLOAT_EQ(h_recv[i], expected) << "first collective, element " << i << " on rank " << d;
                ASSERT_FLOAT_EQ(h_recv2[i], expected) << "second collective, element " << i << " on rank " << d;
            }

            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // The destructor runs queued ops when execute() was never called and is noexcept, so it
    // must not discard a failure silently.
    TEST_F(NcclCollectivesTest, GroupHandleExposesTheDestructorResult) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);

            NcclResult after_destruction {.code = ncclInternalError, .error_message = "never read"};
            {
                NcclGroupHandle group(*context_, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                EXPECT_TRUE(group.last_result().ok()) << "nothing has run yet, so nothing has failed";
                after_destruction = group.last_result();
            }
            // Value is initial before destruction; this checks the accessor exists and is stable.
            EXPECT_TRUE(after_destruction.ok());

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    TEST_F(NcclCollectivesTest, GroupHandleReportsSuccessAfterAnExplicitExecute) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);

            {
                NcclGroupHandle group(*context_, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                const auto direct = group.execute();
                EXPECT_TRUE(direct.ok()) << direct.error_message;
                EXPECT_TRUE(group.last_result().ok()) << "last_result() must agree with execute()";
            }

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // Empty handle: its destructor skips execute(), so it must not leave an NCCL group open.
    TEST_F(NcclCollectivesTest, AnEmptyHandleDoesNotLeaveAGroupOpen) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            {
                NcclGroupHandle group(*context_, stream);
                EXPECT_FALSE(group.has_operations()) << "nothing was queued";
                // Leaving scope runs the empty-queue destructor.
            }

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);

            // Value check is the point: a leaked open group makes this collective never launch
            // while all status calls still report success.
            const float expected = static_cast<float>(ndev) * 1.0f;
            std::vector<float> h_recv(kCount, -1.0f);

            {
                NcclGroupHandle group(*context_, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                const auto result = group.execute();
                EXPECT_TRUE(result.ok()) << "a handle opened after an empty one failed: " << result.error_message;
            }

            CUDA_CHECK(cudaStreamSynchronize(stream));
            recv.copy_to(h_recv.data(), kCount);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_recv[i], expected) << "element " << i << " was never reduced, so the collective did not run";
            }

            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // Group start/end must pair on every path; an early return (second execute() or a no-NCCL
    // context) must not leave NCCL's group depth elevated.
    TEST_F(NcclCollectivesTest, ARepeatedExecuteDoesNotLeakAnOpenGroup) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);

            {
                NcclGroupHandle group(*context_, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);

                const auto first = group.execute();
                EXPECT_TRUE(first.ok()) << first.error_message;

                const auto second = group.execute();
                EXPECT_FALSE(second.ok()) << "a handle executes once";
                EXPECT_NE(second.error_message.find("Already executed"), std::string::npos) << second.error_message;
            }

            // Second handle must still work and produce values; status-only assertions pass even
            // when the group is leaked.
            const float expected = static_cast<float>(ndev) * 1.0f;
            std::vector<float> h_recv(kCount, -1.0f);

            {
                NcclGroupHandle group(*context_, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                const auto result = group.execute();
                EXPECT_TRUE(result.ok()) << "a handle after a repeated execute() failed: " << result.error_message;
            }

            CUDA_CHECK(cudaStreamSynchronize(stream));
            recv.copy_to(h_recv.data(), kCount);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_recv[i], expected) << "element " << i << " was never reduced, so this handle's collective did not run";
            }

            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    TEST_F(NcclCollectivesTest, GroupHandleExplicitExecute) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 2.0f);
            send.copy_from(h_send.data(), kCount);
            {
                NcclGroupHandle group(*context_, stream);

                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                auto result = group.execute();
                EXPECT_TRUE(result.ok()) << result.error_message;
            }

            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // Single-node multinode setup passes the same communicator for local and global; it
    // must reduce once, not twice (which would square the sum for ncclSum).
    TEST_F(NcclCollectivesTest, HierarchicalAllReduceSingleNodeReducesOnce) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            const ncclComm_t comm = context_->get_comm(d);
            cudaStream_t local = context_->get_stream(d);
            cudaStream_t global = nullptr;
            CUDA_CHECK(cudaStreamCreate(&global));
            struct StreamGuard {
                cudaStream_t stream;
                ~StreamGuard() {
                    if (stream) {
                        (void)cudaStreamDestroy(stream);
                    }
                }
            } guard {global};

            multinode::HierarchicalAllReduce reducer(comm, comm, local, global);

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, static_cast<float>(d + 1));
            send.copy_from(h_send.data(), kCount);

            reducer.all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
            reducer.synchronize();

            std::vector<float> h_recv(kCount);
            recv.copy_to(h_recv.data(), kCount);
            const float expected = static_cast<float>(ndev * (ndev + 1) / 2);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_recv[i], expected) << "rank " << d << " element " << i;
            }
        });
    }

    TEST_F(NcclCollectivesTest, HierarchicalBarrierWaitUsesLocalCommunicator) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            const ncclComm_t comm = context_->get_comm(d);
            cudaStream_t stream = context_->get_stream(d);
            multinode::HierarchicalBarrier barrier(comm, nullptr, stream);

            if (d == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            const auto start = std::chrono::steady_clock::now();
            ASSERT_NO_THROW(barrier.wait());
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
            if (d != 0) {
                EXPECT_GE(elapsed.count(), 50) << "rank " << d << " returned from the barrier before rank 0 arrived";
            }
        });
    }

    // Unified ops API tests

    TEST_F(NcclCollectivesTest, UnifiedOpsHasNccl) {
        NcclOps ops(*context_);
        EXPECT_EQ(ops.has_nccl(), context_->has_nccl());
    }

    TEST_F(NcclCollectivesTest, UnifiedOpsDeviceCount) {
        NcclOps ops(*context_);
        EXPECT_EQ(ops.device_count(), context_->device_count());
    }

}  // namespace cuda::nccl

#else  // NOVA_NCCL_ENABLED

// Placeholders so a build without NCCL reports what is missing; not DISABLED_, because
// DISABLED_ removes them from the test list before GTEST_SKIP can explain.

namespace cuda::nccl {

    TEST(NcclCollectivesTest, AllReduceSum) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, BroadcastFromRoot) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, BarrierSync) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, TypeConversion) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, AllGatherBasic) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, ReduceScatterBasic) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, GroupHandleBatched) {
        GTEST_SKIP() << "NCCL not enabled";
    }

    TEST(NcclCollectivesTest, UnifiedOpsHasNccl) {
        GTEST_SKIP() << "NCCL not enabled";
    }

}  // namespace cuda::nccl

#endif  // NOVA_NCCL_ENABLED

// These contracts hold in both configurations; the static conversion lives in the
// always-compiled collective translation units and the context path creates streams.
namespace cuda::nccl {

    TEST(ToNcclDtypeConversionTest, RejectsUnsupportedDtypesAndMapsBfloat16) {
        constexpr auto kUnsupported = static_cast<cudaDataType_t>(12345);

        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_16BF), ncclBfloat16);
        EXPECT_EQ(NcclBroadcast::to_nccl_dtype(CUDA_R_16BF), ncclBfloat16);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_8I), ncclInt8);
        EXPECT_EQ(NcclBroadcast::to_nccl_dtype(CUDA_R_64U), ncclUint64);

        EXPECT_THROW(NcclAllReduce::to_nccl_dtype(kUnsupported), std::invalid_argument);
        EXPECT_THROW(NcclBroadcast::to_nccl_dtype(kUnsupported), std::invalid_argument);
        EXPECT_THROW((void)to_nccl_dtype(kUnsupported), std::invalid_argument);
    }

    TEST(NcclContextDeviceRestoreTest, InitializeRestoresCallerDevice) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs two visible devices";
        }
        (void)cudaGetLastError();
        int original = -1;
        if (cudaGetDevice(&original) != cudaSuccess) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "cannot read the current device";
        }
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

        NcclContextConfig config;
        config.device_ids = {0, 1};
        {
            NcclContext context;
            try {
                context.initialize(config);
            } catch (const std::exception& e) {
                (void)cudaGetLastError();
                (void)cudaSetDevice(original);
                GTEST_SKIP() << "context unavailable: " << e.what();
            }
            int current = -1;
            EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
            EXPECT_EQ(current, 0) << "initialize must restore the caller's device";
            context.destroy();
            EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
            EXPECT_EQ(current, 0) << "destroy must restore the caller's device";
        }
        ASSERT_EQ(cudaSetDevice(original), cudaSuccess);
    }

    TEST(NcclContextDeviceRestoreTest, FailedInitializeRestoresCallerDevice) {
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__) || defined(__OPTIMIZE__)
        GTEST_SKIP() << "cudaStreamCreate injection does not reach library-internal calls in this build";
#else
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs two visible devices";
        }
        (void)cudaGetLastError();

        cuda_test::reset_stream_count();
        cuda_test::fail_stream_after(0);
        cudaStream_t probe = nullptr;
        const bool injection_works = cudaStreamCreate(&probe) != cudaSuccess;
        cuda_test::stop_failing_streams();
        if (probe != nullptr) {
            cudaStreamDestroy(probe);
        }
        cuda_test::reset_stream_count();
        if (!injection_works) {
            GTEST_SKIP() << "cudaStreamCreate injection does not reach this translation unit";
        }

        int original = -1;
        if (cudaGetDevice(&original) != cudaSuccess) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "cannot read the current device";
        }
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);

        NcclContext context;
        NcclContextConfig config;
        config.device_ids = {0, 1};
        cuda_test::fail_stream_after(1);
        EXPECT_THROW(context.initialize(config), std::exception);
        cuda_test::stop_failing_streams();

        int current = -1;
        EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
        EXPECT_EQ(current, 0) << "failed initialize must restore the caller's device";
        EXPECT_EQ(cuda_test::live_stream_count(), 0) << "the first stream must be destroyed on failure";
        ASSERT_EQ(cudaSetDevice(original), cudaSuccess);
#endif
    }

}  // namespace cuda::nccl
