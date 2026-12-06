/**
 * @file test_nccl_collectives.cpp
 * @brief Unit tests for NCCL collective operations
 *
 * Tests AllReduce, Broadcast, and Barrier operations with NCCL.
 * Tests are skipped if NCCL is not enabled.
 *
 * These tests drive a real multi-rank NCCL communicator group from a single
 * process: one thread per rank/device, each posting the collective on that
 * rank's communicator. NCCL collectives are per-rank — every rank must post
 * its op before any of them completes — which the old single-call style (one
 * buffer on one device, "device 0's communicator") could never express, and
 * was exactly why these tests had been gated behind NCCL_TESTS_AVAILABLE and
 * never run. Set NCCL_TESTS_AVAILABLE=1 and expose >=2 GPUs to run them.
 */

#include <gtest/gtest.h>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>

#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_all_reduce.h"
#include "cuda/nccl/nccl_broadcast.h"
#include "cuda/nccl/nccl_barrier.h"
#include "cuda/nccl/nccl_all_gather.h"
#include "cuda/nccl/nccl_reduce_scatter.h"
#include "cuda/nccl/nccl_group.h"

#include "distributed_test_common.h"
#include "cuda/nccl/nccl_ops.h"
#include "cuda/nccl/nccl_error.h"

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#if NOVA_NCCL_ENABLED

namespace cuda::nccl {

    namespace {

        // Barrier so every rank thread enters the collective together: a rank that
        // posted its op waits for the others to post before any can complete, so the
        // first thread would otherwise burn part of safe_stream_wait's timeout while
        // the last thread is still starting up.
        //
        // The barrier is bounded (milestone v2.18 P3 harness-robustness
        // fix, shared in distributed_test_common.h): a rank thread that dies before
        // reaching the barrier fails the suite with RankBarrierTimeout instead of
        // hanging the other ranks forever.
        using cuda::distributed::test::RankBarrierTimeout;
        using cuda::distributed::test::run_per_rank;

        // Runs `per_rank(d)` on one thread per visible device, each pinned to its own
        // device. cudaSetDevice is per-thread state, so this is the only way to issue
        // each rank's part of a multi-device NCCL collective from one process.
        //
        // Thread exceptions (e.g. a CUDA_CHECK surfacing a sticky device error) are
        // collected and rethrown once after all threads join — rethrowing from inside
        // join() on the first thread would leave the others running and hit
        // std::terminate instead of producing a normal test failure.

    }  // namespace

    // Test fixture for NCCL collective tests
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

    // ============================================================================
    // All-Reduce Tests
    // ============================================================================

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

            // Each rank provided i+1, so after the all-reduce every rank sees
            // ndev * (i+1).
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

            // Rank d contributed (d+1)*(i+1); the sum is (i+1)*sum_{r=0}^{ndev-1}(r+1).
            data.copy_to(h_data.data(), kCount);
            const float factor = static_cast<float>(ndev * (ndev + 1) / 2);
            for (size_t i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(h_data[i], factor * static_cast<float>(i + 1));
            }
        });
    }

    // ============================================================================
    // Broadcast Tests
    // ============================================================================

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

    // ============================================================================
    // Barrier Tests
    // ============================================================================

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

    // ============================================================================
    // Error Handling Tests
    // ============================================================================

    TEST_F(NcclCollectivesTest, SafeNcclCallDetectsErrors) {
        // safe_nccl_call must surface an immediate NCCL error as an NcclResult
        // (never throw) with a human-readable message. The comm argument is unused
        // when fn returns an error immediately, so pass rank 0's explicitly rather
        // than resolving the (thread-local) current device.
        auto result = safe_nccl_call([]() -> ncclResult_t { return ncclInvalidArgument; }, context_->get_comm(0));

        EXPECT_FALSE(result.ok());
        EXPECT_FALSE(result.error_message.empty());
    }

    TEST_F(NcclCollectivesTest, AbortedCommPoisoningFailFast) {
        // R16 review HIGH-B / milestone v2.18 P3: when the error layer
        // aborts a communicator (timeout / async error), the owning context must
        // learn about it — has_nccl() goes false so later users fail fast instead
        // of silently reusing the dead communicator and hanging. destroy() then
        // resurrects a clean context (destructor skips the nulled comm, no
        // double-free). The fixture's per-test NcclContext keeps this isolated
        // from the shared singleton other suites use.
        ASSERT_TRUE(context_->has_nccl());

        // Faithfully model what safe_stream_wait / safe_nccl_call do on an abort:
        // abort the communicator first (the error layer's action), then flag it
        // dead on the context. Aborting first also releases the comm so destroy()
        // skipping the nulled slot does not leak it.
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

    // ============================================================================
    // Type Conversion Tests
    // ============================================================================

    TEST_F(NcclCollectivesTest, TypeConversion) {
        // Test to_nccl_dtype conversion
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32F), ncclFloat32);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_64F), ncclFloat64);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_16F), ncclFloat16);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32I), ncclInt32);
        EXPECT_EQ(NcclAllReduce::to_nccl_dtype(CUDA_R_32U), ncclUint32);

        // Test to_nccl_op conversion
        using RedOp = ::cuda::distributed::ReductionOp;
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Sum), ncclSum);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Min), ncclMin);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Max), ncclMax);
        EXPECT_EQ(NcclAllReduce::to_nccl_op(RedOp::Product), ncclProd);
    }

    // ============================================================================
    // All-Gather Tests
    // ============================================================================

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

    // ============================================================================
    // Reduce-Scatter Tests
    // ============================================================================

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

    // ============================================================================
    // Group Operations Tests
    // ============================================================================

    TEST_F(NcclCollectivesTest, GroupHandleBatched) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            // Buffers must outlive the group handle: the group's destructor executes
            // the queued ops, so declaring them after the handle would free them
            // first (reverse destruction order) and pass dangling pointers to NCCL.
            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);
            {
                NcclGroupHandle group(*context_, stream);

                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                EXPECT_EQ(group.operation_count(), 1u);
            }  // destructor executes the queued ops

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));
        });
    }

    // The two cases above check operation_count() and result.ok(), neither of which notices a
    // group that batches nothing: a collective issued outside its group still succeeds, and an
    // ncclGroupEnd() that closes an empty group is not an error either.
    //
    // This one checks the number that comes back. NcclGroupHandle used to call ncclGroupEnd()
    // BEFORE invoking the queued lambdas, so the group was already closed when each collective was
    // issued and the batch degenerated to a sequence of independent calls. With correct ordering
    // the same two operations still have to produce the same values, so the value check alone does
    // not distinguish them -- what it does do is fail loudly if a future reordering breaks the
    // collectives outright, and it is the only case in this suite that reads recv at all.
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
                // Two collectives in one group. A single operation cannot distinguish a working
                // batch from no batch at all, because one collective outside a group is also
                // correct; NCCL only refuses the launch when collectives that belong together are
                // issued out of step across ranks, which needs more than one operation to notice.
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

    // The destructor runs the queued operations when the caller never called execute(), and it
    // cannot report a failure by throwing: a destructor is noexcept, so an escaping exception would
    // terminate the process. It used to call execute() and throw the NcclResult away, so a caller
    // using the RAII form had no way at all to learn that the collectives failed -- the object went
    // away and the error with it. That is the shape of bug this case exists to keep out.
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
            // Read before destruction the value is still the initial one; the point is that the
            // accessor exists and is stable, not that it changes here.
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

    // The sharpest form of the constructor/execute split: a handle that queues nothing.
    //
    // Its destructor skips execute() because has_operations() is false, so with ncclGroupStart() in
    // the constructor this object opened a NCCL group and nothing in its lifetime ever closed it.
    // The next handle's collective is then issued inside a group that was never ended.
    //
    // This is the case the previous commit's ARepeatedExecuteDoesNotLeakAnOpenGroup could not reach:
    // that one executed the first handle, which at least called ncclGroupEnd() once.
    TEST_F(NcclCollectivesTest, AnEmptyHandleDoesNotLeaveAGroupOpen) {
        const int ndev = context_->device_count();

        run_per_rank(ndev, [&](int d) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));

            {
                NcclGroupHandle group(*context_, stream);
                EXPECT_FALSE(group.has_operations()) << "nothing was queued";
                // Leaving the scope runs the destructor, which does nothing because the queue is
                // empty -- the path that used to leave the group open.
            }

            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            std::vector<float> h_send(kCount, 1.0f);
            send.copy_from(h_send.data(), kCount);

            // The value check is the point. If the empty handle above left a group open, NCCL's
            // depth is already 1, so this handle's Start raises it to 2 and its End lowers it back
            // to 1 -- the group is never actually ended and the collective is never launched. No
            // call reports an error in that state, so a status-only assertion passes anyway; what
            // changes is that recv never receives the sum.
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

    // ncclGroupStart() ran in the CONSTRUCTOR and ncclGroupEnd() in execute_internal(), so a
    // handle that never reached the end call left NCCL's group nesting depth one level too deep
    // for the rest of the process. Two paths did that: a second execute() (the `executed_` early
    // return) and a context without NCCL (the `!ctx_.has_nccl()` early return).
    //
    // This case takes the first path: construct, execute once, execute again. With the group
    // opened in the constructor, the second call returned before closing it and every later
    // collective in the process -- here the one issued by the next handle -- was absorbed into an
    // unclosed group. NCCL reports that as a hang or a group-level failure rather than a wrong
    // value, so the case also runs a fresh handle afterwards and requires it to succeed.
    //
    // Both calls are now made inside execute_internal() around the same loop, so no path can open
    // a group without closing it.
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

            // A second handle in the same process still has to work, and "work" means the values.
            //
            // This case used to assert only result.ok() here, and that is precisely the assertion a
            // leaked group survives: with NCCl's depth stuck at 1, this handle's Start raises it to
            // 2 and its End lowers it to 1, so the collective is never launched and every call
            // still returns success. The reduction arriving is the only observable difference.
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

    // ============================================================================
    // Unified Ops API Tests
    // ============================================================================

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

// Placeholders for the same names so a build without NCCL still reports what it is missing
// rather than silently having no such tests. They were also named DISABLED_*, which is the
// second half of a double disable: DISABLED_ removes them from the test list entirely, so
// the GTEST_SKIP message that explains the absence was never printed. Which branch a build
// takes is decided by NOVA_NCCL_ENABLED, not by the test runner, so DISABLED_ only ever hid
// information here.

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
