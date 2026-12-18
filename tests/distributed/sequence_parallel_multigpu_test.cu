/**
 * @file sequence_parallel_multigpu_test.cu
 * @brief Real thread-per-rank multi-GPU tests for SequenceParallelAttention.
 *
 * Constructs a real NcclContext communicator group and checks all_reduce_sequence,
 * gather_kv, and scatter_output (ReduceScatter) against host references.
 */

#include <gtest/gtest.h>

#include "cuda/distributed/sequence_parallel.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/nccl/nccl_context.h"
#include "cuda/nccl/nccl_recovery.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/stream/stream.h"

#include "distributed_test_common.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace cuda::distributed;
using namespace cuda::mesh;

using cuda::distributed::test::run_per_rank;

namespace {

    bool multigpu_nccl_ready() {
        auto& ctx = cuda::nccl::NcclContext::instance();
        try {
            ctx.initialize();
        } catch (const std::exception&) {
            return false;
        }
        return cuda::distributed::test::heal_and_ready(ctx);
    }

    void fill_random(float* data, size_t count) {
        static std::mt19937 rng(11);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < count; ++i) {
            data[i] = dist(rng);
        }
    }

    testing::AssertionResult arrays_near(const float* expected, const float* actual, size_t count, float tolerance) {
        for (size_t i = 0; i < count; ++i) {
            if (std::abs(expected[i] - actual[i]) > tolerance) {
                return testing::AssertionFailure() << "mismatch at " << i << ": expected " << expected[i] << " actual " << actual[i] << " (|diff| "
                                                   << std::abs(expected[i] - actual[i]) << " > " << tolerance << ")";
            }
        }
        return testing::AssertionSuccess();
    }

}  // namespace

class SequenceParallelMultiGpuTest : public ::testing::Test {
protected:
    void SetUp() override { DeviceMesh::instance().initialize(); }

    static void SetUpTestSuite() { cudaFree(nullptr); }
};

// all_reduce_sequence: per-rank distinct data becomes the global sum on every rank.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_AllReduceSequence) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int L = 64;
    const int sp = device_count;

    // Reference: element i of the global sum over all ranks.
    std::vector<float> ref(L, 0.0f);
    std::vector<std::vector<float>> rank_input(sp, std::vector<float>(L));
    for (int r = 0; r < sp; ++r) {
        for (int i = 0; i < L; ++i) {
            rank_input[r][i] = static_cast<float>(r * 100 + i + 1);
            ref[i] += rank_input[r][i];
        }
    }

    std::vector<std::vector<float>> h_results(sp, std::vector<float>(L));
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> data(L);
        data.copy_from(rank_input[d].data(), L);

        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            // Wire the owning context so a broken comm poisons has_nccl() and self-healing
            // initialize() can recover.
            .nccl_context = static_cast<void*>(&ctx),
        };
        SequenceParallelAttention sp_attn(cfg);
        cuda::stream::Stream stream;
        sp_attn.all_reduce_sequence(data, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        data.copy_to(h_results[d].data(), L);
    });

    for (int rank = 0; rank < sp; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(ref.data(), h_results[rank].data(), L, 1e-3f)) << "all_reduce_sequence result on rank " << rank << " is not the global sum";
    }
}

// gather_kv: each rank's local_k/local_v lands in its own rank slot on every rank.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_GatherKV) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int L = 32;
    const int sp = device_count;

    // Slot r holds rank r's local data.
    std::vector<float> ref_k(sp * L, 0.0f), ref_v(sp * L, 0.0f);
    std::vector<std::vector<float>> rank_k(sp, std::vector<float>(L));
    std::vector<std::vector<float>> rank_v(sp, std::vector<float>(L));
    for (int r = 0; r < sp; ++r) {
        for (int i = 0; i < L; ++i) {
            rank_k[r][i] = static_cast<float>(r * 64 + i);
            rank_v[r][i] = static_cast<float>(r * 64 - i);
            ref_k[r * L + i] = rank_k[r][i];
            ref_v[r * L + i] = rank_v[r][i];
        }
    }

    std::vector<std::vector<float>> h_gk(sp, std::vector<float>(sp * L));
    std::vector<std::vector<float>> h_gv(sp, std::vector<float>(sp * L));
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> local_k(L), local_v(L);
        local_k.copy_from(rank_k[d].data(), L);
        local_v.copy_from(rank_v[d].data(), L);
        cuda::memory::Buffer<float> gathered_k(0), gathered_v(0);

        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            // Wire the owning context so a broken comm poisons has_nccl() and self-healing
            // initialize() can recover.
            .nccl_context = static_cast<void*>(&ctx),
        };
        SequenceParallelAttention sp_attn(cfg);
        cuda::stream::Stream stream;
        sp_attn.gather_kv(gathered_k, gathered_v, local_k, local_v, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        gathered_k.copy_to(h_gk[d].data(), sp * L);
        gathered_v.copy_to(h_gv[d].data(), sp * L);
    });

    for (int rank = 0; rank < sp; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(ref_k.data(), h_gk[rank].data(), sp * L, 1e-3f)) << "gathered K on rank " << rank << " is not the all-gathered reference";
        EXPECT_TRUE(arrays_near(ref_v.data(), h_gv[rank].data(), sp * L, 1e-3f)) << "gathered V on rank " << rank << " is not the all-gathered reference";
    }
}

// scatter_output (ReduceScatter): identical full_output gives local = sp * block.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_ScatterReduceScatter) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int L = 32;
    const int sp = device_count;

    std::vector<float> full(sp * L);
    fill_random(full.data(), sp * L);

    // Reduce-scatter of an identical replicated input sums sp copies.
    std::vector<std::vector<float>> h_results(sp, std::vector<float>(L));
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> full_out(sp * L), local_out(L);
        full_out.copy_from(full.data(), sp * L);

        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            // Wire the owning context so a broken comm poisons has_nccl() and self-healing
            // initialize() can recover.
            .nccl_context = static_cast<void*>(&ctx),
        };
        SequenceParallelAttention sp_attn(cfg);
        cuda::stream::Stream stream;
        sp_attn.scatter_output(local_out, full_out, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        local_out.copy_to(h_results[d].data(), L);
    });

    for (int rank = 0; rank < sp; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        std::vector<float> ref(L);
        for (int i = 0; i < L; ++i) {
            ref[i] = static_cast<float>(sp) * full[rank * L + i];
        }
        EXPECT_TRUE(arrays_near(ref.data(), h_results[rank].data(), L, 1e-3f)) << "reduce-scatter output on rank " << rank << " is not sp * replicated full_output block";
    }
}

// Ring attention requires hidden_dim to interpret Q/K/V buffers; omitting it must fail fast
// rather than compute garbage.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_RingAttention_RejectsMissingHiddenDim) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int sp = device_count;
    EXPECT_THROW(run_per_rank(device_count,
                              [&](int d) {
                                  cuda::memory::Buffer<float> q(32), k(32), v(32), out(32);
                                  SequenceParallelConfig cfg {
                                      .num_model_parallel_gpus = sp,
                                      .sequence_parallel_size = sp,
                                      .reduce_scatter_output = true,
                                      .rank = d,
                                      .world_size = sp,
                                      .comm = static_cast<void*>(ctx.current_comm()),
                                      // hidden_dim omitted: must be rejected, not silently computed.
                                  };
                                  RingSequenceParallelism ring(cfg);
                                  cuda::stream::Stream stream;
                                  ring.ring_attention(q, k, v, out, stream);
                              }),
                 std::exception)
        << "multi-GPU ring attention with unset hidden_dim must fail fast, not "
           "misinterpret the buffers";
}

// Ring attention returns, for each rank's local query tokens, attention over the full KV
// sequence across ranks; reference is double-precision attention over concatenated K/V.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_RingAttention_MatchesFullSequenceReference) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int sp = device_count;
    const int hidden = 8;
    const int local_seq = 4;  // per-rank query/KV tokens
    const int full_seq = sp * local_seq;

    // Random per-rank local Q/K/V [local_seq x hidden].
    std::vector<std::vector<float>> h_q(sp), h_k(sp), h_v(sp);
    for (int r = 0; r < sp; ++r) {
        h_q[r].resize(static_cast<size_t>(local_seq) * hidden);
        h_k[r].resize(static_cast<size_t>(local_seq) * hidden);
        h_v[r].resize(static_cast<size_t>(local_seq) * hidden);
        fill_random(h_q[r].data(), h_q[r].size());
        fill_random(h_k[r].data(), h_k[r].size());
        fill_random(h_v[r].data(), h_v[r].size());
    }

    // Assemble full K/V and compute double-precision reference attention per rank.
    std::vector<float> k_full(static_cast<size_t>(full_seq) * hidden);
    std::vector<float> v_full(static_cast<size_t>(full_seq) * hidden);
    for (int r = 0; r < sp; ++r) {
        for (int t = 0; t < local_seq; ++t) {
            for (int c = 0; c < hidden; ++c) {
                k_full[static_cast<size_t>(r * local_seq + t) * hidden + c] = h_k[r][static_cast<size_t>(t) * hidden + c];
                v_full[static_cast<size_t>(r * local_seq + t) * hidden + c] = h_v[r][static_cast<size_t>(t) * hidden + c];
            }
        }
    }
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(hidden));
    std::vector<std::vector<float>> h_ref(sp, std::vector<float>(static_cast<size_t>(local_seq) * hidden));
    for (int r = 0; r < sp; ++r) {
        for (int i = 0; i < local_seq; ++i) {
            // scores over the full sequence (double precision).
            std::vector<double> scores(full_seq);
            double max_s = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < full_seq; ++j) {
                double dot = 0.0;
                for (int c = 0; c < hidden; ++c) {
                    dot += static_cast<double>(h_q[r][static_cast<size_t>(i) * hidden + c]) * static_cast<double>(k_full[static_cast<size_t>(j) * hidden + c]);
                }
                scores[j] = dot * inv_sqrt_h;
                max_s = std::max(max_s, scores[j]);
            }
            double sum = 0.0;
            for (int j = 0; j < full_seq; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum += scores[j];
            }
            for (int c = 0; c < hidden; ++c) {
                double acc = 0.0;
                for (int j = 0; j < full_seq; ++j) {
                    acc += (scores[j] / sum) * static_cast<double>(v_full[static_cast<size_t>(j) * hidden + c]);
                }
                h_ref[r][static_cast<size_t>(i) * hidden + c] = static_cast<float>(acc);
            }
        }
    }

    std::vector<std::vector<float>> h_results(sp, std::vector<float>(static_cast<size_t>(local_seq) * hidden));
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> q(local_seq * hidden), k(local_seq * hidden), v(local_seq * hidden), out(local_seq * hidden);
        q.copy_from(h_q[d].data(), h_q[d].size());
        k.copy_from(h_k[d].data(), h_k[d].size());
        v.copy_from(h_v[d].data(), h_v[d].size());

        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            .hidden_dim = hidden,
        };
        RingSequenceParallelism ring(cfg);
        cuda::stream::Stream stream;
        ring.ring_attention(q, k, v, out, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        out.copy_to(h_results[d].data(), h_results[d].size());
    });

    for (int rank = 0; rank < sp; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(h_ref[rank].data(), h_results[rank].data(), h_ref[rank].size(), 1e-2f)) << "ring attention output on rank " << rank
                                                                                                        << " differs from the full-sequence attention reference (the "
                                                                                                           "multi-GPU ring path is not computing full-sequence attention)";
    }
}

// scatter_output with reduce_scatter_output = false takes a D2D slice copy.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_ScatterSliceCopy) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int L = 32;
    const int sp = device_count;

    std::vector<float> full(sp * L);
    fill_random(full.data(), sp * L);

    std::vector<std::vector<float>> h_results(sp, std::vector<float>(L));
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> full_out(sp * L), local_out(L);
        full_out.copy_from(full.data(), sp * L);

        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = false,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            // Wire the owning context so a broken comm poisons has_nccl() and self-healing
            // initialize() can recover.
            .nccl_context = static_cast<void*>(&ctx),
        };
        SequenceParallelAttention sp_attn(cfg);
        cuda::stream::Stream stream;
        sp_attn.scatter_output(local_out, full_out, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        local_out.copy_to(h_results[d].data(), L);
    });

    for (int rank = 0; rank < sp; ++rank) {
        SCOPED_TRACE("rank " + std::to_string(rank));
        EXPECT_TRUE(arrays_near(full.data() + rank * L, h_results[rank].data(), L, 1e-3f)) << "slice-copy scatter output on rank " << rank << " is not full_output[rank's block]";
    }
}

// Comm-error seam: a broken collective must abort its comm, poison the owning context
// (has_nccl() -> false), and let heal_and_ready restore a clean context.
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_CommPoisonSeam_FlipsHasNccl_AndHeals) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    // Broken collective path: abort + flag dead via the seam (nccl_recovery.h).
    run_per_rank(device_count, [&](int d) {
        (void)d;
        cuda::nccl::poison_failed_comm(ctx.current_comm(), &ctx);
    });

    // Context is broken: has_nccl() is false so later collectives fail fast.
    EXPECT_FALSE(ctx.has_nccl());
    EXPECT_TRUE(ctx.broken());

    // Self-healing recovery restores a clean context.
    EXPECT_TRUE(cuda::distributed::test::heal_and_ready(ctx)) << "self-healing initialize() must recover after comm poisoning";
    EXPECT_TRUE(ctx.has_nccl());
    EXPECT_FALSE(ctx.broken());
}

// Collectives through detail::checked_collective must throw on an NCCL error instead of
// discarding ncclResult_t.
TEST_F(SequenceParallelMultiGpuTest, CollectiveError_IsSurfacedNotDiscarded) {
// NOVA_NCCL_ENABLED is always defined (0 or 1), so test its value, not its definedness.
#if !NOVA_NCCL_ENABLED
    GTEST_SKIP() << "checked_collective is compiled only in an NCCL build";
#else
    // Immediate non-success is a caller error: throw, and do not poison a null context handle.
    EXPECT_THROW(detail::checked_collective(
                     "test", "TestLaunch", []() -> ncclResult_t { return ncclUnhandledCudaError; }, nullptr, nullptr),
                 std::runtime_error)
        << "a raw NCCL collective reporting an error must surface as an "
           "exception, not return as if it succeeded";
#endif
}

// send_recv_kv must throw on a dead communicator and route the failure through the seam.
// Break comms via the seam (a single abort per comm: repeating ncclCommAbort is UB).
TEST_F(SequenceParallelMultiGpuTest, MultiGpu_AbortedComm_RingThrows_AndRecovers) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int sp = device_count;
    const int hidden = 4;
    const int local_seq = 4;
    const size_t elems = static_cast<size_t>(local_seq) * static_cast<size_t>(hidden);
    std::vector<float> h(elems, 0.5f);
    std::vector<bool> threw(sp, false);

    // Break each rank's comm via the seam: one abort per comm, slot nulled so destroy()
    // skips it and heal_and_ready can re-establish a clean context.
    run_per_rank(device_count, [&](int d) {
        (void)d;
        cuda::nccl::poison_failed_comm(ctx.current_comm(), &ctx);
    });
    ASSERT_FALSE(ctx.has_nccl()) << "precondition: poison_failed_comm must break has_nccl()";

    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> q(elems), k(elems), v(elems), out(elems);
        q.copy_from(h.data(), elems);
        k.copy_from(h.data(), elems);
        v.copy_from(h.data(), elems);
        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(ctx.current_comm()),
            .nccl_context = static_cast<void*>(&ctx),
            .hidden_dim = hidden,
        };
        RingSequenceParallelism ring(cfg);
        cuda::stream::Stream stream;
        try {
            ring.ring_attention(q, k, v, out, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        } catch (const std::exception&) {
            threw[d] = true;
        }
    });

    for (int d = 0; d < sp; ++d) {
        EXPECT_TRUE(threw[d]) << "rank " << d
                              << " did NOT surface the dead-comm ring KV exchange "
                                 "as an exception (silent success on an aborted comm is a "
                                 "hang/garbage risk)";
    }

    EXPECT_TRUE(cuda::distributed::test::heal_and_ready(ctx)) << "self-healing must recover after the aborted-comm ring exchange";
    EXPECT_TRUE(ctx.has_nccl());
    EXPECT_FALSE(ctx.broken());
}

// After a broken comm poisons the context, retrying a collective with the same config must
// fail fast at the health gate without touching the dead comm (touching it can SEGV).
TEST_F(SequenceParallelMultiGpuTest, BrokenContext_FailsFastBeforeTouchingDeadComm) {
    const int device_count = DeviceMesh::instance().device_count();
    if (device_count < 2) {
        GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU sequence-parallel test";
    }
    const char* nccl_env = std::getenv("NCCL_TESTS_AVAILABLE");
    if (nccl_env == nullptr) {
        GTEST_SKIP() << "Multi-GPU sequence-parallel requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
    }
    if (!multigpu_nccl_ready()) {
        GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
    }
    auto& ctx = cuda::nccl::NcclContext::instance();

    const int sp = device_count;
    std::vector<ncclComm_t> stale_comm(sp);
    run_per_rank(device_count, [&](int d) { stale_comm[d] = ctx.current_comm(); });

    // Poison without keeping comms live: abort + mark via the seam.
    run_per_rank(device_count, [&](int d) { cuda::nccl::poison_failed_comm(stale_comm[d], &ctx); });
    ASSERT_FALSE(ctx.has_nccl()) << "precondition: a poisoned context reports has_nccl() false";

    // Caller still holds a stale non-null comm; the collective must throw before handing it
    // to NCCL.
    std::vector<bool> threw(sp, false);
    run_per_rank(device_count, [&](int d) {
        cuda::memory::Buffer<float> data(32);
        std::vector<float> h(32, 1.0f);
        data.copy_from(h.data(), 32);
        SequenceParallelConfig cfg {
            .num_model_parallel_gpus = sp,
            .sequence_parallel_size = sp,
            .reduce_scatter_output = true,
            .rank = d,
            .world_size = sp,
            .comm = static_cast<void*>(stale_comm[d]),
            .nccl_context = static_cast<void*>(&ctx),
        };
        SequenceParallelAttention sp_attn(cfg);
        cuda::stream::Stream stream;
        try {
            sp_attn.all_reduce_sequence(data, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        } catch (const std::exception&) {
            threw[d] = true;
        }
    });

    for (int d = 0; d < sp; ++d) {
        EXPECT_TRUE(threw[d]) << "rank " << d
                              << " reused a communicator of a broken context "
                                 "instead of failing fast via the health gate";
    }

    EXPECT_TRUE(cuda::distributed::test::heal_and_ready(ctx)) << "self-healing must restore a clean context";
    EXPECT_TRUE(ctx.has_nccl());
    EXPECT_FALSE(ctx.broken());
}
