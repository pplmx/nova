#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <string>

/**
 * @file distributed_matmul_test.cu
 * @brief Tests for multi-GPU distributed matrix multiply.
 *
 * Multi-GPU cases require multiple devices and NCCL; single-GPU cases verify the fallback.
 */

#include <gtest/gtest.h>

#include "cuda/distributed/matmul.h"
#include "cuda/distributed/common.h"
#include "cuda/distributed/all_gather.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/nccl/nccl_context.h"
#include "cuda/neural/matmul.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "distributed_test_common.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace cuda::distributed;
using namespace cuda::mesh;

// Thread-per-rank harness (RankBarrier + run_per_rank) lives in distributed_test_common.h;
// its bounded barrier fails with RankBarrierTimeout instead of hanging.
using cuda::distributed::test::RankBarrierTimeout;
using cuda::distributed::test::run_per_rank;

namespace {

    // Multi-GPU readiness for the shared NCCL singleton, self-healing a broken context.
    bool multigpu_nccl_ready() {
        auto& ctx = cuda::nccl::NcclContext::instance();
        try {
            ctx.initialize();
        } catch (const std::exception&) {
            return false;
        }
        return cuda::distributed::test::heal_and_ready(ctx);
    }

    class DistributedMatmulTest : public ::testing::Test {
    protected:
        void SetUp() override { DeviceMesh::instance().initialize(); }

        static void SetUpTestSuite() { cudaFree(nullptr); }

        // Single-device fallback tests exercise the documented single-GPU dispatch path;
        // on a multi-GPU host the same call intentionally enters the NCCL rank-split path.
        static bool on_multi_gpu_host() { return DistributedMatmul::needs_multi_gpu(); }

        // Fill buffer with random values in range [-1, 1].
        static void fill_random(float* data, size_t count) {
            static std::mt19937 rng(42);  // Fixed seed for reproducibility
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (size_t i = 0; i < count; ++i) {
                data[i] = dist(rng);
            }
        }

        // Fill buffer with constant value.
        static void fill_constant(float* data, size_t count, float value) {
            for (size_t i = 0; i < count; ++i) {
                data[i] = value;
            }
        }

        static testing::AssertionResult arrays_near(const float* expected, const float* actual, size_t count, float tolerance) {
            size_t first_mismatch = count;
            for (size_t i = 0; i < count; ++i) {
                if (std::abs(expected[i] - actual[i]) > tolerance) {
                    if (first_mismatch == count) {
                        first_mismatch = i;
                    }
                }
            }

            if (first_mismatch == count) {
                return testing::AssertionSuccess();
            }

            return testing::AssertionFailure() << "Arrays differ beyond tolerance " << tolerance << "\n"
                                               << "First mismatch at index " << first_mismatch << ": " << "expected " << expected[first_mismatch] << ", actual "
                                               << actual[first_mismatch];
        }
    };

    TEST_F(DistributedMatmulTest, NeedsMultiGpu) {
        int device_count = DeviceMesh::instance().device_count();
        EXPECT_GE(device_count, 1);
        // needs_multi_gpu() reflects visible devices; matmul uses the multi-GPU path above one device.
        EXPECT_EQ(DistributedMatmul::needs_multi_gpu(), device_count > 1);
    }

    // Single-GPU fallback tests.

    TEST_F(DistributedMatmulTest, SingleGpuFallback_Identity) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "SingleGpuFallback_Identity requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 64, n = 64, k = 64;

        std::vector<float> h_A(m * k, 0.0f);
        for (int i = 0; i < std::min(m, k); ++i) {
            h_A[i * k + i] = 1.0f;
        }

        std::vector<float> h_B(k * n, 0.0f);
        for (int i = 0; i < std::min(k, n); ++i) {
            h_B[i * n + i] = 1.0f;
        }

        std::vector<float> h_expected = h_A;

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C(m * n);
        d_C.copy_to(h_C.data(), m * n);

        EXPECT_TRUE(arrays_near(h_expected.data(), h_C.data(), m * n, 1e-5f)) << "Identity matmul failed";
    }

    TEST_F(DistributedMatmulTest, SingleGpuFallback_Random) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "SingleGpuFallback_Random requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 128, n = 64, k = 32;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        std::vector<float> h_C_ref(m * n);
        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_ref(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_ref.data(), m, n, k);

        cuda::memory::Buffer<float> d_C(m * n);
        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C(m * n);
        std::vector<float> h_C_ref_cpu(m * n);
        d_C.copy_to(h_C.data(), m * n);
        d_C_ref.copy_to(h_C_ref_cpu.data(), m * n);

        EXPECT_TRUE(arrays_near(h_C_ref_cpu.data(), h_C.data(), m * n, kTolerance)) << "Random matmul failed";
    }

    TEST_F(DistributedMatmulTest, SingleGpuFallback_Large) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "SingleGpuFallback_Large requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 1024, n = 512, k = 256;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_single(m * n);
        cuda::memory::Buffer<float> d_C_dist(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_single.data(), m, n, k);

        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C_dist.data(), m, n, k);

        std::vector<float> h_single(m * n);
        std::vector<float> h_dist(m * n);
        d_C_single.copy_to(h_single.data(), m * n);
        d_C_dist.copy_to(h_dist.data(), m * n);

        EXPECT_TRUE(arrays_near(h_single.data(), h_dist.data(), m * n, kTolerance)) << "Large matrix matmul failed";
    }

    TEST_F(DistributedMatmulTest, SingleGpuFallback_AlphaBeta) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "SingleGpuFallback_AlphaBeta requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 64, n = 64, k = 64;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        std::vector<float> h_C_init(m * n);
        fill_constant(h_C_init.data(), m * n, 1.0f);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_single(m * n);
        cuda::memory::Buffer<float> d_C_dist(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);
        d_C_single.copy_from(h_C_init.data(), m * n);
        d_C_dist.copy_from(h_C_init.data(), m * n);

        DistributedMatmulOptions opts;
        opts.alpha = 2.0f;
        opts.beta = 0.5f;

        cuda::neural::MatmulOptions neural_opts;
        neural_opts.alpha = opts.alpha;
        neural_opts.beta = opts.beta;
        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_single.data(), m, n, k, neural_opts);

        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C_dist.data(), m, n, k, opts);

        std::vector<float> h_single(m * n);
        std::vector<float> h_dist(m * n);
        d_C_single.copy_to(h_single.data(), m * n);
        d_C_dist.copy_to(h_dist.data(), m * n);

        EXPECT_TRUE(arrays_near(h_single.data(), h_dist.data(), m * n, kTolerance)) << "Alpha/beta test failed";
    }

    TEST_F(DistributedMatmulTest, MultiGpu_RowPartition) {
        // Documents row partition invariants (every row assigned once, contiguous, union
        // covers m) using the actual visible device count.

        int device_count = DeviceMesh::instance().device_count();
        SCOPED_TRACE("Multi-GPU row partition behavior documented");
        ASSERT_GE(device_count, 1);

        const int m = 96;
        int rows_per_gpu = m / device_count;
        ASSERT_GT(rows_per_gpu, 0) << "m must be >= device_count for a non-trivial split";

        int covered = 0;
        for (int rank = 0; rank < device_count; ++rank) {
            int start_row = rank * rows_per_gpu;
            int local_m = (rank == device_count - 1) ? (m - start_row) : rows_per_gpu;
            EXPECT_EQ(start_row, covered) << "partition gap or overlap at rank " << rank;
            EXPECT_GT(local_m, 0) << "rank " << rank << " got an empty partition";
            covered += local_m;
        }
        EXPECT_EQ(covered, m);
    }

    // Genuine multi-GPU matmul: one thread per rank on its device computes its row partition,
    // NCCL all-gathers C, and every rank is cross-checked against a device-0 reference.
    // Skips if <2 GPUs, NCCL unavailable, or context initialization fails.
    TEST_F(DistributedMatmulTest, MultiGpu_RowSplitAllGather) {
        int device_count = DeviceMesh::instance().device_count();
        if (device_count < 2) {
            GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU matmul test";
        }
        const char* nccl_test_env = std::getenv("NCCL_TESTS_AVAILABLE");
        if (nccl_test_env == nullptr) {
            GTEST_SKIP() << "Multi-GPU matmul requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
        }

        if (!multigpu_nccl_ready()) {
            GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
        }
        auto& ctx = cuda::nccl::NcclContext::instance();

        // m = 6*device_count - 1 is never divisible by device_count for >=2 GPUs,
        // exercising the padded all-gather path.
        const int m = 6 * device_count - 1;
        const int n = 48, k = 32;
        constexpr float kTolerance = 1e-3f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        std::vector<float> h_C_ref(m * n);
        {
            cuda::memory::Buffer<float> d_A(m * k);
            cuda::memory::Buffer<float> d_B(k * n);
            cuda::memory::Buffer<float> d_C(m * n);
            d_A.copy_from(h_A.data(), m * k);
            d_B.copy_from(h_B.data(), k * n);
            cuda::neural::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);
            d_C.copy_to(h_C_ref.data(), m * n);
        }

        // Each rank runs the genuine multi-GPU path; all ranks must match the reference.
        std::vector<std::vector<float>> h_results(device_count, std::vector<float>(m * n));
        run_per_rank(device_count, [&](int d) {
            cuda::memory::Buffer<float> d_A(m * k);
            cuda::memory::Buffer<float> d_B(k * n);
            cuda::memory::Buffer<float> d_C(m * n);
            d_A.copy_from(h_A.data(), m * k);
            d_B.copy_from(h_B.data(), k * n);

            auto result = DistributedMatmul::matmul_multi_gpu(d_A.data(), d_B.data(), d_C.data(), m, n, k);
            ASSERT_TRUE(result.ok()) << result.error_message;

            d_C.copy_to(h_results[d].data(), m * n);
        });

        for (int rank = 0; rank < device_count; ++rank) {
            SCOPED_TRACE("rank " + std::to_string(rank));
            EXPECT_TRUE(arrays_near(h_C_ref.data(), h_results[rank].data(), m * n, kTolerance))
                << "Multi-GPU all-gathered matmul result on rank " << rank << " differs from single-GPU reference";
        }
    }

    TEST_F(DistributedMatmulTest, MultiGpu_AlphaBeta) {
        int device_count = DeviceMesh::instance().device_count();
        if (device_count < 2) {
            GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU matmul test";
        }
        const char* nccl_test_env = std::getenv("NCCL_TESTS_AVAILABLE");
        if (nccl_test_env == nullptr) {
            GTEST_SKIP() << "Multi-GPU matmul requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
        }

        if (!multigpu_nccl_ready()) {
            GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
        }
        auto& ctx = cuda::nccl::NcclContext::instance();

        const int m = 6 * device_count - 1;
        const int n = 48, k = 32;
        constexpr float kTolerance = 1e-3f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        DistributedMatmulOptions opts;
        opts.alpha = 2.0f;
        opts.beta = 0.5f;

        std::vector<float> h_C_init(m * n);
        fill_constant(h_C_init.data(), m * n, 1.0f);
        std::vector<float> h_C_ref(m * n);
        {
            cuda::memory::Buffer<float> d_A(m * k);
            cuda::memory::Buffer<float> d_B(k * n);
            cuda::memory::Buffer<float> d_C(m * n);
            d_A.copy_from(h_A.data(), m * k);
            d_B.copy_from(h_B.data(), k * n);
            d_C.copy_from(h_C_init.data(), m * n);

            cuda::neural::MatmulOptions neural_opts;
            neural_opts.alpha = opts.alpha;
            neural_opts.beta = opts.beta;
            cuda::neural::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k, neural_opts);
            d_C.copy_to(h_C_ref.data(), m * n);
        }

        std::vector<std::vector<float>> h_results(device_count, std::vector<float>(m * n));
        run_per_rank(device_count, [&](int d) {
            cuda::memory::Buffer<float> d_A(m * k);
            cuda::memory::Buffer<float> d_B(k * n);
            cuda::memory::Buffer<float> d_C(m * n);
            d_A.copy_from(h_A.data(), m * k);
            d_B.copy_from(h_B.data(), k * n);
            d_C.copy_from(h_C_init.data(), m * n);

            auto result = DistributedMatmul::matmul_multi_gpu(d_A.data(), d_B.data(), d_C.data(), m, n, k, opts);
            ASSERT_TRUE(result.ok()) << result.error_message;

            d_C.copy_to(h_results[d].data(), m * n);
        });

        for (int rank = 0; rank < device_count; ++rank) {
            SCOPED_TRACE("rank " + std::to_string(rank));
            EXPECT_TRUE(arrays_near(h_C_ref.data(), h_results[rank].data(), m * n, kTolerance))
                << "Multi-GPU alpha/beta matmul result on rank " << rank << " differs from single-GPU reference";
        }
    }

    // Shapes where a rank's row slice would be empty must be rejected with ncclInvalidArgument
    // before entering the collective; guards are rank-independent so every rank errors alike.
    TEST_F(DistributedMatmulTest, MultiGpu_RejectsBadShapes) {
        int device_count = DeviceMesh::instance().device_count();
        if (device_count < 2) {
            GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU matmul test";
        }
        const char* nccl_test_env = std::getenv("NCCL_TESTS_AVAILABLE");
        if (nccl_test_env == nullptr) {
            GTEST_SKIP() << "Multi-GPU matmul requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
        }

        if (!multigpu_nccl_ready()) {
            GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
        }
        auto& ctx = cuda::nccl::NcclContext::instance();

        // m=1 leaves the last rank with no rows; m < n_dev exercises the same guard.
        const int m = 1, n = 8, k = 8;
        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        auto bad_shape = [&](int d) {
            cuda::memory::Buffer<float> d_A(m * k);
            cuda::memory::Buffer<float> d_B(k * n);
            cuda::memory::Buffer<float> d_C(m * n);
            d_A.copy_from(h_A.data(), m * k);
            d_B.copy_from(h_B.data(), k * n);

            auto result = DistributedMatmul::matmul_multi_gpu(d_A.data(), d_B.data(), d_C.data(), m, n, k);
            EXPECT_EQ(static_cast<int>(result.code), static_cast<int>(ncclInvalidArgument)) << "expected ncclInvalidArgument for m=" << m << ", got " << result.error_message;

            // Transposed operands are rejected on the row-split path regardless of shape.
            DistributedMatmulOptions transp;
            transp.trans_a = true;
            auto result_t = DistributedMatmul::matmul_multi_gpu(d_A.data(), d_B.data(), d_C.data(), m + 100, n, k, transp);
            EXPECT_EQ(static_cast<int>(result_t.code), static_cast<int>(ncclInvalidArgument)) << "transposed operands must be rejected on the row-split path";
        };
        run_per_rank(device_count, bad_shape);
    }

    // matmul_async must take the multi-GPU row-split path when multiple devices are visible
    // and surface its NcclResult failure as an exception.
    TEST_F(DistributedMatmulTest, MultiGpu_MatmulAsyncSurfacesMultiGpuErrors) {
        int device_count = DeviceMesh::instance().device_count();
        if (device_count < 2) {
            GTEST_SKIP() << "Need at least 2 GPUs for multi-GPU matmul test";
        }
        const char* nccl_test_env = std::getenv("NCCL_TESTS_AVAILABLE");
        if (nccl_test_env == nullptr) {
            GTEST_SKIP() << "Multi-GPU matmul requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
        }
        if (!multigpu_nccl_ready()) {
            GTEST_SKIP() << "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
        }

        const int m = 4 * device_count;
        const int n = 8, k = 8;
        std::vector<float> h_A(m * k, 1.0f), h_B(k * n, 1.0f);

        DistributedMatmulOptions options;
        options.trans_a = true;
        EXPECT_THROW(run_per_rank(device_count,
                                  [&](int d) {
                                      (void)d;
                                      cuda::memory::Buffer<float> d_A(m * k), d_B(k * n), d_C(m * n);
                                      d_A.copy_from(h_A.data(), h_A.size());
                                      d_B.copy_from(h_B.data(), h_B.size());
                                      DistributedMatmul::matmul_async(d_A.data(), d_B.data(), d_C.data(), m, n, k, nullptr, options);
                                  }),
                     cuda::nccl::NcclException)
            << "matmul_async must use the multi-GPU path (which rejects transposes) and throw on failure";
    }

    TEST_F(DistributedMatmulTest, SmallMatrix) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "SmallMatrix requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 12, n = 12, k = 12;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_ref(m * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_ref.data(), m, n, k);
        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C_ref(m * n);
        std::vector<float> h_C(m * n);
        d_C_ref.copy_to(h_C_ref.data(), m * n);
        d_C.copy_to(h_C.data(), m * n);

        EXPECT_TRUE(arrays_near(h_C_ref.data(), h_C.data(), m * n, kTolerance)) << "Small matrix test failed";
    }

    TEST_F(DistributedMatmulTest, WideMatrix) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "WideMatrix requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 128, n = 512, k = 64;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_ref(m * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_ref.data(), m, n, k);
        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C_ref(m * n);
        std::vector<float> h_C(m * n);
        d_C_ref.copy_to(h_C_ref.data(), m * n);
        d_C.copy_to(h_C.data(), m * n);

        EXPECT_TRUE(arrays_near(h_C_ref.data(), h_C.data(), m * n, kTolerance)) << "Wide matrix test failed";
    }

    TEST_F(DistributedMatmulTest, TallMatrix) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "TallMatrix requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 512, n = 128, k = 64;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_ref(m * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_ref.data(), m, n, k);
        DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C_ref(m * n);
        std::vector<float> h_C(m * n);
        d_C_ref.copy_to(h_C_ref.data(), m * n);
        d_C.copy_to(h_C.data(), m * n);

        EXPECT_TRUE(arrays_near(h_C_ref.data(), h_C.data(), m * n, kTolerance)) << "Tall matrix test failed";
    }

    TEST_F(DistributedMatmulTest, StrategyDataParallel) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "StrategyDataParallel requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 128, n = 64, k = 32;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        DistributedMatmulOptions opts;
        opts.strategy = ParallelismStrategy::DataParallel;

        EXPECT_NO_THROW(DistributedMatmul::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k, opts));
    }

    TEST_F(DistributedMatmulTest, MatmulSingleGpu) {
        const int m = 64, n = 64, k = 64;
        constexpr float kTolerance = 1e-4f;

        std::vector<float> h_A(m * k);
        std::vector<float> h_B(k * n);
        fill_random(h_A.data(), m * k);
        fill_random(h_B.data(), k * n);

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C_ref(m * n);
        cuda::memory::Buffer<float> d_C(m * n);

        d_A.copy_from(h_A.data(), m * k);
        d_B.copy_from(h_B.data(), k * n);

        cuda::neural::matmul(d_A.data(), d_B.data(), d_C_ref.data(), m, n, k);

        DistributedMatmul::matmul_single_gpu(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        std::vector<float> h_C_ref(m * n);
        std::vector<float> h_C(m * n);
        d_C_ref.copy_to(h_C_ref.data(), m * n);
        d_C.copy_to(h_C.data(), m * n);

        EXPECT_TRUE(arrays_near(h_C_ref.data(), h_C.data(), m * n, kTolerance)) << "matmul_single_gpu test failed";
    }

    // matmul_async must accept and use a stream; here verify the call accepts one, leaves it
    // drained, and produces the right product. Stream binding itself is covered by the
    // scoped-restore case below.
    TEST_F(DistributedMatmulTest, MatmulAsyncAcceptsAStreamAndProducesTheProduct) {
        if (on_multi_gpu_host()) {
            GTEST_SKIP() << "MatmulAsyncAcceptsAStreamAndProducesTheProduct requires a single visible CUDA device; multi-GPU matmul is covered by the MultiGpu_* tests";
        }
        const int m = 8, n = 8, k = 8;

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C(m * n);
        std::vector<float> h_A(m * k, 1.0f), h_B(k * n, 1.0f);
        d_A.copy_from(h_A.data(), h_A.size());
        d_B.copy_from(h_B.data(), h_B.size());
        CUDA_CHECK(cudaMemset(d_C.data(), 0, m * n * sizeof(float)));

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        DistributedMatmul mm;
        mm.matmul_async(d_A.data(), d_B.data(), d_C.data(), m, n, k, stream, DistributedMatmulOptions {});

        CUDA_CHECK(cudaStreamSynchronize(stream));
        EXPECT_EQ(cudaStreamQuery(stream), cudaSuccess) << "the stream must be drained after the caller synchronises it";

        std::vector<float> h_C(m * n, 0.0f);
        d_C.copy_to(h_C.data(), h_C.size());
        for (int i = 0; i < m * n; ++i) {
            ASSERT_FLOAT_EQ(h_C[i], 8.0f) << "element " << i;
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    // Process-wide handle: stream binding must not persist past a call that requested it.
    TEST_F(DistributedMatmulTest, MatmulDoesNotLeakItsStreamOntoTheSharedHandle) {
        const int m = 4, n = 4, k = 4;

        cuda::memory::Buffer<float> d_A(m * k);
        cuda::memory::Buffer<float> d_B(k * n);
        cuda::memory::Buffer<float> d_C(m * n);
        std::vector<float> h_all(m * k, 1.0f);
        d_A.copy_from(h_all.data(), m * k);
        d_B.copy_from(h_all.data(), k * n);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        cuda::neural::MatmulOptions opts;
        opts.stream = stream;
        cuda::neural::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k, opts);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Without a stream: must use the null stream, not `stream` above.
        cuda::neural::matmul(d_A.data(), d_B.data(), d_C.data(), m, n, k);

        const cudaError_t on_old = cudaStreamQuery(stream);
        EXPECT_EQ(on_old, cudaSuccess) << "the second call must not have queued work on the first call's stream";

        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

}  // namespace
