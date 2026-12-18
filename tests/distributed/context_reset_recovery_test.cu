/**
 * @file context_reset_recovery_test.cu
 * @brief A context reset must not leave library handles pointing at the old context.
 *
 * Singletons owning handles register a resetter run before cudaDeviceReset(); these cases
 * drive work, execute_isolated(), work again and require the second round to be correct.
 */

#include <gtest/gtest.h>

#include <cuda/distributed/all_gather.h>
#include <cuda/distributed/common.h>
#include <cuda/distributed/matmul.h>
#include <cuda/memory/buffer.h>
#include <cuda/memory/buffer-inl.h>
#include <cuda/mesh/device_mesh.h>
#include <cuda/nccl/nccl_context.h>
#include <cuda/neural/matmul.h>
#include <cuda/testing/test_isolation.h>

#include <cuda_runtime.h>

#include <cstdlib>
#include <vector>

#include "distributed_test_common.h"

namespace context_reset_recovery_test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

        bool multigpu_nccl_ready() {
            auto& ctx = cuda::nccl::NcclContext::instance();
            try {
                ctx.initialize();
            } catch (const std::exception&) {
                return false;
            }
            return cuda::distributed::test::heal_and_ready(ctx);
        }

        /// Why a multi-GPU case cannot run here, or an empty string when it can.
        std::string multigpu_skip_reason() {
            if (!device_available()) {
                return "no CUDA device";
            }
            // device_count() is 0 until initialize(); ask the same way as the sibling matmul
            // suite or every case skips on a multi-GPU host.
            auto& mesh = cuda::mesh::DeviceMesh::instance();
            mesh.initialize();
            if (mesh.device_count() < 2) {
                return "need at least 2 GPUs";
            }
            if (std::getenv("NCCL_TESTS_AVAILABLE") == nullptr) {
                return "multi-GPU matmul requires NCCL (set NCCL_TESTS_AVAILABLE=1)";
            }
            if (!multigpu_nccl_ready()) {
                return "NCCL not enabled / no >= 2 GPUs (set NCCL_TESTS_AVAILABLE=1)";
            }
            return {};
        }

        /// Runs the same reset the suite runs between isolated cases.
        void reset_like_execute_isolated() {
            auto context = cuda::testing::TestIsolationContext::create();
            context->execute_isolated([] {});
        }

        /// One genuine multi-GPU matmul call, cross-checked against a single-device reference.
        void run_multigpu_matmul_and_check(int device_count, const char* when) {
            const int m = 6 * device_count - 1;  // a partial last block, as the sibling suite uses
            const int n = 16, k = 8;

            std::vector<float> h_a(static_cast<size_t>(m) * k);
            std::vector<float> h_b(static_cast<size_t>(k) * n);
            for (size_t i = 0; i < h_a.size(); ++i) {
                h_a[i] = static_cast<float>(i % 7) - 3.0f;
            }
            for (size_t i = 0; i < h_b.size(); ++i) {
                h_b[i] = static_cast<float>(i % 5) - 2.0f;
            }

            std::vector<float> h_reference(static_cast<size_t>(m) * n, 0.0f);
            for (int row = 0; row < m; ++row) {
                for (int col = 0; col < n; ++col) {
                    double sum = 0.0;
                    for (int inner = 0; inner < k; ++inner) {
                        sum += static_cast<double>(h_a[static_cast<size_t>(row) * k + inner]) * static_cast<double>(h_b[static_cast<size_t>(inner) * n + col]);
                    }
                    h_reference[static_cast<size_t>(row) * n + col] = static_cast<float>(sum);
                }
            }

            std::vector<std::vector<float>> h_results(static_cast<size_t>(device_count), std::vector<float>(static_cast<size_t>(m) * n));
            cuda::distributed::test::run_per_rank(device_count, [&](int device) {
                cuda::memory::Buffer<float> d_a(h_a.size());
                cuda::memory::Buffer<float> d_b(h_b.size());
                cuda::memory::Buffer<float> d_c(static_cast<size_t>(m) * n);
                d_a.copy_from(h_a.data(), h_a.size());
                d_b.copy_from(h_b.data(), h_b.size());

                auto result = cuda::distributed::DistributedMatmul::matmul_multi_gpu(d_a.data(), d_b.data(), d_c.data(), m, n, k);
                ASSERT_TRUE(result.ok()) << when << ": " << result.error_message;

                d_c.copy_to(h_results[static_cast<size_t>(device)].data(), h_results[static_cast<size_t>(device)].size());
            });

            for (int rank = 0; rank < device_count; ++rank) {
                SCOPED_TRACE(std::string(when) + ", rank " + std::to_string(rank));
                for (size_t i = 0; i < h_reference.size(); ++i) {
                    ASSERT_NEAR(h_results[static_cast<size_t>(rank)][i], h_reference[i], 1e-3f) << "at element " << i;
                }
            }
        }

    }  // namespace

    // cuBLAS handles held in the matmul cache must be released before the context is reset
    // and recreated afterwards.
    TEST(ContextResetRecoveryTest, MultiGpuMatmulWorksAfterTheContextIsReset) {
        const std::string reason = multigpu_skip_reason();
        if (!reason.empty()) {
            GTEST_SKIP() << reason;
        }
        const int device_count = cuda::mesh::DeviceMesh::instance().device_count();

        run_multigpu_matmul_and_check(device_count, "before the reset");
        reset_like_execute_isolated();

        // reset() releases the NCCL context too; callers must re-establish it before collectives.
        ASSERT_TRUE(multigpu_nccl_ready()) << "NCCL could not be reinitialised on the new context";

        run_multigpu_matmul_and_check(device_count, "after the reset");
    }

    // Per-device stream cache must also be dropped on reset; stale streams report cudaSuccess
    // on sync/destroy and only fail when bound to a cuBLAS call.
    TEST(ContextResetRecoveryTest, MeshStreamsAreUsableAfterTheContextIsReset) {
        const std::string reason = multigpu_skip_reason();
        if (!reason.empty()) {
            GTEST_SKIP() << reason;
        }
        auto& mesh = cuda::mesh::DeviceMesh::instance();

        auto& streams = cuda::distributed::MeshStreams::instance();
        streams.initialize(mesh.device_count());
        ASSERT_NE(streams.get_stream(0), nullptr);

        reset_like_execute_isolated();

        // After reset, asking for a stream must create a new one on the current context.
        streams.initialize(mesh.device_count());
        cudaStream_t stream = streams.get_stream(0);
        ASSERT_NE(stream, nullptr);
        cudaError_t err = cudaStreamSynchronize(stream);
        EXPECT_EQ(err, cudaSuccess) << "the stream handed out after the reset is not usable: " << cudaGetErrorString(err);
        (void)cudaGetLastError();
    }

    // NcclContext caches a stream and communicator per device; reset must drop them too.
    TEST(ContextResetRecoveryTest, NcclContextReinitialisesAfterTheContextIsReset) {
        const std::string reason = multigpu_skip_reason();
        if (!reason.empty()) {
            GTEST_SKIP() << reason;
        }
        auto& ctx = cuda::nccl::NcclContext::instance();
        const int devices = ctx.device_count();
        ASSERT_GT(devices, 0);
        ASSERT_TRUE(ctx.has_nccl());

        reset_like_execute_isolated();

        EXPECT_FALSE(ctx.has_nccl()) << "the reset must leave NCCL uninitialised, not holding communicators from the old context";

        ctx.initialize();
        EXPECT_TRUE(ctx.has_nccl());
        EXPECT_EQ(ctx.device_count(), devices);

        cudaStream_t stream = ctx.get_stream(0);
        ASSERT_NE(stream, nullptr);
        cudaError_t err = cudaStreamSynchronize(stream);
        EXPECT_EQ(err, cudaSuccess) << "the stream handed out after reinitialising is not usable: " << cudaGetErrorString(err);
        (void)cudaGetLastError();
    }

}  // namespace context_reset_recovery_test
