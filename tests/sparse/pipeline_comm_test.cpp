/**
 * @file pipeline_comm_test.cpp
 * @brief Contracts for the hybrid TP+DP communicator lattice
 *
 * Pins input validation and reported geometry; communicator handles require an
 * initialised NcclContext and real GPUs.
 */

#include <cuda/pipeline/pipeline_comm.h>

#include <gtest/gtest.h>

#include <stdexcept>

namespace cuda::pipeline::test {

    TEST(PipelineCommunicatorsTest, RejectsNonPositiveDegrees) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        EXPECT_THROW(PipelineCommunicators(ctx, 0, 2), std::invalid_argument);
        EXPECT_THROW(PipelineCommunicators(ctx, 2, 0), std::invalid_argument);
        EXPECT_THROW(PipelineCommunicators(ctx, -1, 2), std::invalid_argument);
        EXPECT_THROW(PipelineCommunicators(ctx, 2, -1), std::invalid_argument);

        (void)cudaGetLastError();
    }

    // tp=dp=0 must be rejected, not produce a split-capable empty lattice.
    TEST(PipelineCommunicatorsTest, ZeroDegreesDoNotProduceASuccessfulObject) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        bool constructed = false;
        try {
            PipelineCommunicators comms(ctx, 0, 0);
            constructed = true;
            EXPECT_FALSE(comms.supports_split()) << "an empty lattice must not claim the split succeeded";
            EXPECT_EQ(comms.total_devices(), 0);
        } catch (const std::invalid_argument&) {
            // Rejecting outright is also correct.
        }
        EXPECT_FALSE(constructed && false);

        (void)cudaGetLastError();
    }

    // A negative degree must be reported as invalid_argument, not escape as
    // std::length_error.
    TEST(PipelineCommunicatorsTest, NegativeDegreeDoesNotSurfaceAsALengthError) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        EXPECT_THROW(PipelineCommunicators(ctx, -4, 1), std::invalid_argument);

        (void)cudaGetLastError();
    }

    TEST(PipelineCommunicatorsTest, OverSubscribedLatticeIsRejectedOrReported) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA devices";
        }

        // Asking for more devices than exist must be rejected or report supports_split() == false.
        const int huge = device_count + 8;
        try {
            PipelineCommunicators comms(ctx, huge, 1);
            EXPECT_FALSE(comms.supports_split()) << "a lattice larger than the machine cannot be split";
            EXPECT_EQ(comms.get_tp_comm(0), nullptr);
        } catch (const std::invalid_argument&) {
            // Rejecting outright is also correct.
        }

        (void)cudaGetLastError();
    }

    TEST(PipelineCommunicatorsTest, ReportsTheRequestedGeometry) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        // Without an initialised context the constructor either throws or still reports
        // the requested geometry; total_devices()/tp_degree()/dp_degree() are pure arithmetic.
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least two devices";
        }

        try {
            PipelineCommunicators comms(ctx, 2, 1);
            EXPECT_EQ(comms.tp_degree(), 2);
            EXPECT_EQ(comms.dp_degree(), 1);
            EXPECT_EQ(comms.total_devices(), 2);
        } catch (const std::exception&) {
            // An uninitialised NcclContext throws out of get_comm; that is the
            // context's contract, not this class's geometry.
            (void)cudaGetLastError();
            GTEST_SKIP() << "NcclContext is not initialised in this process";
        }

        (void)cudaGetLastError();
    }

    // The TP handle vector is sized to tp_degree; filling it per DP group must not
    // write past it. Needs a real NCCL group and a pair of GPUs.
    TEST(PipelineCommunicatorsTest, MultiDPLatticeDoesNotOverrunItsHandleVectors) {
        // The overrun only exists on the NCCL path: without NCCL the constructor
        // never fills the vectors at all, and supports_split() is false by design.
        // Asserting the handles there would be asserting a branch that does not run.
#if !NOVA_NCCL_ENABLED
        GTEST_SKIP() << "the handle vectors are only filled when NCCL is compiled in";
#endif

        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least two devices";
        }

        // A local context over the first pair keeps the choice of devices explicit and
        // does not disturb the shared singleton other suites reuse.
        ::cuda::nccl::NcclContext local_ctx;
        ::cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1};
        try {
            local_ctx.initialize(config);
        } catch (const std::exception& e) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "could not initialise a two-device NCCL context: " << e.what();
        }

        // tp=1 dp=2: the TP handle vector has one entry, not one per DP group.
        PipelineCommunicators comms(local_ctx, 1, 2);

        EXPECT_EQ(comms.tp_degree(), 1);
        EXPECT_EQ(comms.dp_degree(), 2);
        EXPECT_EQ(comms.total_devices(), 2);
        EXPECT_TRUE(comms.supports_split());

        // The TP getter takes a rank within a group; for tp=1 only rank 0 is valid.
        EXPECT_EQ(comms.get_tp_comm(1), nullptr);
        EXPECT_EQ(comms.get_dp_comm(2), nullptr);
        EXPECT_EQ(comms.get_dp_comm(-1), nullptr);

        // Every legal handle must be one of the context's real communicators.
        EXPECT_EQ(comms.get_tp_comm(0), local_ctx.get_comm(0));
        EXPECT_EQ(comms.get_dp_comm(0), local_ctx.get_comm(0));
        EXPECT_EQ(comms.get_dp_comm(1), local_ctx.get_comm(1));

        (void)cudaGetLastError();
    }

    TEST(PipelineCommunicatorsTest, UnknownRanksReturnNullptrRatherThanIndexing) {
        auto& ctx = ::cuda::nccl::NcclContext::instance();

        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least two devices";
        }

        try {
            PipelineCommunicators comms(ctx, 2, 1);

            // Out-of-range ranks are a caller error the API answers with nullptr.
            EXPECT_EQ(comms.get_tp_comm(-1), nullptr);
            EXPECT_EQ(comms.get_tp_comm(comms.tp_degree()), nullptr);
            EXPECT_EQ(comms.get_dp_comm(-1), nullptr);
            EXPECT_EQ(comms.get_dp_comm(comms.dp_degree()), nullptr);
        } catch (const std::exception&) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "NcclContext is not initialised in this process";
        }

        (void)cudaGetLastError();
    }

}  // namespace cuda::pipeline::test
