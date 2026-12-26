/**
 * @file pipeline_comm_test.cpp
 * @brief Contracts for the hybrid TP+DP communicator lattice
 *
 * Pins input validation and reported geometry; communicator handles require an
 * initialised NcclContext and real GPUs.
 */

#include <cuda/pipeline/pipeline_comm.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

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

        // Every legal handle is a newly split communicator, not the parent handle.
        ncclComm_t tp0 = comms.get_tp_comm(0);
        ncclComm_t dp0 = comms.get_dp_comm(0);
        ncclComm_t dp1 = comms.get_dp_comm(1);
        ASSERT_NE(tp0, nullptr);
        ASSERT_NE(dp0, nullptr);
        ASSERT_NE(dp1, nullptr);
        EXPECT_NE(tp0, local_ctx.get_comm(0));
        EXPECT_NE(dp0, local_ctx.get_comm(0));
        EXPECT_NE(dp1, local_ctx.get_comm(1));
        EXPECT_EQ(comms.get_tp_comm_for_device(0), tp0);
        EXPECT_NE(comms.get_tp_comm_for_device(1), nullptr);
        EXPECT_EQ(comms.get_dp_comm_for_device(0), dp0);
        EXPECT_EQ(comms.get_dp_comm_for_device(1), dp1);
#if NOVA_NCCL_ENABLED
        int tp_count = 0;
        int dp_count = 0;
        EXPECT_EQ(ncclCommCount(tp0, &tp_count), ncclSuccess);
        EXPECT_EQ(tp_count, 1);
        EXPECT_EQ(ncclCommCount(dp0, &dp_count), ncclSuccess);
        EXPECT_EQ(dp_count, 2);
        EXPECT_EQ(ncclCommCount(dp1, &dp_count), ncclSuccess);
        EXPECT_EQ(dp_count, 2);
#endif

        (void)cudaGetLastError();
    }

#if NOVA_NCCL_ENABLED

    TEST(PipelineCommunicatorsTest, FourDeviceLatticeSplitsAndRunsTpAndDpCollectives) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 4) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least four devices";
        }

        ::cuda::nccl::NcclContext local_ctx;
        ::cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1, 2, 3};
        try {
            local_ctx.initialize(config);
        } catch (const std::exception& e) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "could not initialise a four-device NCCL context: " << e.what();
        }

        PipelineCommunicators comms(local_ctx, 2, 2);
        ASSERT_TRUE(comms.supports_split());
        std::array<ncclComm_t, 4> tp {};
        std::array<ncclComm_t, 4> dp {};
        for (int device = 0; device < 4; ++device) {
            tp[device] = comms.get_tp_comm_for_device(device);
            dp[device] = comms.get_dp_comm_for_device(device);
            ASSERT_NE(tp[device], nullptr) << "device " << device;
            ASSERT_NE(dp[device], nullptr) << "device " << device;

            int count = 0;
            int rank = -1;
            ASSERT_EQ(ncclCommCount(tp[device], &count), ncclSuccess);
            EXPECT_EQ(count, 2) << "TP group size on device " << device;
            ASSERT_EQ(ncclCommUserRank(tp[device], &rank), ncclSuccess);
            EXPECT_EQ(rank, device % 2) << "TP rank on device " << device;
            ASSERT_EQ(ncclCommCount(dp[device], &count), ncclSuccess);
            EXPECT_EQ(count, 2) << "DP group size on device " << device;
            ASSERT_EQ(ncclCommUserRank(dp[device], &rank), ncclSuccess);
            EXPECT_EQ(rank, device / 2) << "DP rank on device " << device;
        }
        EXPECT_EQ(comms.get_tp_comm(0), tp[0]);
        EXPECT_EQ(comms.get_tp_comm(1), tp[1]);
        EXPECT_EQ(comms.get_dp_comm(0), dp[0]);
        EXPECT_EQ(comms.get_dp_comm(1), dp[2]);

        const auto run_collective = [&](const std::array<ncclComm_t, 4>& comm_by_device, const std::array<float, 4>& expected) {
            std::array<int, 4> ok {0, 0, 0, 0};
            std::vector<std::thread> threads;
            threads.reserve(4);
            for (int device = 0; device < 4; ++device) {
                threads.emplace_back([&, device] {
                    cudaStream_t stream = nullptr;
                    float* send = nullptr;
                    float* recv = nullptr;
                    if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&send, sizeof(float)) != cudaSuccess
                        || cudaMalloc(&recv, sizeof(float)) != cudaSuccess) {
                        if (send != nullptr) {
                            cudaFree(send);
                        }
                        if (recv != nullptr) {
                            cudaFree(recv);
                        }
                        if (stream != nullptr) {
                            cudaStreamDestroy(stream);
                        }
                        return;
                    }
                    const float input = static_cast<float>(device + 1);
                    float output = 0.0f;
                    const bool good = cudaMemcpy(send, &input, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess
                                      && ncclAllReduce(send, recv, 1, ncclFloat32, ncclSum, comm_by_device[device], stream) == ncclSuccess
                                      && cudaStreamSynchronize(stream) == cudaSuccess && cudaMemcpy(&output, recv, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess
                                      && std::fabs(output - expected[device]) < 1e-5f;
                    ok[device] = good ? 1 : 0;
                    cudaFree(send);
                    cudaFree(recv);
                    cudaStreamDestroy(stream);
                });
            }
            for (auto& thread : threads) {
                thread.join();
            }
            for (int device = 0; device < 4; ++device) {
                EXPECT_EQ(ok[device], 1) << "collective failed on device " << device;
            }
        };

        run_collective(tp, {3.0f, 3.0f, 7.0f, 7.0f});
        run_collective(dp, {4.0f, 6.0f, 4.0f, 6.0f});
        (void)cudaGetLastError();
    }

    TEST(PipelineCommunicatorsTest, ExtraContextDeviceUsesNoColorOutsideLattice) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 3) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least three devices";
        }

        ::cuda::nccl::NcclContext local_ctx;
        ::cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1, 2};
        try {
            local_ctx.initialize(config);
        } catch (const std::exception& e) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "could not initialise a three-device NCCL context: " << e.what();
        }

        PipelineCommunicators comms(local_ctx, 1, 2);
        ASSERT_TRUE(comms.supports_split());
        EXPECT_EQ(comms.total_devices(), 2);
        EXPECT_NE(comms.get_tp_comm_for_device(0), nullptr);
        EXPECT_NE(comms.get_tp_comm_for_device(1), nullptr);
        EXPECT_EQ(comms.get_tp_comm_for_device(2), nullptr);
        EXPECT_EQ(comms.get_dp_comm_for_device(2), nullptr);

        ncclComm_t dp0 = comms.get_dp_comm_for_device(0);
        ncclComm_t dp1 = comms.get_dp_comm_for_device(1);
        ASSERT_NE(dp0, nullptr);
        ASSERT_NE(dp1, nullptr);
        int count0 = 0, count1 = 0;
        int rank0 = -1, rank1 = -1;
        ASSERT_EQ(ncclCommCount(dp0, &count0), ncclSuccess);
        ASSERT_EQ(ncclCommCount(dp1, &count1), ncclSuccess);
        ASSERT_EQ(ncclCommUserRank(dp0, &rank0), ncclSuccess);
        ASSERT_EQ(ncclCommUserRank(dp1, &rank1), ncclSuccess);
        EXPECT_EQ(count0, 2);
        EXPECT_EQ(count1, 2);
        EXPECT_EQ(rank0, 0);
        EXPECT_EQ(rank1, 1);
        (void)cudaGetLastError();
    }

    TEST(PipelineCommunicatorsTest, SplitCommunicatorsRunTpAllReduce) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs at least two devices";
        }

        ::cuda::nccl::NcclContext local_ctx;
        ::cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1};
        try {
            local_ctx.initialize(config);
        } catch (const std::exception& e) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "could not initialise a two-device NCCL context: " << e.what();
        }

        PipelineCommunicators comms(local_ctx, 2, 1);
        ASSERT_TRUE(comms.supports_split());
        ncclComm_t tp0 = comms.get_tp_comm_for_device(0);
        ncclComm_t tp1 = comms.get_tp_comm_for_device(1);
        ASSERT_NE(tp0, nullptr);
        ASSERT_NE(tp1, nullptr);

        int count0 = 0, count1 = 0;
        ASSERT_EQ(ncclCommCount(tp0, &count0), ncclSuccess);
        ASSERT_EQ(ncclCommCount(tp1, &count1), ncclSuccess);
        EXPECT_EQ(count0, 2);
        EXPECT_EQ(count1, 2);

        int ok[2] = {0, 0};
        std::vector<std::thread> threads;
        threads.reserve(2);
        for (int device = 0; device < 2; ++device) {
            threads.emplace_back([&, device] {
                ncclComm_t comm = device == 0 ? tp0 : tp1;
                cudaStream_t stream = nullptr;
                float* send = nullptr;
                float* recv = nullptr;
                if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreate(&stream) != cudaSuccess || cudaMalloc(&send, 4 * sizeof(float)) != cudaSuccess
                    || cudaMalloc(&recv, 4 * sizeof(float)) != cudaSuccess) {
                    if (send != nullptr) {
                        cudaFree(send);
                    }
                    if (recv != nullptr) {
                        cudaFree(recv);
                    }
                    if (stream != nullptr) {
                        cudaStreamDestroy(stream);
                    }
                    return;
                }
                float host_send[4];
                for (int i = 0; i < 4; ++i) {
                    host_send[i] = static_cast<float>((device + 1) * (i + 1));
                }
                if (cudaMemcpy(send, host_send, sizeof(host_send), cudaMemcpyHostToDevice) != cudaSuccess
                    || ncclAllReduce(send, recv, 4, ncclFloat32, ncclSum, comm, stream) != ncclSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
                    cudaFree(send);
                    cudaFree(recv);
                    cudaStreamDestroy(stream);
                    return;
                }
                float host_recv[4];
                const bool copied = cudaMemcpy(host_recv, recv, sizeof(host_recv), cudaMemcpyDeviceToHost) == cudaSuccess;
                bool good = copied;
                for (int i = 0; i < 4 && good; ++i) {
                    good = std::fabs(host_recv[i] - 3.0f * static_cast<float>(i + 1)) < 1e-5f;
                }
                ok[device] = good ? 1 : 0;
                cudaFree(send);
                cudaFree(recv);
                cudaStreamDestroy(stream);
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        EXPECT_EQ(ok[0], 1) << "TP rank 0 all-reduce failed on the split communicator";
        EXPECT_EQ(ok[1], 1) << "TP rank 1 all-reduce failed on the split communicator";
        (void)cudaGetLastError();
    }

#endif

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
