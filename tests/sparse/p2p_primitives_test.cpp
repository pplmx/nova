/**
 * @file p2p_primitives_test.cpp
 * @brief Contracts for the peer-to-peer send/receive primitives
 */

#include <cuda/pipeline/p2p_primitives.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include "cuda_alloc_injection.h"

#include <string>

#include <stdexcept>
#include <vector>

namespace cuda::pipeline::test {

    namespace {

        int current_device() {
            int device = -1;
            cudaGetDevice(&device);
            return device;
        }

        // A device pair the rest of the suite does not touch, so enabling peer access
        // here cannot collide with another test's state.
        constexpr int kSrcDevice = 0;
        constexpr int kDstDevice = 1;

        bool peer_pair_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
                return false;
            }
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, kSrcDevice, kDstDevice) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return can_access != 0;
        }

    }  // namespace

    // The constructor creates send_event_ before peer access probing; a later throw must
    // still release it.
    TEST(P2PSendRecvTest, ReleasesTheSendEventWhenConstructionFails) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs two visible devices, found " << device_count;
        }

        // Check the injection is reachable before asserting on it; --wrap resolves at link time.
        cuda_test::reset_event_count();
        cuda_test::fail_event_after(0);
        cudaEvent_t probe = nullptr;
        const bool injection_works = cudaEventCreate(&probe) != cudaSuccess;
        cuda_test::stop_failing_events();
        if (probe != nullptr) {
            cudaEventDestroy(probe);
        }
        if (!injection_works) {
            GTEST_SKIP() << "cudaEventCreate injection does not reach this translation unit";
        }

        // Under -O3 the library call can be inlined past --wrap, so restrict the injection
        // check to unoptimised builds.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__) || defined(__OPTIMIZE__)
        GTEST_SKIP() << "cudaEventCreate injection does not reach library-internal calls in this build "
                        "(sanitizer instrumentation or optimisation resolves the symbol past --wrap)";
#endif

        const int original = current_device();
        ASSERT_EQ(cudaSetDevice(kSrcDevice), cudaSuccess);

        cuda_test::reset_event_count();

        // The first creation succeeds, the second fails.
        cuda_test::fail_event_after(1);
        EXPECT_THROW((void)P2PSendRecv(kSrcDevice, kDstDevice), std::exception) << "the second event creation was expected to fail";
        cuda_test::stop_failing_events();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "the send event must be destroyed when the receive event cannot be created";
        EXPECT_EQ(current_device(), kSrcDevice) << "a failed construction must restore the caller's device";
        EXPECT_EQ(cudaSetDevice(original), cudaSuccess);
    }

    TEST(P2PSendRecvTest, ExposesTheDevicePairItWasBuiltFor) {
        // Needs two visible devices; skip otherwise.
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs two visible devices, found " << device_count;
        }

        P2PSendRecv p2p(kSrcDevice, kDstDevice);

        EXPECT_EQ(p2p.src_device(), kSrcDevice);
        EXPECT_EQ(p2p.dst_device(), kDstDevice);

        // On this hardware the pair supports peer access; the flag is what the
        // operations gate on.
        EXPECT_EQ(p2p.has_peer_access(), peer_pair_available());
    }

    // The constructor must select the source device before enabling peer access.
    TEST(P2PSendRecvTest, ConstructsRegardlessOfTheCallersCurrentDevice) {
        if (!peer_pair_available()) {
            GTEST_SKIP() << "no peer access between the test devices";
        }

        const int original = current_device();
        // Sit on the destination, then build a pair whose source is the other one.
        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);

        EXPECT_NO_THROW({
            P2PSendRecv p2p(kSrcDevice, kDstDevice);
            EXPECT_EQ(p2p.src_device(), kSrcDevice);
        });

        EXPECT_EQ(current_device(), kDstDevice) << "constructing must not migrate the calling thread";
        EXPECT_EQ(cudaSetDevice(original), cudaSuccess);
    }

    // A second object for the same pair must tolerate peer access already being enabled.
    TEST(P2PSendRecvTest, TwoObjectsForTheSamePairCanCoexist) {
        if (!peer_pair_available()) {
            GTEST_SKIP() << "no peer access between the test devices";
        }

        EXPECT_NO_THROW({
            P2PSendRecv first(kSrcDevice, kDstDevice);
            P2PSendRecv second(kSrcDevice, kDstDevice);
            EXPECT_TRUE(first.has_peer_access());
            EXPECT_TRUE(second.has_peer_access());
        });
    }

    TEST(P2PSendRecvTest, SendAndReceiveDoNotMigrateTheCaller) {
        if (!peer_pair_available()) {
            GTEST_SKIP() << "no peer access between the test devices";
        }

        const int original = current_device();
        const size_t bytes = 64 * sizeof(float);

        // cudaMemcpyPeerAsync requires device pointers on both sides, so allocate
        // one buffer per device rather than using host vectors.
        void* source = nullptr;
        void* destination = nullptr;
        ASSERT_EQ(cudaSetDevice(kSrcDevice), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&source, bytes), cudaSuccess);
        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&destination, bytes), cudaSuccess);
        ASSERT_EQ(cudaMemset(destination, 0, bytes), cudaSuccess);

        P2PSendRecv p2p(kSrcDevice, kDstDevice);
        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        const int before = current_device();

        p2p.recv_async(destination, bytes, nullptr);
        EXPECT_EQ(current_device(), before) << "recv_async must not migrate the caller";

        p2p.send_async(source, bytes, nullptr);
        EXPECT_EQ(current_device(), before) << "send_async must not migrate the caller";

        p2p.wait_send();
        p2p.wait_recv();
        EXPECT_EQ(current_device(), before) << "waits must not migrate the caller";

        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        cudaFree(destination);
        ASSERT_EQ(cudaSetDevice(kSrcDevice), cudaSuccess);
        cudaFree(source);
        EXPECT_EQ(cudaSetDevice(original), cudaSuccess);
    }

    // send_async() with no registered destination must report an error, not drop data.
    TEST(P2PSendRecvTest, SendWithoutARegisteredDestinationFailsLoudly) {
        if (!peer_pair_available()) {
            GTEST_SKIP() << "no peer access between the test devices";
        }

        P2PSendRecv p2p(kSrcDevice, kDstDevice);
        std::vector<float> source(32, 2.0f);

        EXPECT_THROW(p2p.send_async(source.data(), source.size() * sizeof(float), nullptr), std::runtime_error) << "a send with nowhere to go must not report success";
    }

    TEST(P2PSendRecvTest, OperationsWithoutPeerAccessFailLoudly) {
        int count = 0;
        ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);

        // Pick a pair the topology says cannot reach each other, if any.
        int unsupported_src = -1, unsupported_dst = -1;
        for (int a = 0; a < count && unsupported_src < 0; ++a) {
            for (int b = 0; b < count; ++b) {
                if (a == b) {
                    continue;
                }
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    continue;
                }
                if (!can) {
                    unsupported_src = a;
                    unsupported_dst = b;
                    break;
                }
            }
        }
        if (unsupported_src < 0) {
            GTEST_SKIP() << "every device pair on this host supports peer access";
        }

        P2PSendRecv p2p(unsupported_src, unsupported_dst);
        ASSERT_FALSE(p2p.has_peer_access());

        std::vector<float> buffer(16, 0.0f);
        EXPECT_THROW(p2p.send_async(buffer.data(), sizeof(float) * 16, nullptr), std::runtime_error);
        EXPECT_THROW(p2p.recv_async(buffer.data(), sizeof(float) * 16, nullptr), std::runtime_error);
    }

    TEST(P2PCreateConnectionsTest, ConnectionsMatchTheMeshsPeerAccess) {
        // DeviceMesh is a process-wide singleton, so it cannot be constructed here;
        // initialise it and compare what create_p2p_connections builds against the
        // pair-access facts it reports.
        auto& mesh = ::cuda::mesh::DeviceMesh::instance();
        if (mesh.device_count() <= 0) {
            GTEST_SKIP() << "no CUDA devices to build a mesh from";
        }

        const auto connections = create_p2p_connections(mesh);

        const int count = mesh.device_count();
        int expected = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = i + 1; j < count; ++j) {
                if (mesh.can_access_peer(i, j)) {
                    ++expected;
                }
            }
        }
        EXPECT_EQ(static_cast<int>(connections.size()), expected) << "one connection per ordered pair that supports peer access";

        for (const auto& connection : connections) {
            ASSERT_NE(connection, nullptr);
            EXPECT_LT(connection->src_device(), connection->dst_device()) << "create_p2p_connections only builds the i < j direction";
        }
    }

    // send_async() may not copy more bytes than the destination buffer recv_async()
    // registered.
    TEST(P2PSendRecvTest, SendLargerThanTheRegisteredReceiveBufferIsRefused) {
        if (!peer_pair_available()) {
            GTEST_SKIP() << "no peer access between the test devices";
        }

        const int original = current_device();
        const size_t bytes = 64 * sizeof(float);

        void* source = nullptr;
        void* destination = nullptr;
        ASSERT_EQ(cudaSetDevice(kSrcDevice), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&source, 4 * bytes), cudaSuccess);  // source is big enough
        ASSERT_EQ(cudaMemset(source, 0, 4 * bytes), cudaSuccess) << "must memset on the owner device";
        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&destination, bytes), cudaSuccess);  // destination is not

        P2PSendRecv p2p(kSrcDevice, kDstDevice);
        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        p2p.recv_async(destination, bytes, nullptr);

        // Four times the registered size; assert the message so an unrelated copy error
        // cannot pass.
        try {
            p2p.send_async(source, 4 * bytes, nullptr);
            ADD_FAILURE() << "a send larger than the registered receive buffer was accepted";
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("exceeds the registered receive buffer"), std::string::npos) << "refused for a reason other than the size limit: " << what;
        }

        // The matching size still works, so the check is a limit and not a block.
        EXPECT_NO_THROW(p2p.send_async(source, bytes, nullptr));
        p2p.wait_send();
        p2p.wait_recv();

        ASSERT_EQ(cudaSetDevice(kDstDevice), cudaSuccess);
        cudaFree(destination);
        ASSERT_EQ(cudaSetDevice(kSrcDevice), cudaSuccess);
        cudaFree(source);
        EXPECT_EQ(cudaSetDevice(original), cudaSuccess);
    }

}  // namespace cuda::pipeline::test
