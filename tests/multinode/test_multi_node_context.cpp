/**
 * @file test_multi_node_context.cpp
 * @brief Unit tests for multi-node context and hierarchical collectives
 *
 * Covers MultiNodeContext, HierarchicalAllReduce, and HierarchicalBarrier.
 * Skipped if NCCL is not enabled or multi-node is unavailable.
 */

#include <gtest/gtest.h>

#include "cuda/multinode/multi_node_context.h"

#include <cuda/nccl/nccl_types.h>

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include "cuda_alloc_injection.h"

#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>

namespace cuda::multinode {

    class MultiNodeContextTest : public ::testing::Test {
    protected:
        void SetUp() override {}

        void TearDown() override {
            auto& ctx = MultiNodeContext::instance();
            if (ctx.is_initialized()) {
                ctx.shutdown();
            }
        }
    };

    // initialize() creates both streams before setting initialized_, while shutdown() only
    // destroys them when initialized_. A failed second stream creation must still release the first.
    TEST_F(MultiNodeContextTest, AFailedInitializeReleasesTheStreamItAlreadyCreated) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        auto& ctx = MultiNodeContext::instance();
        if (ctx.is_initialized()) {
            ctx.shutdown();
        }

        cuda_test::reset_stream_count();

        // The first stream creation succeeds, the second fails.
        cuda_test::fail_stream_after(1);
        EXPECT_THROW(ctx.initialize(MultiNodeContext::NodeConfig {}), std::exception) << "the second stream creation was expected to fail";
        cuda_test::stop_failing_streams();

        EXPECT_FALSE(ctx.is_initialized()) << "a failed initialize must not report success";
        EXPECT_EQ(cuda_test::live_stream_count(), 0) << "the global stream must be destroyed when the local one cannot be created";
    }

    TEST_F(MultiNodeContextTest, GetInstanceReturnsSameObject) {
        auto& instance1 = MultiNodeContext::get_instance();
        auto& instance2 = MultiNodeContext::get_instance();
        EXPECT_EQ(&instance1, &instance2);
    }

    TEST_F(MultiNodeContextTest, InstanceMethodDelegatesToGetInstance) {
        auto& instance1 = MultiNodeContext::instance();
        auto& instance2 = MultiNodeContext::get_instance();
        EXPECT_EQ(&instance1, &instance2);
    }

    TEST_F(MultiNodeContextTest, DefaultStateNotInitialized) {
        auto& ctx = MultiNodeContext::instance();
        EXPECT_FALSE(ctx.is_initialized());
    }

    TEST_F(MultiNodeContextTest, SingleNodeInitialization) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 1;
        config.local_rank = 0;
        config.local_size = 1;
        config.node_id = 0;
        config.hostname = "localhost";

        ctx.initialize(config);

        EXPECT_TRUE(ctx.is_initialized());
        EXPECT_EQ(ctx.global_rank(), 0);
        EXPECT_EQ(ctx.global_size(), 1);
        EXPECT_EQ(ctx.local_rank(), 0);
        EXPECT_EQ(ctx.local_size(), 1);
        EXPECT_EQ(ctx.num_nodes(), 1);
    }

    TEST_F(MultiNodeContextTest, MainNodeIdentification) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 2;
        config.local_rank = 0;
        config.local_size = 2;
        config.node_id = 0;
        config.hostname = "node0";

        ctx.initialize(config);

        EXPECT_TRUE(ctx.is_main_node());
        EXPECT_TRUE(ctx.is_main_process());
    }

    TEST_F(MultiNodeContextTest, NonMainNodeIdentification) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 1;
        config.world_size = 2;
        config.local_rank = 0;
        config.local_size = 2;
        config.node_id = 1;
        config.hostname = "node1";

        ctx.initialize(config);

        EXPECT_FALSE(ctx.is_main_node());
        EXPECT_FALSE(ctx.is_main_process());
    }

    TEST_F(MultiNodeContextTest, MultiNodeConfigurationFailsFastWithoutInterNodeComm) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 4;
        config.local_rank = 0;
        config.local_size = 2;
        config.node_id = 0;
        config.hostname = "node0";

#if NOVA_NCCL_ENABLED
        EXPECT_THROW(ctx.initialize(config), std::runtime_error);
        EXPECT_FALSE(ctx.is_initialized());
#else
        ctx.initialize(config);
        EXPECT_TRUE(ctx.is_initialized());
        EXPECT_EQ(ctx.num_nodes(), 1) << "a multi-node request degrades to single-node without NCCL";
#endif
    }

    TEST_F(MultiNodeContextTest, DoubleInitializeIsSafe) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 1;
        config.local_rank = 0;
        config.local_size = 1;
        config.node_id = 0;
        config.hostname = "localhost";

        ctx.initialize(config);
        EXPECT_NO_THROW(ctx.initialize(config));
    }

    TEST_F(MultiNodeContextTest, ShutdownResetsState) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 1;
        config.local_rank = 0;
        config.local_size = 1;
        config.node_id = 0;
        config.hostname = "localhost";

        ctx.initialize(config);
        EXPECT_TRUE(ctx.is_initialized());

        ctx.shutdown();
        EXPECT_FALSE(ctx.is_initialized());
    }

    TEST_F(MultiNodeContextTest, StreamsCreatedOnInitialization) {
        auto& ctx = MultiNodeContext::instance();

        MultiNodeContext::NodeConfig config;
        config.world_rank = 0;
        config.world_size = 1;
        config.local_rank = 0;
        config.local_size = 1;
        config.node_id = 0;
        config.hostname = "localhost";

        ctx.initialize(config);

#if NOVA_NCCL_ENABLED
        EXPECT_NE(ctx.get_local_stream(), nullptr);
        EXPECT_NE(ctx.get_global_stream(), nullptr);
#else
        GTEST_SKIP() << "NCCL not enabled - streams not created in fallback mode";
#endif
    }

    class HierarchicalAllReduceTest : public ::testing::Test {
    protected:
    };

    TEST_F(HierarchicalAllReduceTest, Construction) {
#if NOVA_NCCL_ENABLED
        HierarchicalAllReduce reducer(nullptr, nullptr, nullptr, nullptr);
        EXPECT_NO_THROW(reducer.synchronize());
#else
        GTEST_SKIP() << "NCCL not enabled";
#endif
    }

    // The null-comms fallback copies count * nccl_type_size(dtype) bytes; the table must match
    // the dtype values in nccl_types.h.
    TEST_F(HierarchicalAllReduceTest, NullCommsCopiesTheSizeOfTheGivenType) {
        // Not guarded on NOVA_NCCL_ENABLED: the null-comms fallback exists in both build branches.
        HierarchicalAllReduce reducer(nullptr, nullptr, nullptr, nullptr);

        // Destination is filled with a recognisable byte; check exactly count * sizeof(type)
        // bytes were overwritten.
        struct Case {
            int dtype;
            size_t element_size;
            const char* name;
        };
        const Case cases[] = {
            {::ncclInt8, 1, "int8"},
            {::ncclUint8, 1, "uint8"},
            {::ncclInt32, 4, "int32"},
            {::ncclUint32, 4, "uint32"},
            {::ncclInt64, 8, "int64"},
            {::ncclUint64, 8, "uint64"},
            {::ncclFloat16, 2, "float16"},
            {::ncclFloat32, 4, "float32"},
            {::ncclFloat64, 8, "float64"},
        };

        for (const auto& c : cases) {
            constexpr size_t kCount = 4;
            constexpr size_t kGuard = 64;  // enough slack to see an overrun
            std::vector<unsigned char> send(kCount * c.element_size, 0xAB);
            std::vector<unsigned char> recv(kGuard, 0xCD);

            reducer.all_reduce(send.data(), recv.data(), kCount, c.dtype, 0);

            size_t written = 0;
            while (written < recv.size() && recv[written] == 0xAB) {
                ++written;
            }
            EXPECT_EQ(written, kCount * c.element_size) << c.name << " was copied as the wrong number of bytes";
            // Nothing past the written region may have been touched.
            for (size_t i = written; i < recv.size(); ++i) {
                ASSERT_EQ(recv[i], 0xCD) << c.name << " wrote past its own count at byte " << i;
            }
        }
    }

    // Null comms allow both host and device buffers. The fallback cannot use std::memcpy on
    // device memory, and the host-buffer case must keep working.
    TEST_F(HierarchicalAllReduceTest, AllReduceWithNullCommsAcceptsDeviceBuffers) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no CUDA device";
        }
        (void)cudaGetLastError();

        HierarchicalAllReduce reducer(nullptr, nullptr, nullptr, nullptr);

        constexpr size_t kCount = 16;
        std::vector<float> host_send(kCount, 3.5f), host_recv(kCount, 0.0f);
        cuda::memory::Buffer<float> d_send(kCount), d_recv(kCount);
        d_send.copy_from(host_send.data(), kCount);
        d_recv.fill(0.0f);

        ASSERT_NO_THROW(reducer.all_reduce(d_send.data(), d_recv.data(), kCount, ::ncclFloat32, 0)) << "a device-to-device identity copy must not go through std::memcpy";
        CUDA_CHECK(cudaStreamSynchronize(nullptr));

        d_recv.copy_to(host_recv.data(), kCount);
        for (size_t i = 0; i < kCount; ++i) {
            ASSERT_EQ(host_recv[i], 3.5f) << "element " << i << " was not copied";
        }
    }

    TEST_F(HierarchicalAllReduceTest, NullCommsRejectsOverflowingByteCountAndNullBuffers) {
        HierarchicalAllReduce reducer(nullptr, nullptr, nullptr, nullptr);
        float send_value = 1.0f;
        float recv_value = 0.0f;
        constexpr size_t overflowing_count = std::numeric_limits<size_t>::max() / sizeof(float) + 1;

        EXPECT_THROW(reducer.all_reduce(&send_value, &recv_value, overflowing_count, ::ncclFloat32, 0), std::invalid_argument);
        EXPECT_THROW(reducer.all_reduce(nullptr, &recv_value, 1, ::ncclFloat32, 0), std::invalid_argument);
        EXPECT_THROW(reducer.all_reduce(&send_value, nullptr, 1, ::ncclFloat32, 0), std::invalid_argument);
        EXPECT_NO_THROW(reducer.all_reduce(&send_value, &recv_value, 0, ::ncclFloat32, 0));
        EXPECT_EQ(recv_value, 0.0f);
    }

    TEST_F(HierarchicalAllReduceTest, AllReduceWithNullComms) {
#if NOVA_NCCL_ENABLED
        HierarchicalAllReduce reducer(nullptr, nullptr, nullptr, nullptr);

        std::vector<float> send_data(1024, 1.0f);
        std::vector<float> recv_data(1024, 0.0f);

        reducer.all_reduce(send_data.data(), recv_data.data(), 1024, 0, 0);

        EXPECT_EQ(recv_data[0], 1.0f);
#else
        GTEST_SKIP() << "NCCL not enabled";
#endif
    }

    class HierarchicalBarrierTest : public ::testing::Test {
    protected:
    };

    TEST_F(HierarchicalBarrierTest, Construction) {
#if NOVA_NCCL_ENABLED
        HierarchicalBarrier barrier(nullptr, nullptr, nullptr);
        EXPECT_NO_THROW(barrier.synchronize());
#else
        GTEST_SKIP() << "NCCL not enabled";
#endif
    }

    TEST_F(HierarchicalBarrierTest, WaitWithNullComms) {
#if NOVA_NCCL_ENABLED
        HierarchicalBarrier barrier(nullptr, nullptr, nullptr);
        EXPECT_NO_THROW(barrier.wait());
#else
        GTEST_SKIP() << "NCCL not enabled";
#endif
    }

    // num_nodes_ is world_size / local_size, so local_size 0 would divide by zero. Inconsistent
    // rank/size combinations must be rejected with an exception.
    TEST_F(MultiNodeContextTest, InconsistentSizeConfigurationIsRejectedNotAFatalSignal) {
        auto& ctx = MultiNodeContext::instance();
        ASSERT_FALSE(ctx.is_initialized());

        struct Case {
            int world_size;
            int local_size;
            int world_rank;
            int local_rank;
            const char* why;
        };
        const Case cases[] = {
            {4, 0, 0, 0, "local_size 0 divides world_size by zero"},
            {4, -1, 0, 0, "negative local_size"},
            {0, 1, 0, 0, "world_size 0"},
            {-2, 1, 0, 0, "negative world_size"},
            {2, 4, 0, 0, "local_size larger than world_size truncates the node count to 0"},
            {4, 2, 4, 0, "world_rank outside the world"},
            {4, 2, -1, 0, "negative world_rank"},
            {4, 2, 0, 2, "local_rank outside the local group"},
            {4, 2, 0, -1, "negative local_rank"},
        };

        for (const auto& c : cases) {
            MultiNodeContext::NodeConfig config;
            config.world_rank = c.world_rank;
            config.world_size = c.world_size;
            config.local_rank = c.local_rank;
            config.local_size = c.local_size;

            EXPECT_THROW(ctx.initialize(config), std::invalid_argument) << c.why;
            EXPECT_FALSE(ctx.is_initialized()) << c.why << ": a rejected configuration must not leave the context initialized";
        }
    }

    // With NCCL the multi-node request cannot be bootstrapped without an inter-node mechanism;
    // without NCCL it degrades to single-node as before.
    TEST_F(MultiNodeContextTest, MultiNodeConfigurationIsRejectedWithNcclEnabled) {
        auto& ctx = MultiNodeContext::instance();
        ASSERT_FALSE(ctx.is_initialized());

        MultiNodeContext::NodeConfig config;
        config.world_rank = 3;
        config.world_size = 4;
        config.local_rank = 1;
        config.local_size = 2;

#if NOVA_NCCL_ENABLED
        EXPECT_THROW(ctx.initialize(config), std::runtime_error);
        EXPECT_FALSE(ctx.is_initialized());
#else
        ASSERT_NO_THROW(ctx.initialize(config));
        EXPECT_TRUE(ctx.is_initialized());
        EXPECT_EQ(ctx.global_size(), 1) << "a multi-node request degrades to single-node without NCCL";
        EXPECT_EQ(ctx.num_nodes(), 1);
#endif
    }

}  // namespace cuda::multinode
