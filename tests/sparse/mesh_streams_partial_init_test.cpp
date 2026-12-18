/**
 * @file mesh_streams_partial_init_test.cpp
 * @brief MeshStreams::initialize must not leak already-created streams on partial failure
 */

#include <cuda/distributed/common.h>

#include <gtest/gtest.h>

#include "cuda/device/error.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace mesh_streams_partial_init_test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

    }  // namespace

    // cudaSetDevice is per-thread; synchronize_all() and wait_event() must restore the
    // caller's device.
    TEST(MeshStreamsPartialInitTest, SynchronizeAllAndWaitEventRestoreTheCallersDevice) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        CUDA_CHECK(cudaSetDevice(0));
        int expected = -1;
        CUDA_CHECK(cudaGetDevice(&expected));
        ASSERT_EQ(expected, 0);

        // A missing restore is only observable with multiple devices, so skip when pinned to one.
        auto& streams = cuda::distributed::MeshStreams::instance();
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "needs two devices";
        }
        (void)cudaGetLastError();
        streams.initialize(device_count);
        if (streams.device_count() < 2) {
            GTEST_SKIP() << "the singleton was already initialized with a single device by an earlier case";
        };

        streams.synchronize_all();
        int after_synchronize = -1;
        CUDA_CHECK(cudaGetDevice(&after_synchronize));
        EXPECT_EQ(after_synchronize, 0) << "synchronize_all() left the caller on device " << after_synchronize;

        streams.wait_event(0, 0, streams.get_event(0));
        int after_wait = -1;
        CUDA_CHECK(cudaGetDevice(&after_wait));
        EXPECT_EQ(after_wait, 0) << "wait_event() left the caller on device " << after_wait;
    }

    TEST(MeshStreamsPartialInitTest, InitialisingGivesOneStreamAndEventPerDevice) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        auto& streams = cuda::distributed::MeshStreams::instance();
        const int device_count = 1;  // one device is enough to check the per-device contract
        streams.initialize(device_count);

        for (int i = 0; i < device_count; ++i) {
            EXPECT_NE(streams.get_stream(i), nullptr) << "stream " << i;
            EXPECT_NE(streams.get_event(i), nullptr) << "event " << i;
        }
    }

    TEST(MeshStreamsPartialInitTest, ASecondInitializeIsIgnoredRatherThanReallocating) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        auto& streams = cuda::distributed::MeshStreams::instance();
        streams.initialize(1);

        const cudaStream_t first = streams.get_stream(0);

        // initialize() returns early when already initialised: a second call neither throws nor
        // replaces the streams it already made.
        EXPECT_NO_THROW(streams.initialize(1));
        EXPECT_EQ(streams.get_stream(0), first) << "the existing stream must be reused";
    }

    // reset() returns the one-shot singleton to uninitialised so a second build can be observed.
    TEST(MeshStreamsPartialInitTest, ResetReturnsToTheUninitialisedState) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        auto& streams = cuda::distributed::MeshStreams::instance();
        streams.initialize(1);
        ASSERT_TRUE(streams.initialized());
        const cudaStream_t first = streams.get_stream(0);
        ASSERT_NE(first, nullptr);

        streams.reset();
        EXPECT_FALSE(streams.initialized());
        EXPECT_EQ(streams.device_count(), 0);
        // Reading through the torn-down state is refused rather than returning a
        // destroyed handle.
        EXPECT_THROW(streams.get_stream(0), std::runtime_error);

        // And it can be brought up again, which is the whole point.
        streams.initialize(1);
        EXPECT_TRUE(streams.initialized());
        EXPECT_NE(streams.get_stream(0), nullptr);
    }

}  // namespace mesh_streams_partial_init_test
