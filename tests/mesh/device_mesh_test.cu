#include <cuda_runtime.h>
#include <cublas_v2.h>

/**
 * @file device_mesh_test.cu
 * @brief Tests for DeviceMesh, PeerCapabilityMap, and PeerCopy components.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

#include "cuda/device/error.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/mesh/device_mesh.h"
#include "cuda/mesh/peer_copy.h"
#include "cuda/async/stream_manager.h"

namespace cuda::mesh {

    // DeviceMesh test fixture

    class DeviceMeshTest : public ::testing::Test {
    protected:
        void SetUp() override { DeviceMesh::instance().initialize(); }
    };

    // Device enumeration tests

    TEST_F(DeviceMeshTest, EnumerateDevices) {
        auto& mesh = DeviceMesh::instance();
        EXPECT_GT(mesh.device_count(), 0) << "Should have at least one GPU";
        EXPECT_LE(mesh.device_count(), 16) << "Reasonable upper bound for GPUs";
    }

    TEST_F(DeviceMeshTest, GetMeshDevices) {
        auto& mesh = DeviceMesh::instance();
        auto devices = mesh.get_mesh_devices();

        EXPECT_EQ(devices.size(), static_cast<size_t>(mesh.device_count())) << "Should return info for all devices";

        for (const auto& info : devices) {
            EXPECT_GE(info.device_id, 0);
            EXPECT_LT(info.device_id, mesh.device_count());
            EXPECT_GT(info.global_memory_bytes, 0) << "Device should have some global memory";
            EXPECT_GE(info.compute_capability_major, 0);
            EXPECT_GE(info.compute_capability_minor, 0);
        }
    }

    TEST_F(DeviceMeshTest, DevicePropertiesValid) {
        auto& mesh = DeviceMesh::instance();
        auto devices = mesh.get_mesh_devices();

        for (const auto& info : devices) {
            EXPECT_TRUE(info.name[0] != '\0' || info.device_id == 0) << "Device name should be populated";

            EXPECT_GE(info.compute_capability_major, 6) << "Modern CUDA devices should be at least compute 6.0";
        }
    }

    TEST_F(DeviceMeshTest, SingletonPattern) {
        auto& instance1 = DeviceMesh::instance();
        auto& instance2 = DeviceMesh::instance();

        EXPECT_EQ(&instance1, &instance2) << "DeviceMesh::instance() should return the same object";
    }

    TEST_F(DeviceMeshTest, ConcurrentInitializePublishesACompleteMesh) {
        auto& mesh = DeviceMesh::instance();
        std::atomic<bool> go {false};
        std::atomic<int> ready {0};
        std::vector<std::thread> threads;
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&] {
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) {}
                mesh.initialize();
                (void)mesh.device_count();
                (void)mesh.can_access_peer(0, 0);
                (void)mesh.peer_capabilities().device_count();
            });
        }
        while (ready.load() < 8) {
            std::this_thread::yield();
        }
        go.store(true, std::memory_order_release);
        for (auto& thread : threads) {
            thread.join();
        }
        EXPECT_GT(mesh.device_count(), 0);
        EXPECT_EQ(mesh.peer_capabilities().device_count(), mesh.device_count());
    }

    TEST_F(DeviceMeshTest, LazyInitializationIdempotent) {
        auto& mesh = DeviceMesh::instance();

        int count_before = mesh.device_count();

        // initialize() is idempotent.
        mesh.initialize();
        mesh.initialize();

        int count_after = mesh.device_count();
        EXPECT_EQ(count_before, count_after) << "Multiple initializations should return same device count";
    }

    // Peer access capability tests

    TEST_F(DeviceMeshTest, PeerAccessSelfAccess) {
        auto& mesh = DeviceMesh::instance();

        for (int i = 0; i < mesh.device_count(); ++i) {
            EXPECT_TRUE(mesh.can_access_peer(i, i)) << "Device " << i << " should be able to access itself";
        }
    }

    TEST_F(DeviceMeshTest, PeerAccessBetweenDevices) {
        auto& mesh = DeviceMesh::instance();

        if (mesh.device_count() > 1) {
            EXPECT_NO_THROW({
                bool can_access = mesh.can_access_peer(0, 1);
                // Cached result must remain valid.
                (void)can_access;
            });
        }
    }

    TEST_F(DeviceMeshTest, PeerAccessOutOfBounds) {
        auto& mesh = DeviceMesh::instance();

        // Out-of-bounds query returns false, not crash.
        EXPECT_FALSE(mesh.can_access_peer(-1, 0));
        EXPECT_FALSE(mesh.can_access_peer(0, -1));
        EXPECT_FALSE(mesh.can_access_peer(mesh.device_count(), 0));
        EXPECT_FALSE(mesh.can_access_peer(0, mesh.device_count()));
    }

    // Cached peer capability matrix tests

    TEST_F(DeviceMeshTest, PeerCapabilityMapLookup) {
        auto& mesh = DeviceMesh::instance();
        const auto& capabilities = mesh.peer_capabilities();

        EXPECT_EQ(capabilities.device_count(), mesh.device_count()) << "Capability matrix should match device count";
    }

    TEST_F(DeviceMeshTest, PeerCapabilityMapDiagonal) {
        auto& mesh = DeviceMesh::instance();
        const auto& capabilities = mesh.peer_capabilities();

        // Diagonal is self-access, always true.
        for (int i = 0; i < capabilities.device_count(); ++i) {
            EXPECT_TRUE(capabilities.can_access(i, i)) << "Self-access should always be true for device " << i;
        }
    }

    TEST_F(DeviceMeshTest, PeerCapabilityMapCached) {
        auto& mesh = DeviceMesh::instance();

        // Repeated calls return the cached result.
        bool result1 = mesh.can_access_peer(0, 0);
        bool result2 = mesh.can_access_peer(0, 0);

        EXPECT_EQ(result1, result2) << "Cached results should be consistent";

        EXPECT_TRUE(result1);
        EXPECT_TRUE(result2);
    }

    // Async peer copy tests

    class PeerCopyTest : public ::testing::Test {
    protected:
        void SetUp() override { DeviceMesh::instance().initialize(); }
    };

    TEST_F(PeerCopyTest, SingleDeviceCopyAsync) {
        PeerCopy copier;

        std::vector<float> h_src(1024, 1.0f);
        std::vector<float> h_dst(1024, 0.0f);

        cuda::memory::Buffer<float> d_src(1024);
        cuda::memory::Buffer<float> d_dst(1024);

        d_src.copy_from(h_src.data(), 1024);

        copier.copy_async(d_dst.data(), d_src.data(), 1024 * sizeof(float), 0, 0);

        CUDA_CHECK(cudaStreamSynchronize(0));

        d_dst.copy_to(h_dst.data(), 1024);

        for (size_t i = 0; i < h_dst.size(); ++i) {
            EXPECT_EQ(h_dst[i], 1.0f) << "Mismatch at index " << i;
        }
    }

    TEST_F(PeerCopyTest, SingleDeviceCopySync) {
        PeerCopy copier;

        std::vector<int> h_src(256, 42);
        std::vector<int> h_dst(256, 0);

        cuda::memory::Buffer<int> d_src(256);
        cuda::memory::Buffer<int> d_dst(256);

        d_src.copy_from(h_src.data(), 256);

        copier.copy(d_dst.data(), d_src.data(), 256 * sizeof(int), 0, 0);

        d_dst.copy_to(h_dst.data(), 256);

        for (int val : h_dst) {
            EXPECT_EQ(val, 42);
        }
    }

    TEST_F(PeerCopyTest, PeerAccessAvailableSelfAccess) {
        PeerCopy copier;

        EXPECT_TRUE(copier.peer_access_available(0, 0));

        int current_device;
        CUDA_CHECK(cudaGetDevice(&current_device));
        EXPECT_TRUE(copier.peer_access_available(current_device, current_device));
    }

    TEST_F(PeerCopyTest, PeerAccessAvailableMultiGPU) {
        PeerCopy copier;
        auto& mesh = DeviceMesh::instance();

        if (mesh.device_count() > 1) {
            // Query must not throw.
            EXPECT_NO_THROW({
                bool available = copier.peer_access_available(0, 1);
                // Result depends on hardware.
                (void)available;
            });
        }
    }

    TEST_F(PeerCopyTest, EnablePeerAccessSelfAccess) {
        PeerCopy copier;

        // Enabling self-access is a no-op, not an error.
        EXPECT_NO_THROW(copier.enable_peer_access(0, 0));
    }

    TEST_F(PeerCopyTest, EnablePeerAccessMultiGPU) {
        PeerCopy copier;
        auto& mesh = DeviceMesh::instance();

        if (mesh.device_count() > 1) {
            EXPECT_NO_THROW({
                if (mesh.can_access_peer(0, 1)) {
                    copier.enable_peer_access(0, 1);
                }
            });
        }
    }

    TEST_F(PeerCopyTest, PeerCopyWithStream) {
        PeerCopy copier;
        auto& mesh = DeviceMesh::instance();

        if (mesh.device_count() < 2) {
            GTEST_SKIP() << "Requires multiple GPUs";
        }

        cuda::memory::Buffer<float> d_src(1024);
        cuda::memory::Buffer<float> d_dst(1024);

        std::vector<float> h_src(1024, 42.0f);
        d_src.copy_from(h_src.data(), 1024);

        auto stream = cuda::async::global_stream_manager().get_stream();

        if (mesh.can_access_peer(0, 1)) {
            EXPECT_NO_THROW({
                copier.copy_async(d_dst.data(), d_src.data(), 1024 * sizeof(float), 1, 0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            });
        } else {
            GTEST_SKIP() << "Peer access not available between devices 0 and 1";
        }
    }

    TEST_F(PeerCopyTest, CopyAsyncPeerAccessNotEnabled) {
        PeerCopy copier;
        auto& mesh = DeviceMesh::instance();

        if (mesh.device_count() > 1 && !mesh.can_access_peer(0, 1)) {
            // Peer copy without enablement must throw.
            cuda::memory::Buffer<float> d_src(1024);
            cuda::memory::Buffer<float> d_dst(1024);

            EXPECT_THROW({ copier.copy_async(d_dst.data(), d_src.data(), 1024 * sizeof(float), 1, 0); }, cuda::device::CudaException);
        }
    }

    // Single-GPU fallback tests

    TEST_F(DeviceMeshTest, SingleGpuFallback) {
        auto& mesh = DeviceMesh::instance();

        EXPECT_GE(mesh.device_count(), 1) << "Should have at least one GPU";

        EXPECT_TRUE(mesh.can_access_peer(0, 0));

        auto devices = mesh.get_mesh_devices();
        EXPECT_GT(devices.size(), 0) << "Should have at least one device in mesh";
    }

    TEST_F(PeerCopyTest, SingleGpuCopy) {
        PeerCopy copier;

        cuda::memory::Buffer<int> d_src(256);
        cuda::memory::Buffer<int> d_dst(256);

        std::vector<int> h_data(256, 123);
        d_src.copy_from(h_data.data(), 256);

        copier.copy_async(d_dst.data(), d_src.data(), 256 * sizeof(int), 0, 0);

        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int> h_result(256);
        d_dst.copy_to(h_result.data(), 256);

        for (int val : h_result) {
            EXPECT_EQ(val, 123);
        }
    }

    // ScopedDevice tests

    TEST(ScopedDeviceTest, DeviceSwitchAndRestore) {
        int original_device;
        CUDA_CHECK(cudaGetDevice(&original_device));

        {
            ScopedDevice guard(0);
            int current;
            CUDA_CHECK(cudaGetDevice(&current));
            EXPECT_EQ(current, 0);
        }

        int after;
        CUDA_CHECK(cudaGetDevice(&after));
        EXPECT_EQ(after, original_device);
    }

    TEST(ScopedDeviceTest, NestedDeviceSwitch) {
        int original_device;
        CUDA_CHECK(cudaGetDevice(&original_device));

        {
            ScopedDevice outer(0);
            EXPECT_EQ(0, [&]() {
                int d;
                CUDA_CHECK(cudaGetDevice(&d));
                return d;
            }());

            {
                ScopedDevice inner(0);  // Same device for safety
                EXPECT_EQ(0, [&]() {
                    int d;
                    CUDA_CHECK(cudaGetDevice(&d));
                    return d;
                }());
            }

            EXPECT_EQ(0, [&]() {
                int d;
                CUDA_CHECK(cudaGetDevice(&d));
                return d;
            }());
        }

        int after;
        CUDA_CHECK(cudaGetDevice(&after));
        EXPECT_EQ(after, original_device);
    }

    // Integration tests

    TEST_F(PeerCopyTest, MultipleCopyOps) {
        PeerCopy copier;

        for (int i = 0; i < 10; ++i) {
            cuda::memory::Buffer<float> d_src(256);
            cuda::memory::Buffer<float> d_dst(256);

            std::vector<float> h_data(256, static_cast<float>(i));
            d_src.copy_from(h_data.data(), 256);

            copier.copy_async(d_dst.data(), d_src.data(), 256 * sizeof(float), 0, 0);

            CUDA_CHECK(cudaStreamSynchronize(0));

            std::vector<float> h_result(256);
            d_dst.copy_to(h_result.data(), 256);

            for (float val : h_result) {
                EXPECT_EQ(val, static_cast<float>(i));
            }
        }
    }

    TEST_F(PeerCopyTest, PeerAccessTracking) {
        PeerCopy copier;

        auto& mesh = DeviceMesh::instance();
        if (mesh.device_count() > 1 && mesh.can_access_peer(0, 1)) {
            EXPECT_NO_THROW(copier.enable_peer_access(0, 1));

            // Enabling twice is idempotent.
            EXPECT_NO_THROW(copier.enable_peer_access(0, 1));
        }
    }

}  // namespace cuda::mesh
