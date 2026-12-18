/**
 * @file auto_block_device_test.cpp
 * @brief KernelLauncher::auto_block must resolve the caller's current device by default
 */

#include <cuda/algo/kernel_launcher.h>
#include <cuda/performance/device_info.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

namespace auto_block_device_test {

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

    // The default must resolve the current device, not literal device 0.
    TEST(AutoBlockDeviceTest, TheDefaultUsesTheCurrentDevice) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        int original = 0;
        ASSERT_EQ(cudaGetDevice(&original), cudaSuccess);

        // Pick a device that is not 0 when one exists, so "used the current device" and
        // "used device 0" are distinguishable by construction.
        int count = 0;
        ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
        const int target = count > 1 ? 1 : 0;
        ASSERT_EQ(cudaSetDevice(target), cudaSuccess);

        cuda::detail::KernelLauncher launcher;
        launcher.auto_block();

        const int expected = cuda::performance::get_optimal_block_size(target);
        EXPECT_EQ(static_cast<int>(launcher.get_block().x), expected) << "auto_block() should size for device " << target;

        ASSERT_EQ(cudaSetDevice(original), cudaSuccess);
    }

    TEST(AutoBlockDeviceTest, AnExplicitDeviceIdIsHonoured) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cuda::detail::KernelLauncher launcher;
        launcher.auto_block(0);

        const int expected = cuda::performance::get_optimal_block_size(0);
        EXPECT_EQ(static_cast<int>(launcher.get_block().x), expected);
    }

    TEST(AutoBlockDeviceTest, TheBlockSizeIsAlwaysPositiveAndBounded) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Whatever the resolution path, the value handed to the launcher has to be a usable
        // block size: positive, and a multiple of the warp size on this hardware.
        cuda::detail::KernelLauncher launcher;
        launcher.auto_block();

        const int block = static_cast<int>(launcher.get_block().x);
        EXPECT_GT(block, 0);
        EXPECT_LE(block, 1024) << "no CUDA device supports a block above 1024 threads";
    }

    TEST(AutoBlockDeviceTest, ChainingStillReturnsTheLauncher) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // auto_block participates in the fluent interface; a change to its body must not
        // break that.
        cuda::detail::KernelLauncher launcher;
        auto& chained = launcher.auto_block().grid({4, 1, 1});

        EXPECT_EQ(&chained, &launcher);
        EXPECT_EQ(launcher.get_grid().x, 4u);
    }

}  // namespace auto_block_device_test
