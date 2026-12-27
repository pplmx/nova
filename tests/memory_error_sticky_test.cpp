/**
 * @file memory_error_sticky_test.cpp
 * @brief A failed device allocation must not leave a sticky error for the next caller.
 *
 * CUDA's per-thread last-error persists until read, and Thrust/CUB call
 * cudaGetLastError() in cub::CurrentDevice(); a stale error there looks like an
 * unusable device. After a throwing allocation, the next CUDA caller must see no error.
 */

#include <cuda/memory/buffer.h>
#include <cuda/memory/buffer-inl.h>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>

namespace cuda::memory::test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
                (void)cudaGetLastError();
                return false;
            }
            return true;
        }

    }  // namespace

    // A Buffer that cannot allocate throws -- and leaves no error behind for the next caller.
    TEST(MemoryErrorStickyTest, AFailedBufferAllocationLeavesNoPendingError) {
        if (!device_available()) {
            GTEST_SKIP() << "no device";
        }
        (void)cudaGetLastError();  // start from a clean slate

        // Larger than any device here, so cudaMalloc fails for certain.
        constexpr size_t absurd = static_cast<size_t>(1) << 46;  // 64 TiB
        EXPECT_THROW((void)Buffer<void>(absurd), std::exception);

        // The next caller must see no error; cudaGetLastError() returns and clears the
        // pending one, matching what Thrust's CurrentDevice() does.
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a failed allocation left its error pending; the next CUDA caller inherits it";

        // And the device must still be fully usable.
        EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
        void* probe = nullptr;
        EXPECT_EQ(cudaMalloc(&probe, 4096), cudaSuccess) << "the device is still usable after the failed allocation";
        if (probe != nullptr) {
            cudaFree(probe);
        }
    }

    // Direct CUDA_CHECK callers must not inherit the consumed error either.
    TEST(MemoryErrorStickyTest, FailedCudaCheckLeavesNoPendingError) {
        if (!device_available()) {
            GTEST_SKIP() << "no device";
        }
        (void)cudaGetLastError();

        void* pointer = nullptr;
        EXPECT_THROW(CUDA_CHECK(cudaMalloc(&pointer, static_cast<size_t>(1) << 46)), std::exception);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "CUDA_CHECK must clear the pending error before throwing";
    }

    // The same for the typed buffer, which goes through the same check.
    TEST(MemoryErrorStickyTest, AFailedTypedBufferAllocationLeavesNoPendingError) {
        if (!device_available()) {
            GTEST_SKIP() << "no device";
        }
        (void)cudaGetLastError();

        constexpr size_t absurd_elements = static_cast<size_t>(1) << 60;  // * sizeof(int) overflows any device
        EXPECT_THROW((void)Buffer<int>(absurd_elements), std::exception);

        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a failed typed allocation left its error pending";
    }

}  // namespace cuda::memory::test
