/**
 * @file memory_error_sticky_test.cpp
 * @brief A failed device allocation must not leave an error for the next caller to read
 *
 * CUDA's per-thread last-error is sticky: cudaMalloc returning cudaErrorMemoryAllocation
 * also stores that error, and cudaGetLastError() hands it to whoever asks next. Thrust and
 * CUB call cudaGetLastError() inside cub::CurrentDevice() to decide what device they are
 * on, so a stale error there is read as "the device is unusable".
 *
 * Measured: LongPromptIntegrationTest.LongPromptSequenceIsolation asks for the 68.7 GiB the
 * default KVCacheAllocatorConfig describes, gets an out-of-memory, and throws. Nothing
 * clears the pending error. The next test in the same process that touches Thrust --
 * SegmentedSortTest.SortByKeyBasic, ~200 registrations later -- fails with
 * "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal", which names
 * neither the allocation that failed nor the test that asked for it.
 *
 * The contract these cases pin: after a throwing allocation, a plain CUDA call by the next
 * caller must not see the previous caller's error.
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

        // The next caller must see no error. cudaGetLastError() returns the pending one and
        // clears it, so this is exactly what Thrust's CurrentDevice() does.
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a failed allocation left its error pending; the next CUDA caller inherits it";

        // And the device must still be fully usable.
        EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
        void* probe = nullptr;
        EXPECT_EQ(cudaMalloc(&probe, 4096), cudaSuccess) << "the device is still usable after the failed allocation";
        if (probe != nullptr) {
            cudaFree(probe);
        }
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
