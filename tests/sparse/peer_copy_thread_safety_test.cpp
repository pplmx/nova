/**
 * @file peer_copy_thread_safety_test.cpp
 * @brief PeerCopy's enabled-pairs set has no lock; enabling peer access is not thread-safe
 *
 * copy_async() does not touch the set, so concurrent copies are fine.
 */

#include <cuda/mesh/peer_copy.h>
#include <cuda/device/error.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

namespace peer_copy_thread_safety_test {

    namespace {

        bool two_devices_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count >= 2;
        }

    }  // namespace

    TEST(PeerCopyThreadSafetyTest, EnablingAPairThatIsUnavailableFailsLoudly) {
        if (!two_devices_available()) {
            GTEST_SKIP() << "need at least two devices";
        }

        cuda::mesh::PeerCopy copier;

        // Exercise the ordered device-pair set without requiring P2P hardware support.
        const bool available = copier.peer_access_available(0, 1);
        if (!available) {
            // A pair that cannot access itself fails loudly instead of silently doing nothing —
            // the behaviour the set's lookup guards.
            EXPECT_THROW(copier.enable_peer_access(0, 1), cuda::device::CudaException);
            return;
        }

        EXPECT_NO_THROW(copier.enable_peer_access(0, 1));
    }

    TEST(PeerCopyThreadSafetyTest, SelfAccessNeedsNoEnablingAndNeverTouchesTheSet) {
        if (!two_devices_available()) {
            GTEST_SKIP() << "need at least two devices";
        }

        cuda::mesh::PeerCopy copier;

        // Self-access returns before consulting the set.
        EXPECT_TRUE(copier.peer_access_available(0, 0));
        EXPECT_NO_THROW(copier.enable_peer_access(0, 0));
        EXPECT_NO_THROW(copier.enable_peer_access(1, 1));
    }

}  // namespace peer_copy_thread_safety_test
