/**
 * @file memory_safety_validator_test.cpp
 * @brief Contracts for MemoryPoisonGuard and MemorySafetyValidator on device memory
 */

#include <cuda/device/error.h>
#include <cuda/testing/memory_safety.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <string>

namespace memory_safety_validator_test {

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

    class MemorySafetyValidatorTest : public ::testing::Test {
    protected:
        void TearDown() override {
            cuda::testing::MemorySafetyValidator::instance().reset();
            (void)cudaGetLastError();
        }
    };

    TEST_F(MemorySafetyValidatorTest, PoisonGuardOnDeviceMemoryDoesNotFault) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        void* device_ptr = nullptr;
        ASSERT_EQ(cudaMalloc(&device_ptr, 256), cudaSuccess);

        {
            // is_poisoned() and the destructor must not host-dereference device memory.
            // Fill the block deterministically (non-poison, then poison) so both directions
            // test the scan rather than cudaMalloc's contents.
            ASSERT_EQ(cudaMemset(device_ptr, 0, 256), cudaSuccess);
            {
                cuda::testing::MemoryPoisonGuard clean(device_ptr, 256);
                EXPECT_FALSE(clean.is_poisoned()) << "a block of zeroes holds no poison byte";
                clean.mark_valid();  // keep the destructor from poisoning the block
            }

            ASSERT_EQ(cudaMemset(device_ptr, 0xFE, 256), cudaSuccess);
            {
                cuda::testing::MemoryPoisonGuard poisoned(device_ptr, 256);
                EXPECT_TRUE(poisoned.is_poisoned()) << "a block of 0xFE bytes is detected";
                poisoned.mark_valid();
            }

            // And the destructor runs over a live device block without faulting, which is the
            // property this case is named for.
            {
                cuda::testing::MemoryPoisonGuard guard(device_ptr, 256);
                (void)guard.is_poisoned();
            }
        }

        EXPECT_EQ(cudaFree(device_ptr), cudaSuccess) << "the context must still be usable";
    }

    TEST_F(MemorySafetyValidatorTest, TheDestructorLeavesPoisonBehindWhenNotMarkedValid) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        void* device_ptr = nullptr;
        ASSERT_EQ(cudaMalloc(&device_ptr, 64), cudaSuccess);
        ASSERT_EQ(cudaMemset(device_ptr, 0, 64), cudaSuccess);

        {
            cuda::testing::MemoryPoisonGuard guard(device_ptr, 64);
            // Not marked valid, so the destructor poisons it.
        }

        // Confirm through a host copy rather than by reading the device pointer directly, which is
        // the mistake this file is about.
        unsigned char host[64];
        ASSERT_EQ(cudaMemcpy(host, device_ptr, 64, cudaMemcpyDeviceToHost), cudaSuccess);
        bool all_poison = true;
        for (unsigned char byte : host) {
            if (byte != 0xFE) {
                all_poison = false;
                break;
            }
        }
        EXPECT_TRUE(all_poison) << "an unmarked region is poisoned on destruction";

        EXPECT_EQ(cudaFree(device_ptr), cudaSuccess);
    }

    TEST_F(MemorySafetyValidatorTest, MarkValidKeepsTheDataIntact) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        void* device_ptr = nullptr;
        ASSERT_EQ(cudaMalloc(&device_ptr, 32), cudaSuccess);
        ASSERT_EQ(cudaMemset(device_ptr, 0x11, 32), cudaSuccess);

        {
            cuda::testing::MemoryPoisonGuard guard(device_ptr, 32);
            guard.mark_valid();
        }

        unsigned char host[32];
        ASSERT_EQ(cudaMemcpy(host, device_ptr, 32, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(host[0], 0x11) << "mark_valid must suppress the poison write";

        EXPECT_EQ(cudaFree(device_ptr), cudaSuccess);
    }

    TEST_F(MemorySafetyValidatorTest, CheckDoubleFreeReportsARepeatedAddress) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.enable();

        int probe = 0;
        EXPECT_TRUE(validator.check_double_free(&probe)) << "the first sighting is accepted";
        EXPECT_FALSE(validator.check_double_free(&probe)) << "the same address a second time is what this is meant to catch";
        EXPECT_GT(validator.error_count(), 0u) << "the rejection is counted";

        int other = 0;
        EXPECT_TRUE(validator.check_double_free(&other)) << "a different address is fine";
    }

    TEST_F(MemorySafetyValidatorTest, CheckDoubleFreeRejectsNull) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.enable();
        EXPECT_FALSE(validator.check_double_free(nullptr));
    }

    TEST_F(MemorySafetyValidatorTest, ValidateReportsTheRecordedErrors) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.enable();

        auto clean = validator.validate();
        EXPECT_TRUE(clean.valid) << "nothing has gone wrong yet";

        // Provoke one recorded error.
        EXPECT_FALSE(validator.validate_allocation(nullptr));

        auto after = validator.validate();
        EXPECT_FALSE(after.valid) << "a recorded error must make the summary invalid";
        EXPECT_FALSE(after.error_message.empty()) << "and it must say something about it";
        EXPECT_NE(after.error_message.find("error"), std::string::npos);
    }

    TEST_F(MemorySafetyValidatorTest, ADisabledValidatorSkipsAndCountsNothing) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.disable();

        // A disabled validator short-circuits every check to true and records nothing.
        EXPECT_TRUE(validator.validate_allocation(nullptr));
        EXPECT_EQ(validator.error_count(), 0u);
        EXPECT_EQ(validator.validation_count(), 0u);
        EXPECT_TRUE(validator.validate().valid);

        validator.enable();
    }

    TEST_F(MemorySafetyValidatorTest, MisalignedAccessIsCountedAsAnError) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.enable();

        std::vector<unsigned char> storage(512, 0);
        const void* misaligned = storage.data() + 1;

        EXPECT_FALSE(validator.validate_access(misaligned));
        EXPECT_EQ(validator.validation_count(), 1u);
        EXPECT_EQ(validator.error_count(), 1u);
        EXPECT_FALSE(validator.validate().valid);
    }

    TEST_F(MemorySafetyValidatorTest, FailedPointerQueryLeavesNoStickyCudaError) {
        auto& validator = cuda::testing::MemorySafetyValidator::instance();
        validator.reset();
        validator.enable();
        (void)cudaGetLastError();

        const void* bogus = reinterpret_cast<const void*>(static_cast<uintptr_t>(1));
        const bool result = validator.validate_allocation(bogus);

        EXPECT_FALSE(result);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "a failed pointer query must not leave a sticky error for the next caller";
    }

}  // namespace memory_safety_validator_test
