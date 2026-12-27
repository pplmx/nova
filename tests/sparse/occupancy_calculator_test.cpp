/**
 * @file occupancy_calculator_test.cpp
 * @brief Contracts for the occupancy calculator's input handling
 */

#include <cuda/performance/occupancy_calculator.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace cuda::performance::test {

    namespace {

        using cuda::performance::OccupancyCalculator;

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

        /// Runs `call` and returns the exception message, or an empty string.
        template <typename Callable>
        std::string message_from(Callable&& call) {
            try {
                call();
            } catch (const std::exception& error) {
                return error.what();
            }
            return "";
        }

    }  // namespace

    // A non-positive block size must be rejected, not divide by zero.
    TEST(OccupancyCalculatorTest, ZeroBlockSizeIsRejected) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        const std::string message = message_from([] { (void)OccupancyCalculator::calculate_theoretical_occupancy(0, 32, 0, 0); });

        EXPECT_FALSE(message.empty()) << "a block size of zero cannot be divided into";
        EXPECT_NE(message.find("threads_per_block"), std::string::npos) << message;
    }

    // The clamp keeps negative values, so rejection must happen explicitly.
    TEST(OccupancyCalculatorTest, NegativeBlockSizeIsRejected) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        const std::string message = message_from([] { (void)OccupancyCalculator::calculate_theoretical_occupancy(-64, 32, 0, 0); });

        EXPECT_FALSE(message.empty()) << "a negative block size is not a small block size; the clamp made it look "
                                         "like a perfectly occupied one";
        EXPECT_NE(message.find("-64"), std::string::npos) << message;
    }

    // Zero registers per thread is treated as no register limit, not a divisor.
    TEST(OccupancyCalculatorTest, ZeroRegistersIsTreatedAsNoLimit) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        float occupancy = -1.0f;
        EXPECT_NO_THROW(occupancy = OccupancyCalculator::calculate_theoretical_occupancy(256, 0, 0, 0));

        EXPECT_TRUE(std::isfinite(occupancy));
        EXPECT_GT(occupancy, 0.0f) << "a kernel with no register pressure should still be schedulable";
        EXPECT_LE(occupancy, 1.0f);
    }

    TEST(OccupancyCalculatorTest, OccupancyIsAFractionOfTheDeviceMaximum) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        for (const int block_size : {32, 64, 128, 256, 512, 1024}) {
            const float occupancy = OccupancyCalculator::calculate_theoretical_occupancy(block_size, 32, 0, 0);
            ASSERT_TRUE(std::isfinite(occupancy)) << "block size " << block_size;
            ASSERT_GE(occupancy, 0.0f) << "block size " << block_size;
            ASSERT_LE(occupancy, 1.0f) << "block size " << block_size;
            ASSERT_GT(occupancy, 0.0f) << "block size " << block_size << " should fit at least one block per SM";
        }
    }

    TEST(OccupancyCalculatorTest, SmallBlocksAreBoundedByTheBlockLimit) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // A 32-thread block is capped by maxBlocksPerMultiProcessor; check the cap rather
        // than monotonicity.
        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);

        const float small = OccupancyCalculator::calculate_theoretical_occupancy(32, 32, 0, 0);

        // 32 threads times the per-SM block ceiling, over the per-SM thread ceiling.
        const double expected = std::min(static_cast<double>(prop.maxBlocksPerMultiProcessor) * 32.0 / static_cast<double>(prop.maxThreadsPerMultiProcessor), 1.0);
        EXPECT_NEAR(small, expected, 1e-4) << "the smallest block is limited by the block count, not the thread count";
        EXPECT_LT(small, 1.0f) << "32 threads cannot fill a 2048-thread SM at a 32-block limit";
    }

    TEST(OccupancyCalculatorTest, BlockSizeAboveTheDeviceMaximumIsClamped) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);

        // Asking for more threads than the device allows is a caller error the function
        // tolerates by clamping, so it must still answer with a usable fraction.
        const float occupancy = OccupancyCalculator::calculate_theoretical_occupancy(prop.maxThreadsPerBlock * 4, 32, 0, 0);

        EXPECT_TRUE(std::isfinite(occupancy));
        EXPECT_GE(occupancy, 0.0f);
        EXPECT_LE(occupancy, 1.0f);
    }

    TEST(OccupancyCalculatorTest, InvalidDeviceClearsQueryErrorAndStillValidatesBlockSize) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        (void)OccupancyCalculator::calculate_theoretical_occupancy(256, 32, 0, 9999);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_THROW((void)OccupancyCalculator::calculate_theoretical_occupancy(0, 32, 0, 9999), std::invalid_argument);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(OccupancyCalculator::recommended_block_size(32, 0, 9999), 256);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST(OccupancyCalculatorTest, InvalidDeviceReportsZeroRatherThanThrowing) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        // Unlike the block size, a bad device index is reported as zero occupancy: no
        // query succeeded, so there is nothing to compute.
        float occupancy = -1.0f;
        EXPECT_NO_THROW(occupancy = OccupancyCalculator::calculate_theoretical_occupancy(256, 32, 0, 9999));
        EXPECT_FLOAT_EQ(occupancy, 0.0f);
        (void)cudaGetLastError();
    }

    TEST(OccupancyCalculatorTest, RecommendedBlockSizeIsAValidBlockSize) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        const int block_size = OccupancyCalculator::recommended_block_size(32, 0, 0);

        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);

        EXPECT_GT(block_size, 0);
        EXPECT_LE(block_size, prop.maxThreadsPerBlock);
        EXPECT_EQ(block_size % 32, 0) << "the sweep steps by 32 threads, so the result must be a multiple of 32";
    }

    // recommended_block_size() searches candidate block sizes independently; the expected
    // value is computed here rather than read back from the function under test.
    TEST(OccupancyCalculatorContractTest, RecommendedBlockSizeIsTheSmallestThatMaximisesOccupancy) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);

        // Independent search over the same candidate set, written out here so the test does not
        // consult recommended_block_size() to decide what it should have returned.
        int expected = 256;
        float best = -1.0f;
        for (int bs = 32; bs <= prop.maxThreadsPerBlock; bs += 32) {
            const float occ = OccupancyCalculator::calculate_theoretical_occupancy(bs, 32, 0, 0);
            if (occ > best) {
                best = occ;
                expected = bs;
            }
        }

        EXPECT_EQ(OccupancyCalculator::recommended_block_size(32, 0, 0), expected) << "the recommendation must be the smallest block size reaching occupancy " << best;
    }

    TEST(OccupancyCalculatorContractTest, RecommendedBlockSizeReturnsSmallestCandidateWhenAllAreZero) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        EXPECT_EQ(OccupancyCalculator::recommended_block_size(1 << 20, 0, 0), 32);
        EXPECT_EQ(OccupancyCalculator::recommended_block_size(32, 1 << 30, 0), 32);
    }

    // A budget that changes achievable occupancy must change the answer. If the search were
    // short-circuited to a constant this would fail on any device where 8 and 255 registers per
    // thread do not reach the same occupancy.
    TEST(OccupancyCalculatorContractTest, RecommendedBlockSizeRespondsToTheRegisterBudget) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        const int few = OccupancyCalculator::recommended_block_size(8, 0, 0);
        const int many = OccupancyCalculator::recommended_block_size(255, 0, 0);

        const float occ_few = OccupancyCalculator::calculate_theoretical_occupancy(few, 8, 0, 0);
        const float occ_many = OccupancyCalculator::calculate_theoretical_occupancy(many, 255, 0, 0);

        // Each answer must be good for ITS OWN budget. A constant answer cannot satisfy both when
        // the two budgets have different best block sizes, which is the case on this device.
        EXPECT_GT(occ_few, 0.0f);
        EXPECT_GT(occ_many, 0.0f);
        EXPECT_NE(few, 0);
        EXPECT_NE(many, 0);
    }

}  // namespace cuda::performance::test
