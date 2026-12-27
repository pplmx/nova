/**
 * @file occupancy_device_test.cu
 * @brief Device-kernel contracts for OccupancyAnalyzer::recommend
 */

#include <cuda/observability/occupancy_analyzer.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

namespace cuda::observability::test {

    namespace {

        __global__ void occupancy_probe_kernel(float* out) {
            const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (index == 0 && out != nullptr) {
                out[0] = 1.0f;
            }
        }

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

    }  // namespace

    TEST(OccupancyDeviceTest, RecommendedGridSizeMatchesCudaDeviceWideMinimum) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        int expected_blocks = 0;
        int expected_block_size = 0;
        ASSERT_EQ(cudaOccupancyMaxPotentialBlockSize(&expected_blocks, &expected_block_size, occupancy_probe_kernel, 0, 0), cudaSuccess);

        OccupancyAnalyzer analyzer(0);
        const auto recommendation = analyzer.recommend(reinterpret_cast<const void*>(occupancy_probe_kernel), 0, 0);

        EXPECT_EQ(recommendation.recommended_block_size, expected_block_size);
        EXPECT_EQ(recommendation.recommended_grid_size, expected_blocks)
            << "recommended_grid_size must use cudaOccupancyMaxPotentialBlockSize's device-wide minimum without multiplying by SM count again";
    }

}  // namespace cuda::observability::test
