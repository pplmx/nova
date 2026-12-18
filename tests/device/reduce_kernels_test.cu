/**
 * @file reduce_kernels_test.cu
 * @brief Contracts for the parallel reduction kernels.
 *
 * include/cuda/device/reduce_kernels.h is compiled only by nvcc, so this lives in a .cu
 * file with its own executable registered via add_test. MAX/MIN must use the operation's
 * identity, not T{} (zero), since out-of-range padding participates in the reduction.
 */

#include <cuda/device/reduce_kernels.h>

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <vector>

namespace cuda::device::test {

    namespace {

        bool device_available() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return count > 0;
        }

        // Grid size needed to cover n elements with 2*block_size elements per block.
        size_t blocks_for(size_t n, size_t block_size = REDUCE_BLOCK_SIZE) {
            return (n + 2 * block_size - 1) / (2 * block_size);
        }

        __global__ void block_reduce_kernel_probe(const float* input, float* output, int count, ReduceOp op) {
            __shared__ float shared[256];
            const int tid = threadIdx.x;
            const float value = tid < count ? input[tid] : 0.0f;
            const float result = block_reduce(value, op, shared);
            if (tid == 0) {
                *output = result;
            }
        }

        __global__ void block_reduce_small_kernel_probe(float* output, ReduceOp op) {
            __shared__ float shared[16];
            const int tid = threadIdx.x;
            const float result = block_reduce(static_cast<float>(tid + 1), op, shared);
            if (tid == 0) {
                *output = result;
            }
        }

        __global__ void tile_bounds_probe(const int* input, int* output) {
            if (threadIdx.x == 0) {
                constexpr int kDefault = -99;
                output[0] = load_tile(input, -1, 4, kDefault);
                output[1] = load_tile(input, 0, 4, kDefault);
                output[2] = load_tile(input, 4, 4, kDefault);

                int local[4] = {10, 11, 12, 13};
                store_tile(local, -1, 99, 4);
                store_tile(local, 1, 42, 4);
                store_tile(local, 4, 88, 4);
                output[3] = local[0];
                output[4] = local[1];
                output[5] = local[3];
            }
        }

        /**
         * @brief Run one reduction kernel over `values` and return the first block result.
         * Every case is small enough to finish in a single block.
         */
        template <typename T>
        T reduce(const std::vector<T>& values, ReduceOp op, bool optimized, size_t block_size = REDUCE_BLOCK_SIZE) {
            T* device_in = nullptr;
            T* device_out = nullptr;
            const size_t bytes = values.size() * sizeof(T);
            cudaMalloc(&device_in, bytes);
            cudaMemcpy(device_in, values.data(), bytes, cudaMemcpyHostToDevice);

            const size_t grid = blocks_for(values.size(), block_size);
            cudaMalloc(&device_out, grid * sizeof(T));

            if (optimized) {
                reduce_optimized_kernel<T><<<grid, block_size>>>(device_in, device_out, values.size(), op);
            } else {
                reduce_basic_kernel<T><<<grid, block_size>>>(device_in, device_out, values.size(), op);
            }
            cudaDeviceSynchronize();

            T result {};
            cudaMemcpy(&result, device_out, sizeof(T), cudaMemcpyDeviceToHost);
            cudaFree(device_in);
            cudaFree(device_out);
            return result;
        }

    }  // namespace

    // With zero padding, an all-negative MAX returned 0.
    TEST(ReduceBasicKernelTest, MaxOverAllNegativeValues) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {-5.0f, -3.0f, -9.0f, -1.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::MAX, false), -1.0f) << "zero padding must not outrank the real values";
    }

    // With zero padding, an all-positive MIN returned 0.
    TEST(ReduceBasicKernelTest, MinOverAllPositiveValues) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {5.0f, 3.0f, 9.0f, 1.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::MIN, false), 1.0f);
    }

    TEST(ReduceBasicKernelTest, SumIsUnaffected) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::SUM, false), 10.0f);
    }

    TEST(ReduceBasicKernelTest, SignedIntegersUseTheirOwnBounds) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<int> negative = {-5, -3, -9, -1};
        EXPECT_EQ(reduce(negative, ReduceOp::MAX, false), -1);

        const std::vector<int> positive = {5, 3, 9, 1};
        EXPECT_EQ(reduce(positive, ReduceOp::MIN, false), 1);
    }

    TEST(ReduceBasicKernelTest, ExtremesAreRepresentable) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        // The identity must be outside the data range without clipping a real value.
        const std::vector<int> values = {INT_MAX, 0, INT_MIN};
        EXPECT_EQ(reduce(values, ReduceOp::MAX, false), INT_MAX);
        EXPECT_EQ(reduce(values, ReduceOp::MIN, false), INT_MIN);
    }

    TEST(ReduceBasicKernelTest, UnsignedTypesUseTheirOwnBounds) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        // An unsigned MAX identity must be 0, not a sign-bit artefact.
        const std::vector<unsigned int> values = {5u, 3u, 9u, 1u};
        EXPECT_EQ(reduce(values, ReduceOp::MAX, false), 9u);
        EXPECT_EQ(reduce(values, ReduceOp::MIN, false), 1u);
    }

    TEST(ReduceBasicKernelTest, SingleElementIsReturnedUnchanged) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<int> values = {-7};
        EXPECT_EQ(reduce(values, ReduceOp::MAX, false), -7);
        EXPECT_EQ(reduce(values, ReduceOp::MIN, false), -7);
        EXPECT_EQ(reduce(values, ReduceOp::SUM, false), -7);
    }

    TEST(ReduceBasicKernelTest, DoublesReduceLikeFloats) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<double> values = {-5.5, -3.5};
        EXPECT_DOUBLE_EQ(reduce(values, ReduceOp::MAX, false), -3.5);
    }

    // ------------------------------------------------ optimized kernel --------
    //
    // Optimized shuffle-based kernel shares the same identity requirement.

    TEST(ReduceOptimizedKernelTest, MaxOverAllNegativeValues) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {-5.0f, -3.0f, -9.0f, -1.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::MAX, true), -1.0f) << "the inactive-lane value must be MAX's identity, not zero";
    }

    TEST(ReduceOptimizedKernelTest, MinOverAllPositiveValues) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {5.0f, 3.0f, 9.0f, 1.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::MIN, true), 1.0f);
    }

    TEST(ReduceOptimizedKernelTest, SumMatchesTheBasicKernel) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
        EXPECT_FLOAT_EQ(reduce(values, ReduceOp::SUM, true), reduce(values, ReduceOp::SUM, false));
    }

    TEST(ReduceOptimizedKernelTest, AgreesWithTheBasicKernelOnAllOperations) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const std::vector<int> values = {-4, 8, -2, 16, 0, -32};
        for (const ReduceOp op : {ReduceOp::SUM, ReduceOp::MAX, ReduceOp::MIN}) {
            EXPECT_EQ(reduce(values, op, true), reduce(values, op, false)) << "the two kernels must agree for op " << static_cast<int>(op);
        }
    }

    // Both kernels must reduce correctly when blockDim is non-power-of-two (192, 48) or a
    // partial warp (16), which previously dropped shared-memory tails or used a full mask.
    TEST(ReduceKernelBlockSizeTest, HandlesNonPowerOfTwoAndSubWarpBlocks) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }

        for (const size_t block_size : {size_t {192}, size_t {48}, size_t {16}}) {
            const size_t count = 2 * block_size - 3;
            std::vector<int> values(count);
            int expected_sum = 0;
            int expected_max = std::numeric_limits<int>::min();
            int expected_min = std::numeric_limits<int>::max();
            for (size_t i = 0; i < count; ++i) {
                const int value = static_cast<int>((i * 7) % 23) - 11;
                values[i] = value;
                expected_sum += value;
                expected_max = std::max(expected_max, value);
                expected_min = std::min(expected_min, value);
            }

            for (const bool optimized : {false, true}) {
                EXPECT_EQ(reduce(values, ReduceOp::SUM, optimized, block_size), expected_sum) << "block_size=" << block_size << " optimized=" << optimized;
                EXPECT_EQ(reduce(values, ReduceOp::MAX, optimized, block_size), expected_max) << "block_size=" << block_size << " optimized=" << optimized;
                EXPECT_EQ(reduce(values, ReduceOp::MIN, optimized, block_size), expected_min) << "block_size=" << block_size << " optimized=" << optimized;
            }
        }
    }

    TEST(BlockReduceTest, FullBlockSumIncludesEveryHalf) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        std::vector<float> values(256);
        float expected = 0.0f;
        for (int i = 0; i < 256; ++i) {
            values[static_cast<size_t>(i)] = static_cast<float>(i + 1);
            expected += values[static_cast<size_t>(i)];
        }

        float* device_in = nullptr;
        float* device_out = nullptr;
        ASSERT_EQ(cudaMalloc(&device_in, values.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&device_out, sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_in, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        block_reduce_kernel_probe<<<1, 256>>>(device_in, device_out, 256, ReduceOp::SUM);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float result = 0.0f;
        ASSERT_EQ(cudaMemcpy(&result, device_out, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_FLOAT_EQ(result, expected);

        block_reduce_kernel_probe<<<1, 256>>>(device_in, device_out, 256, ReduceOp::MAX);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&result, device_out, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_FLOAT_EQ(result, 256.0f);

        cudaFree(device_in);
        cudaFree(device_out);
    }

    TEST(BlockReduceTest, SmallPow2BlockUsesActiveWarpMask) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        float* device_out = nullptr;
        ASSERT_EQ(cudaMalloc(&device_out, sizeof(float)), cudaSuccess);

        block_reduce_small_kernel_probe<<<1, 16>>>(device_out, ReduceOp::SUM);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float result = 0.0f;
        ASSERT_EQ(cudaMemcpy(&result, device_out, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_FLOAT_EQ(result, 136.0f);

        cudaFree(device_out);
    }

    TEST(TileBoundsTest, NegativeAndOutOfRangeIndicesAreGuarded) {
        if (!device_available()) {
            GTEST_SKIP() << "no CUDA device";
        }
        const int host_in[4] = {1, 2, 3, 4};
        int* device_in = nullptr;
        int* device_out = nullptr;
        ASSERT_EQ(cudaMalloc(&device_in, sizeof(host_in)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&device_out, 6 * sizeof(int)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice), cudaSuccess);

        tile_bounds_probe<<<1, 1>>>(device_in, device_out);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        int host_out[6] = {};
        ASSERT_EQ(cudaMemcpy(host_out, device_out, sizeof(host_out), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(host_out[0], -99);
        EXPECT_EQ(host_out[1], 1);
        EXPECT_EQ(host_out[2], -99);
        EXPECT_EQ(host_out[3], 10);
        EXPECT_EQ(host_out[4], 42);
        EXPECT_EQ(host_out[5], 13);

        cudaFree(device_in);
        cudaFree(device_out);
    }

}  // namespace cuda::device::test
