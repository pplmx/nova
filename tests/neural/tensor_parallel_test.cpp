#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "cuda/neural/tensor_parallel_matmul.h"
#include "cuda/neural/tensor_parallel_profile.h"

using namespace cuda::neural;

// CPU-only contracts; do not cudaDeviceReset(): it invalidates the shared
// NcclContext's communicators and later multi-GPU suites hang.
class TensorParallelTest : public ::testing::Test {};

TEST_F(TensorParallelTest, RequiredBufferSizeFormula) {
    constexpr size_t size_2gpus = TensorParallelMatmul::required_buffer_size(1024, 1024, 1024, 2);
    constexpr size_t size_4gpus = TensorParallelMatmul::required_buffer_size(1024, 1024, 1024, 4);
    EXPECT_GT(size_2gpus, 0u);
    EXPECT_GT(size_4gpus, 0u);
    EXPECT_EQ(size_2gpus, size_4gpus * 2);
}

TEST_F(TensorParallelTest, RequiredBufferSizeSingleGPU) {
    constexpr size_t size_1gpu = TensorParallelMatmul::required_buffer_size(1024, 1024, 1024, 1);
    EXPECT_EQ(size_1gpu, 0u);
}

TEST_F(TensorParallelTest, TensorParallelProfileCalculation) {
    auto profile = TensorParallelProfiler::profile(32, 128, 768, 2);

    EXPECT_GT(profile.weight_shard_bytes, 0u);
    EXPECT_GT(profile.activation_bytes, 0u);
    EXPECT_GT(profile.gradient_bytes, 0u);
    EXPECT_GT(profile.total_bytes, 0u);
    EXPECT_GE(profile.max_tp_degree, 1);
}

TEST_F(TensorParallelTest, TensorParallelProfileGradientLargerThanActivation) {
    auto profile = TensorParallelProfiler::profile(32, 128, 768, 2);
    EXPECT_GE(profile.gradient_bytes, profile.activation_bytes);
}

TEST_F(TensorParallelTest, EstimateMemoryPerGPU) {
    size_t mem_1gpu = TensorParallelProfiler::estimate_memory_per_gpu(768, 1);
    size_t mem_2gpu = TensorParallelProfiler::estimate_memory_per_gpu(768, 2);
    size_t mem_4gpu = TensorParallelProfiler::estimate_memory_per_gpu(768, 4);

    EXPECT_GT(mem_1gpu, 0u);
    EXPECT_GT(mem_2gpu, 0u);
    EXPECT_GT(mem_4gpu, 0u);

    EXPECT_EQ(mem_2gpu, mem_1gpu / 2);
    EXPECT_EQ(mem_4gpu, mem_1gpu / 4);
}

// estimate_memory_per_gpu() must return 0 for non-positive or overflowing inputs instead
// of dividing by zero (SIGFPE) or wrapping to a small estimate.
TEST_F(TensorParallelTest, ADegreeOrDimensionThatIsNotPositiveReturnsZeroInsteadOfCrashing) {
    // These would abort the process before the guard existed, so reaching the assertions at all
    // is part of what the case checks.
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(4096, 0), 0u) << "a zero TP degree divided by zero";
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(4096, -1), 0u) << "a negative TP degree is not a degree";
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(0, 1), 0u) << "no hidden dimension, no weights";
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(-1, 1), 0u) << "a negative dimension wrapped through size_t and reported 44 bytes";

    // And the valid path still answers.
    EXPECT_GT(TensorParallelProfiler::estimate_memory_per_gpu(4096, 4), 0u);
}

TEST_F(TensorParallelTest, ProfileRejectsNonPositiveArguments) {
    EXPECT_THROW((void)TensorParallelProfiler::profile(0, 128, 768, 2), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(32, 0, 768, 2), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(32, 128, 0, 2), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(32, 128, 768, 0), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(-1, 128, 768, 2), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(32, 128, 768, -2), std::invalid_argument);
}

TEST_F(TensorParallelTest, RecommendationRejectsNonPositiveArguments) {
    EXPECT_THROW((void)TensorParallelProfiler::recommend_tp_degree(0, 128, 768), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::recommend_tp_degree(32, 0, 768), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::recommend_tp_degree(32, 128, 0), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::recommend_tp_degree(-1, 128, 768), std::invalid_argument);
}

TEST_F(TensorParallelTest, MaxTpForBudgetRejectsNonPositiveHidden) {
    EXPECT_THROW((void)TensorParallelProfiler::max_tp_for_budget(0, static_cast<size_t>(1) << 20), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::max_tp_for_budget(-1, static_cast<size_t>(1) << 20), std::invalid_argument);
}

TEST_F(TensorParallelTest, AvailableMemoryRestoresTheActiveDevice) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "requires at least two CUDA devices";
    }
    int original = 0;
    ASSERT_EQ(cudaGetDevice(&original), cudaSuccess);
    const int probe = original == 0 ? 1 : 0;
    ASSERT_EQ(cudaSetDevice(probe), cudaSuccess);

    const size_t available = TensorParallelProfiler::available_memory(original);
    int restored = -1;
    const cudaError_t err = cudaGetDevice(&restored);
    (void)cudaSetDevice(original);

    ASSERT_EQ(err, cudaSuccess);
    EXPECT_EQ(restored, probe) << "available_memory must restore the caller's active device";
    EXPECT_GT(available, 0u);
}

TEST_F(TensorParallelTest, LargeDimensionsRejectOrReturnZeroOnOverflow) {
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(std::numeric_limits<int>::max(), 1), 0u);
    EXPECT_EQ(TensorParallelProfiler::estimate_memory_per_gpu(std::numeric_limits<int>::max() / 2, 1), 0u);
    EXPECT_GT(TensorParallelProfiler::estimate_memory_per_gpu(4096, 4), 0u);

    EXPECT_THROW((void)TensorParallelProfiler::profile(1, 1, std::numeric_limits<int>::max(), 1), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(2000000000, 2000000000, 4096, 1), std::invalid_argument);
    EXPECT_THROW((void)TensorParallelProfiler::profile(2000000, 2000000, 2000000, 1), std::invalid_argument);
}

TEST_F(TensorParallelTest, FreeRecommendTpDegreeValidatesItsDimensions) {
    EXPECT_THROW((void)recommend_tp_degree(0, 8, 8), std::invalid_argument);
    EXPECT_THROW((void)recommend_tp_degree(8, 0, 8), std::invalid_argument);
    EXPECT_THROW((void)recommend_tp_degree(8, 8, 0), std::invalid_argument);
    EXPECT_THROW((void)recommend_tp_degree(-1, 8, 8), std::invalid_argument);
}

TEST_F(TensorParallelTest, StrategyEnumValues) {
    EXPECT_EQ(static_cast<int>(TensorParallelStrategy::ColumnParallel), 0);
    EXPECT_EQ(static_cast<int>(TensorParallelStrategy::RowParallel), 1);
}
