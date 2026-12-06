#include <gtest/gtest.h>

#include "cuda/neural/tensor_parallel_matmul.h"
#include "cuda/neural/tensor_parallel_profile.h"

using namespace cuda::neural;

// These are CPU-only contracts (buffer-size formulas, profiler structs,
// strategy enum values) — deliberately NO cudaDeviceReset() in SetUp: a reset
// here destroys the CUDA context the shared NcclContext singleton's
// communicators live on (undetectable to the context, per the v2.19
// shared-reset convention), so an earlier suite's initialized communicators
// go stale and a later multi-GPU suite hangs on them.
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

// estimate_memory_per_gpu() is a constexpr inline in a public header, and its divisions were
// unguarded. estimate_memory_per_gpu(4096, 0) died with SIGFPE (measured, the process exited 136
// from a floating-point exception) rather than returning. The one internal caller loops from
// `tp >= 1`, so the crash was reachable only from outside the library -- which is exactly the
// caller a public header cannot make assumptions about.
//
// A negative hidden_dim did not crash but returned 44: the cast to size_t wrapped and the product
// of two wrapped values landed on a small number. 44 bytes is not an estimate of anything.
//
// Both now return 0, the answer max_tp_for_budget() already uses for "does not fit".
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

TEST_F(TensorParallelTest, StrategyEnumValues) {
    EXPECT_EQ(static_cast<int>(TensorParallelStrategy::ColumnParallel), 0);
    EXPECT_EQ(static_cast<int>(TensorParallelStrategy::RowParallel), 1);
}
