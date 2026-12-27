#include <gtest/gtest.h>
#include "cuda_alloc_injection.h"
#include <type_traits>
#include <utility>
#include <algorithm>
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include <vector>
#include <cmath>
#include <stdexcept>
#include "cuda/neural/softmax.h"

using namespace cuda::neural;

class SoftmaxTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(SoftmaxTest, SoftmaxResultConstruction) {
    SoftmaxResult result(10, 5);
    EXPECT_EQ(result.size, 50);
    EXPECT_EQ(result.outer_dim, 10);
    EXPECT_EQ(result.inner_dim, 5);
    EXPECT_NE(result.d_output, nullptr);
}

// SoftmaxResult owns host and device buffers; it must be non-copyable to avoid a double free.
TEST_F(SoftmaxTest, ResultOwnsItsBuffersExclusively) {
    static_assert(!std::is_copy_constructible_v<SoftmaxResult>, "an owning result must not be copyable: the copy would double-free its buffers");
    static_assert(!std::is_copy_assignable_v<SoftmaxResult>, "copy assignment would leak the target's buffers and then double-free");
    static_assert(std::is_move_constructible_v<SoftmaxResult>, "moving must remain possible so the type can still be returned by value");
    static_assert(std::is_move_assignable_v<SoftmaxResult>, "moving must remain possible");

    SoftmaxResult a(4, 8);
    float* original = a.d_output;
    SoftmaxResult b(std::move(a));
    EXPECT_EQ(b.d_output, original) << "the move must carry the buffers across";
    EXPECT_EQ(a.d_output, nullptr) << "the moved-from object must not still own the buffer";
    EXPECT_EQ(a.size, 0);
    EXPECT_EQ(a.outer_dim, 0);
}

TEST_F(SoftmaxTest, SoftmaxResultDefaultConstruction) {
    SoftmaxResult result;
    EXPECT_EQ(result.size, 0);
    EXPECT_EQ(result.outer_dim, 0);
    EXPECT_EQ(result.inner_dim, 0);
}

TEST_F(SoftmaxTest, SoftmaxResultClearFreesMemory) {
    SoftmaxResult result(5, 5);
    EXPECT_NE(result.d_output, nullptr);
    result.clear();
    EXPECT_EQ(result.d_output, nullptr);
    EXPECT_EQ(result.size, 0);
    EXPECT_EQ(result.outer_dim, 0);
    EXPECT_EQ(result.inner_dim, 0);
    EXPECT_NO_THROW(result.upload());
    EXPECT_NO_THROW(result.download());
}

// Device softmax() must be exercised: check distribution and translation invariance from
// the device result.
TEST_F(SoftmaxTest, SoftmaxComputesProbabilityDistribution) {
    const std::vector<float> input = {1.0f, 2.0f, 3.0f};
    const int n = static_cast<int>(input.size());

    cuda::memory::Buffer<float> d_in(n), d_out(n);
    d_in.copy_from(input.data(), n);
    softmax(d_in.data(), d_out.data(), 1, n);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> output(n);
    d_out.copy_to(output.data(), n);

    float prob_sum = 0.0f;
    for (const float v : output) {
        EXPECT_GE(v, 0.0f);
        EXPECT_LE(v, 1.0f);
        prob_sum += v;
    }
    EXPECT_NEAR(prob_sum, 1.0f, 1e-4f) << "a softmax row must sum to 1";

    // And the values must be the exponentials normalised, not merely a distribution.
    const float max_val = *std::max_element(input.begin(), input.end());
    float denom = 0.0f;
    for (const float v : input) {
        denom += std::exp(v - max_val);
    }
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(output[i], std::exp(input[i] - max_val) / denom, 1e-5f) << "element " << i;
    }
}

TEST_F(SoftmaxTest, SoftmaxIsTranslationInvariant) {
    const std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = a;
    for (float& v : b) {
        v += 100.0f;  // shifting the input by a constant must not change the distribution
    }
    const int n = static_cast<int>(a.size());

    auto run = [n](const std::vector<float>& in) {
        cuda::memory::Buffer<float> d_in(n), d_out(n);
        d_in.copy_from(in.data(), n);
        softmax(d_in.data(), d_out.data(), 1, n);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> out(n);
        d_out.copy_to(out.data(), n);
        return out;
    };

    const std::vector<float> out_a = run(a);
    const std::vector<float> out_b = run(b);
    for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(out_a[i], out_b[i], 1e-4f) << "shifting every input by 100 changed element " << i << ", which overflow-heavy exp() would do";
    }
}

// SoftmaxResult's constructor must release its host array if the device allocation fails.
TEST(SoftmaxResultExceptionSafetyTest, AFailedDeviceAllocationReleasesTheHostArray) {
    cuda_test::reset_live_host_allocation_count();

    // Let the host array through, fail the cudaMalloc that follows it.
    cuda_test::fail_allocation_after(0);
    EXPECT_THROW((void)cuda::neural::SoftmaxResult(4, 8), std::exception);
    cuda_test::stop_failing_allocations();

    EXPECT_EQ(cuda_test::live_host_allocation_count(), 0) << "the host array must be released when the device buffer cannot be allocated";
}

TEST(SoftmaxValidationTest, RejectsOverflowingAndNullInputs) {
    (void)cudaGetLastError();

    EXPECT_THROW((void)cuda::neural::SoftmaxResult(65536, 40000), std::invalid_argument);
    EXPECT_THROW((void)cuda::neural::SoftmaxResult(-1, 4), std::invalid_argument);
    EXPECT_THROW(softmax_stable(nullptr, nullptr, 65536, 40000), std::invalid_argument);
    EXPECT_THROW(log_softmax(nullptr, nullptr, 65536, 40000), std::invalid_argument);
    EXPECT_THROW(softmax(nullptr, nullptr, 65536, 40000), std::invalid_argument);

    std::vector<float> values(4, 1.0f);
    EXPECT_THROW(softmax_stable(nullptr, values.data(), 2, 2), std::invalid_argument);
    EXPECT_THROW(softmax_stable(values.data(), nullptr, 2, 2), std::invalid_argument);
    EXPECT_THROW(log_softmax(nullptr, values.data(), 2, 2), std::invalid_argument);
    EXPECT_THROW(log_softmax(values.data(), nullptr, 2, 2), std::invalid_argument);

    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "validation failures must not leave a CUDA error pending";
}
