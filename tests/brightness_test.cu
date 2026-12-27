#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <memory>
#include <cstring>
#include <cstddef>
#include <cstdint>

#include "cuda/device/device_utils.h"
#include "cuda/image/brightness.h"
#include "test_patterns.cuh"

using cuda::image::adjustBrightnessContrast;

class BrightnessTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        (void)cudaDeviceSynchronize();

        width_ = 64;
        height_ = 64;
        size_ = width_ * height_ * 3;

        h_input_ = std::make_unique<unsigned char[]>(size_);
        h_output_ = std::make_unique<unsigned char[]>(size_);
        h_expected_ = std::make_unique<unsigned char[]>(size_);

        CUDA_CHECK(cudaMalloc(&d_input_, size_));
        CUDA_CHECK(cudaMalloc(&d_output_, size_));
    }

    void TearDown() override {
        CUDA_CHECK(cudaFree(d_input_));
        CUDA_CHECK(cudaFree(d_output_));
    }

    void runAndDownload() {
        CUDA_CHECK(cudaMemcpy(d_input_, h_input_.get(), size_, cudaMemcpyHostToDevice));
        adjustBrightnessContrast(d_input_, d_output_, width_, height_, contrast_factor_, brightness_offset_);
        CUDA_CHECK(cudaMemcpy(h_output_.get(), d_output_, size_, cudaMemcpyDeviceToHost));
    }

    size_t width_;
    size_t height_;
    size_t size_;
    float contrast_factor_ = 1.0f;
    float brightness_offset_ = 0.0f;
    std::unique_ptr<unsigned char[]> h_input_;
    std::unique_ptr<unsigned char[]> h_output_;
    std::unique_ptr<unsigned char[]> h_expected_;
    uint8_t* d_input_;
    uint8_t* d_output_;
};

TEST_F(BrightnessTest, Identity) {
    generateSolid(h_input_.get(), width_, height_, 128);
    std::memset(h_expected_.get(), 128, size_);

    contrast_factor_ = 1.0f;
    brightness_offset_ = 0.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, BrightnessIncrease) {
    generateSolid(h_input_.get(), width_, height_, 100);
    std::memset(h_expected_.get(), 150, size_);

    contrast_factor_ = 1.0f;
    brightness_offset_ = 50.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, BrightnessDecrease) {
    generateSolid(h_input_.get(), width_, height_, 200);
    std::memset(h_expected_.get(), 150, size_);

    contrast_factor_ = 1.0f;
    brightness_offset_ = -50.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, ContrastIncrease) {
    generateSolid(h_input_.get(), width_, height_, 64);
    std::memset(h_expected_.get(), 128, size_);

    contrast_factor_ = 2.0f;
    brightness_offset_ = 0.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, BrightnessAndContrastCombined) {
    generateSolid(h_input_.get(), width_, height_, 100);

    contrast_factor_ = 1.5f;
    brightness_offset_ = 30.0f;
    runAndDownload();

    for (size_t i = 0; i < size_; ++i) {
        int expected = static_cast<int>(1.5f * 100.0f + 30.0f);
        expected = std::min(255, std::max(0, expected));
        EXPECT_EQ(h_output_[i], static_cast<unsigned char>(expected));
    }
}

TEST_F(BrightnessTest, ClampingAtUpperBound) {
    generateSolid(h_input_.get(), width_, height_, 200);
    std::memset(h_expected_.get(), 255, size_);

    contrast_factor_ = 1.5f;
    brightness_offset_ = 100.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, ClampingAtLowerBound) {
    generateSolid(h_input_.get(), width_, height_, 50);
    std::memset(h_expected_.get(), 0, size_);

    contrast_factor_ = 0.5f;
    brightness_offset_ = -100.0f;
    runAndDownload();

    EXPECT_TRUE(compareBuffers(h_expected_.get(), h_output_.get(), size_));
}

TEST_F(BrightnessTest, SinglePixel) {
    size_t size = 3;
    std::vector<unsigned char> input(size, 100);
    std::vector<unsigned char> output(size, 0);

    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, size));
    CUDA_CHECK(cudaMalloc(&d_output, size));

    CUDA_CHECK(cudaMemcpy(d_input, input.data(), size, cudaMemcpyHostToDevice));
    adjustBrightnessContrast(d_input, d_output, 1, 1, 1.5f, 30.0f);
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, size, cudaMemcpyDeviceToHost));

    EXPECT_EQ(output[0], 180);  // 100 * 1.5 + 30 = 180
    EXPECT_EQ(output[1], 180);
    EXPECT_EQ(output[2], 180);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

TEST_F(BrightnessTest, LargeImage) {
    size_t size = 2048 * 2048 * 3;
    std::vector<unsigned char> input(size, 128);
    std::vector<unsigned char> output(size, 0);

    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, size));
    CUDA_CHECK(cudaMalloc(&d_output, size));

    CUDA_CHECK(cudaMemcpy(d_input, input.data(), size, cudaMemcpyHostToDevice));
    adjustBrightnessContrast(d_input, d_output, 2048, 2048, 1.0f, 10.0f);
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, size, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(output[i], 138);
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

TEST_F(BrightnessTest, TallImageDoesNotExceedGridYLimit) {
    constexpr size_t width = 1;
    constexpr size_t height = 65536 * 16 + 1;
    constexpr size_t size = width * height * 3;
    std::vector<uint8_t> input(size, 128);
    std::vector<uint8_t> output(size, 0);

    uint8_t* d_input = nullptr;
    uint8_t* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_input, size), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_output, size), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_input, input.data(), size, cudaMemcpyHostToDevice), cudaSuccess);

    EXPECT_NO_THROW(adjustBrightnessContrast(d_input, d_output, width, height, 1.0f, 0.0f));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(output.data(), d_output, size, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(output.front(), 128);
    EXPECT_EQ(output[output.size() / 2], 128);
    EXPECT_EQ(output.back(), 128);

    EXPECT_EQ(cudaFree(d_input), cudaSuccess);
    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(BrightnessTest, ExtremeBrightness) {
    size_t size = 3;
    std::vector<unsigned char> input(size, 255);
    std::vector<unsigned char> output(size, 0);

    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, size));
    CUDA_CHECK(cudaMalloc(&d_output, size));

    CUDA_CHECK(cudaMemcpy(d_input, input.data(), size, cudaMemcpyHostToDevice));
    adjustBrightnessContrast(d_input, d_output, 1, 1, 2.0f, 100.0f);
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, size, cudaMemcpyDeviceToHost));

    // 255 * 2 + 100 = 610, clamped to 255
    EXPECT_EQ(output[0], 255);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}
