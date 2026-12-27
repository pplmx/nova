#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <stdexcept>
#include "cuda/image/morphology.h"
#include "cuda/image/types.h"
#include "cuda/device/device_utils.h"
#include <vector>
#include <algorithm>

using namespace cuda::image;

class MorphologyTest : public ::testing::Test {
protected:
    size_t width_ = 32;
    size_t height_ = 32;
    size_t size_;
    std::vector<uint8_t> h_input_;
    std::vector<uint8_t> h_output_;
    uint8_t* d_input_ = nullptr;
    uint8_t* d_output_ = nullptr;

    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        (void)cudaDeviceSynchronize();

        size_ = width_ * height_ * 3;
        h_input_.resize(size_);
        h_output_.resize(size_);

        CUDA_CHECK(cudaMalloc(&d_input_, size_ * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_output_, size_ * sizeof(uint8_t)));
    }

    void TearDown() override {
        CUDA_CHECK(cudaFree(d_input_));
        CUDA_CHECK(cudaFree(d_output_));
    }

    void uploadInput() { CUDA_CHECK(cudaMemcpy(d_input_, h_input_.data(), size_ * sizeof(uint8_t), cudaMemcpyHostToDevice)); }

    void downloadOutput() { CUDA_CHECK(cudaMemcpy(h_output_.data(), d_output_, size_ * sizeof(uint8_t), cudaMemcpyDeviceToHost)); }
};

TEST_F(MorphologyTest, ThresholdAllBlack) {
    h_input_.assign(size_, 200);
    uploadInput();

    applyThreshold(d_input_, d_output_, width_, height_, 128);
    downloadOutput();

    for (size_t i = 0; i < size_; ++i) {
        EXPECT_EQ(h_output_[i], 255);
    }
}

TEST_F(MorphologyTest, ThresholdAllWhite) {
    h_input_.assign(size_, 50);
    uploadInput();

    applyThreshold(d_input_, d_output_, width_, height_, 128);
    downloadOutput();

    for (size_t i = 0; i < size_; ++i) {
        EXPECT_EQ(h_output_[i], 0);
    }
}

TEST_F(MorphologyTest, ThresholdMixed) {
    for (size_t i = 0; i < size_; ++i) {
        h_input_[i] = (i % 256);
    }
    uploadInput();

    applyThreshold(d_input_, d_output_, width_, height_, 128);
    downloadOutput();

    for (size_t i = 0; i < size_; ++i) {
        uint8_t expected = (h_input_[i] > 128) ? 255 : 0;
        EXPECT_EQ(h_output_[i], expected);
    }
}

TEST_F(MorphologyTest, ErodeSolidImage) {
    h_input_.assign(size_, 255);
    uploadInput();

    erodeImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    for (size_t i = 0; i < size_; ++i) {
        EXPECT_EQ(h_output_[i], 255);
    }
}

// Morphology entry points must validate kernel_size: negative values produce degenerate
// kernels that silently return all-white erosion or all-black dilation, and even sizes run
// a larger window than requested.
TEST_F(MorphologyTest, MorphologyRejectsANonPositiveKernelSize) {
    h_input_.assign(size_, 128);
    uploadInput();

    EXPECT_THROW(erodeImage(d_input_, d_output_, width_, height_, -3), std::invalid_argument) << "a negative kernel collapsed the window and returned an all-white image";
    EXPECT_THROW(erodeImage(d_input_, d_output_, width_, height_, 0), std::invalid_argument);
    EXPECT_THROW(dilateImage(d_input_, d_output_, width_, height_, -3), std::invalid_argument) << "the same window collapse made dilation write an all-black image";
    EXPECT_THROW(dilateImage(d_input_, d_output_, width_, height_, 0), std::invalid_argument);
    EXPECT_THROW(openingImage(d_input_, d_output_, width_, height_, -3), std::invalid_argument);
    EXPECT_THROW(closingImage(d_input_, d_output_, width_, height_, -3), std::invalid_argument);
}

TEST_F(MorphologyTest, ErodeSingleDarkPixel) {
    h_input_.assign(size_, 255);
    h_input_[size_ / 2] = 0;
    uploadInput();

    erodeImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    bool hasZero = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] == 0) {
            hasZero = true;
        }
    }
    EXPECT_TRUE(hasZero);
}

TEST_F(MorphologyTest, DilateSolidImage) {
    h_input_.assign(size_, 0);
    uploadInput();

    dilateImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    for (size_t i = 0; i < size_; ++i) {
        EXPECT_EQ(h_output_[i], 0);
    }
}

TEST_F(MorphologyTest, DilateSingleBrightPixel) {
    h_input_.assign(size_, 0);
    h_input_[size_ / 2] = 255;
    uploadInput();

    dilateImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    bool hasBright = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] == 255) {
            hasBright = true;
        }
    }
    EXPECT_TRUE(hasBright);
}

TEST_F(MorphologyTest, OpeningThenClosing) {
    for (size_t i = 0; i < size_; ++i) {
        h_input_[i] = static_cast<uint8_t>(i % 256);
    }
    uploadInput();

    openingImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    bool changed = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] != h_input_[i]) {
            changed = true;
            break;
        }
    }
    EXPECT_TRUE(changed);
}

TEST_F(MorphologyTest, ClosingThenOpening) {
    for (size_t i = 0; i < size_; ++i) {
        h_input_[i] = static_cast<uint8_t>((i * 7) % 256);
    }
    uploadInput();

    closingImage(d_input_, d_output_, width_, height_, 3);
    downloadOutput();

    bool changed = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] != h_input_[i]) {
            changed = true;
            break;
        }
    }
    EXPECT_TRUE(changed);
}

TEST_F(MorphologyTest, TallImageErodeDoesNotExceedGridYLimit) {
    constexpr size_t width = 1;
    constexpr size_t height = 65536 * 16 + 1;
    constexpr size_t size = width * height * 3;
    std::vector<uint8_t> input(size, 77);
    std::vector<uint8_t> output(size, 0);

    uint8_t* d_input = nullptr;
    uint8_t* d_output = nullptr;
    ASSERT_EQ(cudaMalloc(&d_input, size), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_output, size), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_input, input.data(), size, cudaMemcpyHostToDevice), cudaSuccess);

    EXPECT_NO_THROW(erodeImage(d_input, d_output, width, height, 1));
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(output.data(), d_output, size, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(output.front(), 77);
    EXPECT_EQ(output[output.size() / 2], 77);
    EXPECT_EQ(output.back(), 77);

    EXPECT_EQ(cudaFree(d_input), cudaSuccess);
    EXPECT_EQ(cudaFree(d_output), cudaSuccess);
}

TEST_F(MorphologyTest, SharpenOutputInRange) {
    for (size_t i = 0; i < size_; ++i) {
        h_input_[i] = static_cast<uint8_t>(i % 256);
    }
    uploadInput();

    sharpenImage(d_input_, d_output_, width_, height_, 0.5f);
    downloadOutput();

    // Sawtooth input has hard discontinuities, so a real sharpen must change some pixels;
    // this distinguishes a kernel that ran from one that left the image untouched or constant.
    size_t changed = 0;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] != h_input_[i]) {
            ++changed;
        }
    }
    EXPECT_GT(changed, 0u) << "sharpenImage did not change a sawtooth input, so it did nothing";
    EXPECT_LT(changed, size_) << "every pixel changed, which a Laplacian sharpen does not do to flat regions";
}

TEST_F(MorphologyTest, SharpenPreservesDimensions) {
    width_ = 64;
    height_ = 48;
    size_ = width_ * height_ * 3;
    h_input_.resize(size_);
    h_output_.resize(size_);

    CUDA_CHECK(cudaFree(d_input_));
    CUDA_CHECK(cudaFree(d_output_));
    CUDA_CHECK(cudaMalloc(&d_input_, size_ * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_output_, size_ * sizeof(uint8_t)));

    for (size_t i = 0; i < size_; ++i) {
        h_input_[i] = 128;
    }
    uploadInput();

    sharpenImage(d_input_, d_output_, width_, height_, 1.0f);
    downloadOutput();

    // A uniform image has zero Laplacian everywhere, so any strength must leave it untouched.
    for (size_t i = 0; i < size_; ++i) {
        EXPECT_EQ(h_output_[i], 128) << "a uniform image has no edges to sharpen (index " << i << ")";
    }
}

TEST_F(MorphologyTest, ErodeLargerKernel) {
    h_input_.assign(size_, 255);
    h_input_[size_ / 2] = 0;
    uploadInput();

    erodeImage(d_input_, d_output_, width_, height_, 5);
    downloadOutput();

    bool hasZero = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] == 0) {
            hasZero = true;
        }
    }
    EXPECT_TRUE(hasZero);
}

TEST_F(MorphologyTest, DilateLargerKernel) {
    h_input_.assign(size_, 0);
    h_input_[size_ / 2] = 255;
    uploadInput();

    dilateImage(d_input_, d_output_, width_, height_, 5);
    downloadOutput();

    bool hasBright = false;
    for (size_t i = 0; i < size_; ++i) {
        if (h_output_[i] == 255) {
            hasBright = true;
        }
    }
    EXPECT_TRUE(hasBright);
}
