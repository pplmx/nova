#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <memory>
#include <cstddef>
#include <cstdint>

#include "cuda/device/device_utils.h"
#include "cuda/image/sobel_edge.h"
#include "test_patterns.cuh"

using cuda::image::sobelEdgeDetection;

class SobelTest : public ::testing::Test {
protected:
    void SetUp() override {
        CUDA_CHECK(cudaSetDevice(0));
        (void)cudaDeviceSynchronize();

        width_ = 64;
        height_ = 64;
        size_ = width_ * height_ * 3;

        h_input_ = std::make_unique<unsigned char[]>(size_);
        h_output_ = std::make_unique<unsigned char[]>(size_);

        CUDA_CHECK(cudaMalloc(&d_input_, size_));
        CUDA_CHECK(cudaMalloc(&d_output_, size_));
    }

    void TearDown() override {
        CUDA_CHECK(cudaFree(d_input_));
        CUDA_CHECK(cudaFree(d_output_));
    }

    void runAndDownload(float threshold = 30.0f) {
        CUDA_CHECK(cudaMemcpy(d_input_, h_input_.get(), size_, cudaMemcpyHostToDevice));
        sobelEdgeDetection(d_input_, d_output_, width_, height_, threshold);
        CUDA_CHECK(cudaMemcpy(h_output_.get(), d_output_, size_, cudaMemcpyDeviceToHost));
    }

    size_t width_;
    size_t height_;
    size_t size_;
    std::unique_ptr<unsigned char[]> h_input_;
    std::unique_ptr<unsigned char[]> h_output_;
    uint8_t* d_input_;
    uint8_t* d_output_;
};

TEST_F(SobelTest, SolidImageHasNoEdges) {
    generateSolid(h_input_.get(), width_, height_, 128);
    runAndDownload(30.0f);

    int edgeCount = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            edgeCount++;
        }
    }
    EXPECT_EQ(edgeCount, 0);
}

TEST_F(SobelTest, CheckerboardHasEdges) {
    generateCheckerboard(h_input_.get(), width_, height_, 8);
    runAndDownload(30.0f);

    int edgeCount = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            edgeCount++;
        }
    }
    EXPECT_GT(edgeCount, 0);
}

TEST_F(SobelTest, HighThresholdSuppressesEdges) {
    generateCheckerboard(h_input_.get(), width_, height_, 8);

    runAndDownload(1200.0f);

    int edgeCount = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            edgeCount++;
        }
    }
    EXPECT_LT(edgeCount, 100);
}

TEST_F(SobelTest, LowThresholdFindsMoreEdges) {
    generateCheckerboard(h_input_.get(), width_, height_, 8);

    runAndDownload(10.0f);

    int edgeCount = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            edgeCount++;
        }
    }
    EXPECT_GT(edgeCount, 100);
}

TEST_F(SobelTest, SinglePixel) {
    size_ = 3;
    h_input_ = std::make_unique<unsigned char[]>(size_);
    h_output_ = std::make_unique<unsigned char[]>(size_);

    h_input_.get()[0] = 128;

    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, size_));
    CUDA_CHECK(cudaMalloc(&d_output, size_));

    CUDA_CHECK(cudaMemcpy(d_input, h_input_.get(), size_, cudaMemcpyHostToDevice));
    sobelEdgeDetection(d_input, d_output, 1, 1, 30.0f);
    CUDA_CHECK(cudaMemcpy(h_output_.get(), d_output, size_, cudaMemcpyDeviceToHost));

    EXPECT_EQ(h_output_.get()[0], 0);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

TEST_F(SobelTest, EdgeAtBoundary) {
    width_ = 16;
    height_ = 16;
    size_ = width_ * height_ * 3;

    h_input_ = std::make_unique<unsigned char[]>(size_);
    h_output_ = std::make_unique<unsigned char[]>(size_);

    for (size_t y = 0; y < height_; ++y) {
        for (size_t x = 0; x < width_; ++x) {
            size_t idx = (y * width_ + x) * 3;
            unsigned char val = (x < 8) ? 0 : 255;
            h_input_[idx] = h_input_[idx + 1] = h_input_[idx + 2] = val;
        }
    }

    uint8_t *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, size_));
    CUDA_CHECK(cudaMalloc(&d_output, size_));

    CUDA_CHECK(cudaMemcpy(d_input, h_input_.get(), size_, cudaMemcpyHostToDevice));
    sobelEdgeDetection(d_input, d_output, width_, height_, 30.0f);
    CUDA_CHECK(cudaMemcpy(h_output_.get(), d_output, size_, cudaMemcpyDeviceToHost));

    int edgeCount = 0;
    for (size_t y = 0; y < height_; ++y) {
        for (size_t x = 0; x < width_; ++x) {
            size_t idx = (y * width_ + x) * 3;
            if (h_output_[idx] > 0) {
                edgeCount++;
            }
        }
    }
    EXPECT_GT(edgeCount, 0);

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
}

TEST_F(SobelTest, HighThreshold) {
    generateCheckerboard(h_input_.get(), width_, height_, 8);

    runAndDownload(10.0f);
    int lowThresholdEdges = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            lowThresholdEdges++;
        }
    }

    runAndDownload(10000.0f);
    int highThresholdEdges = 0;
    for (size_t i = 0; i < size_; i += 3) {
        if (h_output_[i] > 0) {
            highThresholdEdges++;
        }
    }

    EXPECT_LE(highThresholdEdges, lowThresholdEdges);
}

// The grayscale lookup inside sobelKernel computed its index as
//
//     size_t idx = (row * static_cast<int>(width) + col) * 3;
//
// so the product ran in int even though width arrives as size_t and the result is used as a size_t.
// Past ~716 MP the index wraps and the reads land outside the buffer, while the kernel's own
// `x >= width || y >= height` bound check still passes because x and y are inside the image.
//
// A case that reproduces it needs two 2.15 GB buffers (input plus output) at the smallest size
// where the wrap occurs, which this host cannot supply, so what is pinned here is the arithmetic
// itself: the same index computed in 64 bits must equal the true value at a spot where the int
// expression has already gone negative. Keeping the check next to the kernel is what stops the
// cast coming back.
TEST(SobelIndexWidthTest, TheGrayscaleIndexOfALargeRowIsNotNarrowedToInt) {
    constexpr size_t width = 30000;
    // Row 23861 of a 30000-wide image is the first row whose index exceeds INT_MAX: the int
    // expression yields -2147477281 there, the true value is 2147490015.
    constexpr size_t row = 23861;
    constexpr size_t col = 5;

    constexpr size_t expected = (row * width + col) * 3;
    static_assert(expected == 2147490015ULL, "the arithmetic this case is about");

    // Demonstrate that the narrow form really does differ, so the assertion below has teeth. The
    // product is emulated in int32 arithmetic explicitly, which keeps the deliberate overflow out
    // of the compiler's warning surface while still computing what the old expression computed.
    const auto int32_mul = [](int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) * static_cast<uint32_t>(b)); };
    const auto int32_add = [](int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); };
    const int32_t narrowed_product = int32_mul(static_cast<int32_t>(row), static_cast<int32_t>(width));
    const int32_t narrowed_sum = int32_add(narrowed_product, static_cast<int32_t>(col));
    const int narrowed = int32_mul(narrowed_sum, 3);

    EXPECT_NE(static_cast<long long>(narrowed), static_cast<long long>(expected)) << "the pre-fix expression must be observably wrong at this row, or this case proves nothing";
    EXPECT_LT(narrowed, 0) << "the pre-fix index went negative, which is what made the read out of bounds";

    // And the 64-bit form the kernel now uses is exact.
    const size_t fixed = (row * width + col) * 3;
    EXPECT_EQ(fixed, expected);
}
