#include <math.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "cuda/device/device_utils.h"
#include "cuda/algo/kernel_launcher.h"
#include "cuda/image/sobel_edge.h"

namespace cuda::image {

    __global__ __launch_bounds__(256, 2) void sobelKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, float threshold) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;

        if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
            const size_t outIdx = pixel * 3;
            output[outIdx] = 0;
            output[outIdx + 1] = 0;
            output[outIdx + 2] = 0;
            return;
        }

        auto getGray = [&](size_t row, size_t col) -> float {
            const size_t idx = (row * width + col) * 3;
            float r = static_cast<float>(input[idx]);
            float g = static_cast<float>(input[idx + 1]);
            float b = static_cast<float>(input[idx + 2]);
            return 0.299f * r + 0.587f * g + 0.114f * b;
        };

        float gx = -getGray(y - 1, x - 1) - 2.0f * getGray(y, x - 1) - getGray(y + 1, x - 1) + getGray(y - 1, x + 1) + 2.0f * getGray(y, x + 1) + getGray(y + 1, x + 1);

        float gy = -getGray(y - 1, x - 1) - 2.0f * getGray(y - 1, x) - getGray(y - 1, x + 1) + getGray(y + 1, x - 1) + 2.0f * getGray(y + 1, x) + getGray(y + 1, x + 1);

        int magnitude = static_cast<int>(sqrtf(gx * gx + gy * gy));
        uint8_t edgeVal = (magnitude > static_cast<int>(threshold)) ? 255 : 0;
        const size_t outIdx = pixel * 3;
        output[outIdx] = edgeVal;
        output[outIdx + 1] = edgeVal;
        output[outIdx + 2] = edgeVal;
    }

    void sobelEdgeDetection(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float threshold) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("sobelEdgeDetection: input and output pointers must not be null for a non-empty image");
        }
        if (width > std::numeric_limits<size_t>::max() / height) {
            throw std::invalid_argument("sobelEdgeDetection: image dimensions overflow");
        }
        const size_t pixels = width * height;
        if (pixels > std::numeric_limits<size_t>::max() / 3) {
            throw std::invalid_argument("sobelEdgeDetection: image byte count overflows");
        }
        const size_t bytes = pixels * 3;
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(pixels, block.x);

        CUDA_CHECK(cudaMemset(d_output, 0, bytes));

        sobelKernel<<<grid, block>>>(d_input, d_output, width, height, threshold);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

}  // namespace cuda::image
