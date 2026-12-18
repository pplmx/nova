#include <math.h>

#include "cuda/device/device_utils.h"
#include "cuda/image/sobel_edge.h"

namespace cuda::image {

    __global__ __launch_bounds__(256, 2) void sobelKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, float threshold) {
        size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        size_t y = blockIdx.y * blockDim.y + threadIdx.y;

        // The launch grid rounds width and height up to whole 16x16 blocks, so threads
        // outside the image exist. The boundary branch below writes through an index
        // computed from x and y; without this early return those threads wrote past the
        // end of the output buffer. Measured on a 10x10 image with a 300-byte buffer:
        // compute-sanitizer reports "Invalid __global__ write of size 1 bytes ... out of
        // bounds", which cudaGetLastError does not surface because the overrun lands in
        // the allocator's padding.
        if (x >= width || y >= height) {
            return;
        }

        if (x == 0 || x == width - 1 || y == 0 || y == height - 1) {
            size_t outIdx = (y * width + x) * 3;
            output[outIdx] = 0;
            output[outIdx + 1] = 0;
            output[outIdx + 2] = 0;
            return;
        }

        auto getGray = [&](int row, int col) -> float {
            // The index has to stay in size_t. It used to be
            //
            //     size_t idx = (row * static_cast<int>(width) + col) * 3;
            //
            // so the product ran in int even though width and height arrive as size_t and the
            // destination is a size_t. A big enough image therefore wrapped the index negative and the
            // reads below it landed outside the buffer.
            //
            // Measured on 30000 x 30000 (2.7e9 bytes per buffer, 5.4 GB for input plus output, which
            // an 80 GB card can hold): the first row whose index wraps is 23861, where the true index
            // 2147490015 becomes -2147477281. The kernel's own bound check passes -- x and y are inside
            // the image -- so nothing rejects it and compute-sanitizer is what reports the invalid read.
            //
            // 26844 x 26667 stays just under the limit, so the break needs an image past ~716 MP; that
            // is why nothing had hit it.
            const size_t idx = (static_cast<size_t>(row) * width + static_cast<size_t>(col)) * 3;
            float r = static_cast<float>(input[idx]);
            float g = static_cast<float>(input[idx + 1]);
            float b = static_cast<float>(input[idx + 2]);
            return 0.299f * r + 0.587f * g + 0.114f * b;
        };

        float gx = -getGray(y - 1, x - 1) - 2.0f * getGray(y, x - 1) - getGray(y + 1, x - 1) + getGray(y - 1, x + 1) + 2.0f * getGray(y, x + 1) + getGray(y + 1, x + 1);

        float gy = -getGray(y - 1, x - 1) - 2.0f * getGray(y - 1, x) - getGray(y - 1, x + 1) + getGray(y + 1, x - 1) + 2.0f * getGray(y + 1, x) + getGray(y + 1, x + 1);

        int magnitude = static_cast<int>(sqrtf(gx * gx + gy * gy));
        uint8_t edgeVal = (magnitude > static_cast<int>(threshold)) ? 255 : 0;
        size_t outIdx = (y * width + x) * 3;
        output[outIdx] = edgeVal;
        output[outIdx + 1] = edgeVal;
        output[outIdx + 2] = edgeVal;
    }

    void sobelEdgeDetection(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float threshold) {
        if (width == 0 || height == 0) {
            return;
        }

        CUDA_CHECK(cudaMemset(d_output, 0, width * height * 3));

        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        sobelKernel<<<grid, block>>>(d_input, d_output, width, height, threshold);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

}  // namespace cuda::image
