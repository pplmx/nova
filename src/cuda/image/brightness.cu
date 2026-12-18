#include "cuda/device/device_utils.h"
#include "cuda/image/brightness.h"

namespace cuda::image {

    __global__ __launch_bounds__(256, 2) void brightnessContrastKernel(
        const uint8_t* input, uint8_t* output, size_t width, size_t height, float contrast_factor, float brightness_offset) {
        size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        size_t y = blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height) {
            return;
        }

        const size_t idx = (y * width + x) * 3;

        for (int c = 0; c < 3; ++c) {
            float value = static_cast<float>(input[idx + c]);
            value = contrast_factor * value + brightness_offset;
            value = fminf(255.0f, fmaxf(0.0f, value));
            output[idx + c] = static_cast<uint8_t>(value);
        }
    }

    void adjustBrightnessContrast(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float contrast_factor, float brightness_offset) {
        // Zero extent is a no-op; a zero-sized grid would be rejected by CUDA.
        if (width == 0 || height == 0) {
            return;
        }
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        brightnessContrastKernel<<<grid, block>>>(d_input, d_output, width, height, contrast_factor, brightness_offset);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

}  // namespace cuda::image
