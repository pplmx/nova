#include "cuda/device/device_utils.h"
#include "cuda/algo/kernel_launcher.h"
#include "cuda/image/brightness.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::image {

    __global__ __launch_bounds__(256, 2) void brightnessContrastKernel(
        const uint8_t* input, uint8_t* output, size_t width, size_t height, float contrast_factor, float brightness_offset) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }

        const size_t idx = pixel * 3;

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
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("adjustBrightnessContrast: input and output pointers must not be null for a non-empty image");
        }
        if (width > std::numeric_limits<size_t>::max() / height) {
            throw std::invalid_argument("adjustBrightnessContrast: image dimensions overflow");
        }
        const size_t pixel_count = width * height;
        if (pixel_count > std::numeric_limits<size_t>::max() / 3) {
            throw std::invalid_argument("adjustBrightnessContrast: image byte count overflows");
        }
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(pixel_count, block.x);

        brightnessContrastKernel<<<grid, block>>>(d_input, d_output, width, height, contrast_factor, brightness_offset);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

}  // namespace cuda::image
