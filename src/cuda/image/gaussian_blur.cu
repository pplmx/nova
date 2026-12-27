#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda/algo/kernel_launcher.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/image/gaussian_blur.h"

namespace {

    __global__ __launch_bounds__(256,
                                 2) void gaussianBlurHorizontal(const uint8_t* input, float* temp, size_t width, size_t height, const float* kernel, int kernel_size, int half) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;

        for (int c = 0; c < 3; ++c) {
            float sum = 0.0f;
            float weight_sum = 0.0f;
            const long long max_x = static_cast<long long>(width) - 1;

            for (int k = -half; k <= half; ++k) {
                long long sx = static_cast<long long>(x) + k;
                sx = sx < 0 ? 0 : (sx > max_x ? max_x : sx);
                float weight = kernel[k + half];
                sum += static_cast<float>(input[(y * width + static_cast<size_t>(sx)) * 3 + c]) * weight;
                weight_sum += weight;
            }

            temp[(y * width + x) * 3 + c] = sum / weight_sum;
        }
    }

    __global__ __launch_bounds__(256,
                                 2) void gaussianBlurVertical(const float* temp, uint8_t* output, size_t width, size_t height, const float* kernel, int kernel_size, int half) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;

        for (int c = 0; c < 3; ++c) {
            float sum = 0.0f;
            float weight_sum = 0.0f;
            const long long max_y = static_cast<long long>(height) - 1;

            for (int k = -half; k <= half; ++k) {
                long long sy = static_cast<long long>(y) + k;
                sy = sy < 0 ? 0 : (sy > max_y ? max_y : sy);
                float weight = kernel[k + half];
                sum += temp[(static_cast<size_t>(sy) * width + x) * 3 + c] * weight;
                weight_sum += weight;
            }

            output[(y * width + x) * 3 + c] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, sum / weight_sum)));
        }
    }

}  // namespace

namespace cuda::image {

    void gaussianBlur(const memory::Buffer<uint8_t>& input, memory::Buffer<uint8_t>& output, size_t width, size_t height, float sigma, int kernel_size) {
        // sigma <= 0 divides by zero (NaN weights); kernel_size must be odd and positive
        // so the kernel has a centered window.
        if (width == 0 || height == 0) {
            return;
        }
        if (!std::isfinite(sigma) || !(sigma > 0.0f)) {
            throw std::invalid_argument("gaussianBlur: sigma must be finite and positive, got " + std::to_string(sigma));
        }
        if (kernel_size <= 0 || kernel_size % 2 == 0) {
            throw std::invalid_argument("gaussianBlur: kernel size must be odd and positive, got " + std::to_string(kernel_size));
        }
        constexpr size_t kChannelCount = 3;
        if (width > static_cast<size_t>(std::numeric_limits<int>::max()) || height > static_cast<size_t>(std::numeric_limits<int>::max())
            || width > std::numeric_limits<size_t>::max() / height) {
            throw std::invalid_argument("gaussianBlur: image dimensions are too large");
        }
        const size_t pixel_count = width * height;
        if (pixel_count > std::numeric_limits<size_t>::max() / kChannelCount) {
            throw std::invalid_argument("gaussianBlur: image element count overflows size_t");
        }
        const size_t element_count = pixel_count * kChannelCount;
        if (input.size() < element_count || output.size() < element_count) {
            throw std::invalid_argument("gaussianBlur: input and output buffers must hold width * height * 3 = " + std::to_string(element_count) + " bytes");
        }
        const int half = kernel_size / 2;

        std::vector<float> h_kernel(kernel_size);
        const double sigma_value = static_cast<double>(sigma);
        const double denominator = 2.0 * sigma_value * sigma_value;
        double sum = 0.0;
        for (int i = 0; i < kernel_size; ++i) {
            const double x = static_cast<double>(i - half);
            const double weight = std::exp(-(x * x) / denominator);
            h_kernel[i] = static_cast<float>(weight);
            sum += weight;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            throw std::invalid_argument("gaussianBlur: sigma produces an invalid Gaussian kernel");
        }
        for (int i = 0; i < kernel_size; ++i) {
            h_kernel[i] = static_cast<float>(static_cast<double>(h_kernel[i]) / sum);
        }

        memory::Buffer<float> d_kernel(kernel_size);
        d_kernel.copy_from(h_kernel.data(), kernel_size);

        memory::Buffer<float> d_temp(element_count);

        detail::KernelLauncher launcher;
        launcher.block({256, 1, 1});
        launcher.grid(detail::calc_grid_1d_checked(pixel_count, 256));

        launcher.launch(gaussianBlurHorizontal, input.data(), d_temp.data(), width, height, d_kernel.data(), kernel_size, static_cast<int>(half));

        launcher.launch(gaussianBlurVertical, d_temp.data(), output.data(), width, height, d_kernel.data(), kernel_size, static_cast<int>(half));

        launcher.synchronize();
    }

}  // namespace cuda::image
