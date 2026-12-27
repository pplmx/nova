#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda/algo/conv2d.h"
#include "cuda/algo/kernel_launcher.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

namespace {

    template <typename T>
    __global__ __launch_bounds__(256, 2) void convolve2DKernel(const T* input, T* output, const T* kernel, size_t width, size_t height, int kernel_size, int half) {
        const size_t pixel = blockIdx.x * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;

        T sum = 0;

        for (int ky = -half; ky <= half; ++ky) {
            for (int kx = -half; kx <= half; ++kx) {
                const long long sx = static_cast<long long>(x) + kx;
                const long long sy = static_cast<long long>(y) + ky;
                const size_t nx = sx < 0 ? 0 : (static_cast<size_t>(sx) >= width ? width - 1 : static_cast<size_t>(sx));
                const size_t ny = sy < 0 ? 0 : (static_cast<size_t>(sy) >= height ? height - 1 : static_cast<size_t>(sy));

                const int kidx = (ky + half) * kernel_size + (kx + half);
                sum += input[ny * width + nx] * kernel[kidx];
            }
        }

        output[y * width + x] = sum;
    }

}  // namespace

namespace cuda::algo {

    namespace {

        /// Rejects non-positive and even kernel sizes: a size*size buffer cannot hold the
        /// (2*half+1)^2 entries walked for an even size.
        void require_odd_kernel_size(int size, const char* what) {
            if (size <= 0 || size % 2 == 0) {
                throw std::invalid_argument(std::string(what) + ": kernel size must be odd and positive, got " + std::to_string(size));
            }
        }

        size_t checked_kernel_elements(int size, const char* what) {
            require_odd_kernel_size(size, what);
            const size_t elements = static_cast<size_t>(size) * static_cast<size_t>(size);
            if (elements > static_cast<size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument(std::string(what) + ": kernel size " + std::to_string(size) + " squared exceeds the supported int indexing range");
            }
            return elements;
        }

        size_t checked_image_elements(size_t width, size_t height, const char* what) {
            const size_t max_dimension = static_cast<size_t>(std::numeric_limits<int>::max());
            if (width > max_dimension || height > max_dimension) {
                throw std::invalid_argument(std::string(what) + ": image dimensions " + std::to_string(width) + "x" + std::to_string(height) + " exceed the supported int range");
            }
            if (width != 0 && height > std::numeric_limits<size_t>::max() / width) {
                throw std::invalid_argument(std::string(what) + ": image dimensions " + std::to_string(width) + "x" + std::to_string(height) + " overflow element count");
            }
            return width * height;
        }

    }  // namespace

    void convolve2D(const memory::Buffer<float>& input, memory::Buffer<float>& output, const memory::Buffer<float>& kernel, size_t width, size_t height, int kernel_size) {
        const size_t kernel_elements = checked_kernel_elements(kernel_size, "convolve2D");
        if (width == 0 || height == 0) {
            return;
        }
        const size_t image_elements = checked_image_elements(width, height, "convolve2D");
        if (input.size() < image_elements || output.size() < image_elements) {
            throw std::invalid_argument("convolve2D: input and output must each hold at least " + std::to_string(image_elements) + " elements for " + std::to_string(width) + "x"
                                        + std::to_string(height) + " image");
        }
        if (kernel.size() < kernel_elements) {
            throw std::invalid_argument("convolve2D: kernel must hold at least " + std::to_string(kernel_elements) + " elements for kernel size " + std::to_string(kernel_size));
        }
        const int half = kernel_size / 2;

        detail::KernelLauncher launcher;
        launcher.block({256, 1, 1});
        launcher.grid(detail::calc_grid_1d_checked(image_elements, 256));

        launcher.launch(convolve2DKernel<float>, input.data(), output.data(), kernel.data(), width, height, kernel_size, half);

        launcher.synchronize();
    }

    void createGaussianKernel(memory::Buffer<float>& kernel, int size, float sigma) {
        const size_t elements = checked_kernel_elements(size, "createGaussianKernel");
        // Non-positive sigma divides by zero, yielding NaN weights.
        if (!(sigma > 0.0f)) {
            throw std::invalid_argument("createGaussianKernel: sigma must be positive, got " + std::to_string(sigma));
        }
        kernel = memory::Buffer<float>(elements);

        const int half = size / 2;
        const double sigma_value = static_cast<double>(sigma);
        const double denominator = 2.0 * sigma_value * sigma_value;
        double sum = 0.0;

        // Compute the exponent in double precision so tiny positive sigma values do
        // not underflow sigma * sigma to zero in float and produce NaN weights.
        std::vector<double> kernel_values(elements);
        for (int y = -half; y <= half; ++y) {
            for (int x = -half; x <= half; ++x) {
                const double distance = static_cast<double>(x) * static_cast<double>(x) + static_cast<double>(y) * static_cast<double>(y);
                const double value = std::exp(-distance / denominator);
                kernel_values[static_cast<size_t>(y + half) * static_cast<size_t>(size) + static_cast<size_t>(x + half)] = value;
                sum += value;
            }
        }

        std::vector<float> h_kernel(elements);
        for (size_t i = 0; i < elements; ++i) {
            h_kernel[i] = static_cast<float>(kernel_values[i] / sum);
        }
        kernel.copy_from(h_kernel.data(), elements);
    }

    void createBoxKernel(memory::Buffer<float>& kernel, int size) {
        const size_t elements = checked_kernel_elements(size, "createBoxKernel");
        kernel = memory::Buffer<float>(elements);

        std::vector<float> h_kernel(elements, 1.0f / static_cast<float>(elements));
        kernel.copy_from(h_kernel.data(), elements);
    }

    void createSobelKernelX(memory::Buffer<float>& kernel) {
        kernel = memory::Buffer<float>(9);
        float h_kernel[] = {-1.0f, 0.0f, 1.0f, -2.0f, 0.0f, 2.0f, -1.0f, 0.0f, 1.0f};
        kernel.copy_from(h_kernel, 9);
    }

    void createSobelKernelY(memory::Buffer<float>& kernel) {
        kernel = memory::Buffer<float>(9);
        float h_kernel[] = {-1.0f, -2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 1.0f};
        kernel.copy_from(h_kernel, 9);
    }

}  // namespace cuda::algo
