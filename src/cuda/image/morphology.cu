#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "cuda/device/device_utils.h"
#include "cuda/algo/kernel_launcher.h"
#include <cuda/memory/unique_ptr.h>
#include "cuda/image/morphology.h"

namespace cuda::image {

    namespace {
        size_t checked_rgb_bytes(size_t width, size_t height, const char* fn) {
            if (width > std::numeric_limits<size_t>::max() / height) {
                throw std::invalid_argument(std::string(fn) + ": image dimensions overflow");
            }
            const size_t pixels = width * height;
            if (pixels > std::numeric_limits<size_t>::max() / 3) {
                throw std::invalid_argument(std::string(fn) + ": image byte count overflows");
            }
            return pixels * 3;
        }
    }  // namespace

    __global__ __launch_bounds__(256, 2) void sharpenKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, float strength) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;

        if (x < 1 || y < 1 || x >= width - 1 || y >= height - 1) {
            return;
        }

        // Unsharp mask per channel using the standard 4-neighbour Laplacian,
        // whose weights sum to zero so uniform regions are unchanged.
        for (int c = 0; c < 3; ++c) {
            const size_t idx = pixel * 3 + c;

            float neighbours = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx != 0 && dy != 0) {
                        continue;  // diagonals are not part of the 4-neighbour operator
                    }
                    if (dx == 0 && dy == 0) {
                        continue;  // the centre is handled below with its -4 weight
                    }
                    const size_t nx = static_cast<size_t>(static_cast<long long>(x) + dx);
                    const size_t ny = static_cast<size_t>(static_cast<long long>(y) + dy);
                    neighbours += static_cast<float>(input[(ny * width + nx) * 3 + c]);
                }
            }

            const float center = static_cast<float>(input[idx]);
            const float laplacian = neighbours - 4.0f * center;

            // Subtracting the Laplacian sharpens; strength scales the effect, and 0 gives
            // the identity.
            float val = center - strength * laplacian;
            val = max(0.0f, min(255.0f, val));
            output[idx] = static_cast<uint8_t>(val);
        }
    }

    void sharpenImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float strength) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("sharpenImage: input and output pointers must not be null for a non-empty image");
        }
        const size_t bytes = checked_rgb_bytes(width, height, "sharpenImage");
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(bytes / 3, block.x);
        // sharpenKernel skips the border, so copy the input first to keep edges unchanged.
        CUDA_CHECK(cudaMemcpy(d_output, d_input, bytes, cudaMemcpyDeviceToDevice));

        sharpenKernel<<<grid, block>>>(d_input, d_output, width, height, strength);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void thresholdKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, uint8_t threshold) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total = width * height * 3;

        if (idx < total) {
            output[idx] = (input[idx] > threshold) ? 255 : 0;
        }
    }

    void applyThreshold(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, uint8_t threshold) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("applyThreshold: input and output pointers must not be null for a non-empty image");
        }
        const size_t total = checked_rgb_bytes(width, height, "applyThreshold");
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(total, block.x);

        thresholdKernel<<<grid, block>>>(d_input, d_output, width, height, threshold);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void erodeKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, int half) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;
        const long long max_x = static_cast<long long>(width) - 1;
        const long long max_y = static_cast<long long>(height) - 1;

        uint8_t minVal[3] = {255, 255, 255};

        for (int dy = -half; dy <= half; ++dy) {
            for (int dx = -half; dx <= half; ++dx) {
                long long nx = static_cast<long long>(x) + dx;
                nx = nx < 0 ? 0 : (nx > max_x ? max_x : nx);
                long long ny = static_cast<long long>(y) + dy;
                ny = ny < 0 ? 0 : (ny > max_y ? max_y : ny);
                const size_t idx = (static_cast<size_t>(ny) * width + static_cast<size_t>(nx)) * 3;

                for (int c = 0; c < 3; ++c) {
                    minVal[c] = min(minVal[c], input[idx + c]);
                }
            }
        }

        const size_t outIdx = pixel * 3;
        for (int c = 0; c < 3; ++c) {
            output[outIdx + c] = minVal[c];
        }
    }

    namespace {

        /// A morphology window must be an odd positive length.
        void require_odd_positive_kernel(int kernel_size, const char* fn) {
            if (kernel_size <= 0 || (kernel_size % 2) == 0) {
                throw std::invalid_argument(std::string(fn) + ": kernel size must be odd and positive, got " + std::to_string(kernel_size));
            }
        }

    }  // namespace

    void erodeImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("erodeImage: input and output pointers must not be null for a non-empty image");
        }
        require_odd_positive_kernel(kernel_size, "erodeImage");
        const size_t bytes = checked_rgb_bytes(width, height, "erodeImage");
        int half = kernel_size / 2;
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(bytes / 3, block.x);

        erodeKernel<<<grid, block>>>(d_input, d_output, width, height, half);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void dilateKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, int half) {
        const size_t pixel = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (pixel >= width * height) {
            return;
        }
        const size_t x = pixel % width;
        const size_t y = pixel / width;
        const long long max_x = static_cast<long long>(width) - 1;
        const long long max_y = static_cast<long long>(height) - 1;

        uint8_t maxVal[3] = {0, 0, 0};

        for (int dy = -half; dy <= half; ++dy) {
            for (int dx = -half; dx <= half; ++dx) {
                long long nx = static_cast<long long>(x) + dx;
                nx = nx < 0 ? 0 : (nx > max_x ? max_x : nx);
                long long ny = static_cast<long long>(y) + dy;
                ny = ny < 0 ? 0 : (ny > max_y ? max_y : ny);
                const size_t idx = (static_cast<size_t>(ny) * width + static_cast<size_t>(nx)) * 3;

                for (int c = 0; c < 3; ++c) {
                    maxVal[c] = max(maxVal[c], input[idx + c]);
                }
            }
        }

        const size_t outIdx = pixel * 3;
        for (int c = 0; c < 3; ++c) {
            output[outIdx + c] = maxVal[c];
        }
    }

    void dilateImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("dilateImage: input and output pointers must not be null for a non-empty image");
        }
        require_odd_positive_kernel(kernel_size, "dilateImage");
        const size_t bytes = checked_rgb_bytes(width, height, "dilateImage");
        int half = kernel_size / 2;
        const dim3 block(256, 1, 1);
        const dim3 grid = detail::calc_grid_1d_checked(bytes / 3, block.x);

        dilateKernel<<<grid, block>>>(d_input, d_output, width, height, half);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void openingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("openingImage: input and output pointers must not be null for a non-empty image");
        }
        require_odd_positive_kernel(kernel_size, "openingImage");
        const size_t bytes = checked_rgb_bytes(width, height, "openingImage");
        (void)detail::calc_grid_1d_checked(bytes / 3, 256);
        // RAII guard: erodeImage/dilateImage may throw, so the temp buffer must free on unwind.
        cuda::memory::unique_ptr<uint8_t> temp(bytes);
        erodeImage(d_input, temp.get(), width, height, kernel_size);
        dilateImage(temp.get(), d_output, width, height, kernel_size);
    }

    void closingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr) {
            throw std::invalid_argument("closingImage: input and output pointers must not be null for a non-empty image");
        }
        require_odd_positive_kernel(kernel_size, "closingImage");
        const size_t bytes = checked_rgb_bytes(width, height, "closingImage");
        (void)detail::calc_grid_1d_checked(bytes / 3, 256);
        // RAII guard: dilateImage/erodeImage may throw, so the temp buffer must free on unwind.
        cuda::memory::unique_ptr<uint8_t> temp(bytes);
        dilateImage(d_input, temp.get(), width, height, kernel_size);
        erodeImage(temp.get(), d_output, width, height, kernel_size);
    }

}  // namespace cuda::image
