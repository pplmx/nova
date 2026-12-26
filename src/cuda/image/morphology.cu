#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#include "cuda/device/device_utils.h"
#include <cuda/memory/unique_ptr.h>
#include "cuda/image/morphology.h"

namespace cuda::image {

    __global__ __launch_bounds__(256, 2) void sharpenKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, float strength) {
        size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        size_t y = blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height || x < 1 || y < 1 || x >= width - 1 || y >= height - 1) {
            return;
        }

        // Unsharp mask per channel using the standard 4-neighbour Laplacian,
        // whose weights sum to zero so uniform regions are unchanged.
        for (int c = 0; c < 3; ++c) {
            const size_t idx = (y * width + x) * 3 + c;

            float neighbours = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx != 0 && dy != 0) {
                        continue;  // diagonals are not part of the 4-neighbour operator
                    }
                    if (dx == 0 && dy == 0) {
                        continue;  // the centre is handled below with its -4 weight
                    }
                    neighbours += static_cast<float>(input[((y + dy) * width + (x + dx)) * 3 + c]);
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
        // sharpenKernel skips the border, so copy the input first to keep edges unchanged.
        CUDA_CHECK(cudaMemcpy(d_output, d_input, width * height * 3, cudaMemcpyDeviceToDevice));

        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        sharpenKernel<<<grid, block>>>(d_input, d_output, width, height, strength);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void thresholdKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, uint8_t threshold) {
        size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        size_t total = width * height * 3;

        if (idx < total) {
            output[idx] = (input[idx] > threshold) ? 255 : 0;
        }
    }

    void applyThreshold(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, uint8_t threshold) {
        if (width == 0 || height == 0) {
            return;
        }
        size_t total = width * height * 3;
        int block = 256;
        int grid = (total + block - 1) / block;

        thresholdKernel<<<grid, block>>>(d_input, d_output, width, height, threshold);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void erodeKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, int half) {
        size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        size_t y = blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height) {
            return;
        }

        uint8_t minVal[3] = {255, 255, 255};

        for (int dy = -half; dy <= half; ++dy) {
            for (int dx = -half; dx <= half; ++dx) {
                size_t nx = min(max((int)x + dx, 0), (int)width - 1);
                size_t ny = min(max((int)y + dy, 0), (int)height - 1);
                size_t idx = (ny * width + nx) * 3;

                for (int c = 0; c < 3; ++c) {
                    minVal[c] = min(minVal[c], input[idx + c]);
                }
            }
        }

        size_t outIdx = (y * width + x) * 3;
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
        require_odd_positive_kernel(kernel_size, "erodeImage");
        int half = kernel_size / 2;
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        erodeKernel<<<grid, block>>>(d_input, d_output, width, height, half);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void dilateKernel(const uint8_t* input, uint8_t* output, size_t width, size_t height, int half) {
        size_t x = blockIdx.x * blockDim.x + threadIdx.x;
        size_t y = blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height) {
            return;
        }

        uint8_t maxVal[3] = {0, 0, 0};

        for (int dy = -half; dy <= half; ++dy) {
            for (int dx = -half; dx <= half; ++dx) {
                size_t nx = min(max((int)x + dx, 0), (int)width - 1);
                size_t ny = min(max((int)y + dy, 0), (int)height - 1);
                size_t idx = (ny * width + nx) * 3;

                for (int c = 0; c < 3; ++c) {
                    maxVal[c] = max(maxVal[c], input[idx + c]);
                }
            }
        }

        size_t outIdx = (y * width + x) * 3;
        for (int c = 0; c < 3; ++c) {
            output[outIdx + c] = maxVal[c];
        }
    }

    void dilateImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        require_odd_positive_kernel(kernel_size, "dilateImage");
        int half = kernel_size / 2;
        dim3 block(16, 16);
        dim3 grid((width + 15) / 16, (height + 15) / 16);

        dilateKernel<<<grid, block>>>(d_input, d_output, width, height, half);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void openingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        require_odd_positive_kernel(kernel_size, "openingImage");
        // RAII guard: erodeImage/dilateImage may throw, so the temp buffer must free on unwind.
        cuda::memory::unique_ptr<uint8_t> temp(width * height * 3);
        erodeImage(d_input, temp.get(), width, height, kernel_size);
        dilateImage(temp.get(), d_output, width, height, kernel_size);
    }

    void closingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size) {
        if (width == 0 || height == 0) {
            return;
        }
        require_odd_positive_kernel(kernel_size, "closingImage");
        // RAII guard: dilateImage/erodeImage may throw, so the temp buffer must free on unwind.
        cuda::memory::unique_ptr<uint8_t> temp(width * height * 3);
        dilateImage(d_input, temp.get(), width, height, kernel_size);
        erodeImage(temp.get(), d_output, width, height, kernel_size);
    }

}  // namespace cuda::image
