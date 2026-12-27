#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "cuda/device/device_utils.h"
#include "cuda/algo/histogram.h"
#include "cuda/algo/kernel_launcher.h"

namespace cuda::algo {

    constexpr int HIST_BLOCK_SIZE = 256;
    constexpr int HIST_BINS = 256;

    namespace {

        size_t checked_histogram_samples(size_t width, size_t height, const char* function, bool per_channel) {
            if (width == 0 || height == 0) {
                return 0;
            }
            if (width > std::numeric_limits<size_t>::max() / height) {
                throw std::invalid_argument(std::string(function) + ": image dimensions overflow");
            }
            const size_t pixels = width * height;
            if (pixels > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument(std::string(function) + ": pixel count " + std::to_string(pixels) + " exceeds the uint32_t histogram bucket range");
            }
            if (per_channel) {
                return pixels;
            }
            if (pixels > std::numeric_limits<size_t>::max() / 3) {
                throw std::invalid_argument(std::string(function) + ": image byte count overflows");
            }
            const size_t samples = pixels * 3;
            if (samples > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument(std::string(function) + ": sample count " + std::to_string(samples) + " exceeds the uint32_t histogram bucket range");
            }
            return samples;
        }

    }  // namespace

    __global__ __launch_bounds__(HIST_BLOCK_SIZE, 2) void histogramKernel(const uint8_t* input, uint32_t* histogram, size_t width, size_t height) {
        __shared__ uint32_t temp[HIST_BINS];

        const size_t tid = threadIdx.x;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
        const size_t total = width * height * 3;

        if (tid < HIST_BINS) {
            temp[tid] = 0;
        }
        __syncthreads();

        for (size_t i = idx; i < total; i += stride) {
            atomicAdd(&temp[input[i]], 1);
        }
        __syncthreads();

        if (tid < HIST_BINS) {
            atomicAdd(&histogram[tid], temp[tid]);
        }
    }

    __global__ __launch_bounds__(HIST_BLOCK_SIZE, 2) void histogramPerChannelKernel(
        const uint8_t* input, uint32_t* histogram_r, uint32_t* histogram_g, uint32_t* histogram_b, size_t width, size_t height) {
        __shared__ uint32_t temp_r[HIST_BINS];
        __shared__ uint32_t temp_g[HIST_BINS];
        __shared__ uint32_t temp_b[HIST_BINS];

        const size_t tid = threadIdx.x;
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
        const size_t total = width * height;

        if (tid < HIST_BINS) {
            temp_r[tid] = 0;
            temp_g[tid] = 0;
            temp_b[tid] = 0;
        }
        __syncthreads();

        for (size_t i = idx; i < total; i += stride) {
            size_t base = i * 3;
            atomicAdd(&temp_r[input[base]], 1);
            atomicAdd(&temp_g[input[base + 1]], 1);
            atomicAdd(&temp_b[input[base + 2]], 1);
        }
        __syncthreads();

        if (tid < HIST_BINS) {
            atomicAdd(&histogram_r[tid], temp_r[tid]);
            atomicAdd(&histogram_g[tid], temp_g[tid]);
            atomicAdd(&histogram_b[tid], temp_b[tid]);
        }
    }

    void computeHistogram(const uint8_t* d_input, uint32_t* d_histogram, size_t width, size_t height, int bins) {
        // The kernel indexes HIST_BINS buckets directly by uint8_t pixel value, so
        // only HIST_BINS buckets are supported and all of them must be cleared.
        if (bins != HIST_BINS) {
            throw std::invalid_argument("computeHistogram: the kernel produces exactly " + std::to_string(HIST_BINS) + " buckets (one per uint8_t value); requested "
                                        + std::to_string(bins));
        }
        if (d_histogram == nullptr) {
            throw std::invalid_argument("computeHistogram: d_histogram must not be null");
        }
        const size_t total = checked_histogram_samples(width, height, "computeHistogram", false);
        CUDA_CHECK(cudaMemset(d_histogram, 0, HIST_BINS * sizeof(uint32_t)));
        if (total == 0) {
            return;
        }
        if (d_input == nullptr) {
            throw std::invalid_argument("computeHistogram: d_input must not be null for a non-empty image");
        }

        int block = HIST_BLOCK_SIZE;
        int grid = 256;

        histogramKernel<<<grid, block>>>(d_input, d_histogram, width, height);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void computeHistogramPerChannel(const uint8_t* d_input, uint32_t* d_histogram_r, uint32_t* d_histogram_g, uint32_t* d_histogram_b, size_t width, size_t height) {
        if (d_histogram_r == nullptr || d_histogram_g == nullptr || d_histogram_b == nullptr) {
            throw std::invalid_argument("computeHistogramPerChannel: histogram output pointers must not be null");
        }
        const size_t pixels = checked_histogram_samples(width, height, "computeHistogramPerChannel", true);
        CUDA_CHECK(cudaMemset(d_histogram_r, 0, HIST_BINS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_histogram_g, 0, HIST_BINS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_histogram_b, 0, HIST_BINS * sizeof(uint32_t)));
        if (pixels == 0) {
            return;
        }
        if (d_input == nullptr) {
            throw std::invalid_argument("computeHistogramPerChannel: d_input must not be null for a non-empty image");
        }

        int block = HIST_BLOCK_SIZE;
        int grid = 256;

        histogramPerChannelKernel<<<grid, block>>>(d_input, d_histogram_r, d_histogram_g, d_histogram_b, width, height);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    __global__ __launch_bounds__(256, 2) void histogramEqualizeKernel(const uint8_t* input, uint8_t* output, const uint32_t* histogram, size_t width, size_t height, float scale) {
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total = width * height * 3;

        if (idx >= total) {
            return;
        }

        uint32_t cdf = 0;
        uint8_t val = input[idx];

        for (int i = 0; i <= val; ++i) {
            cdf += histogram[i];
        }

        output[idx] = static_cast<uint8_t>(min(255.0f, cdf * scale));
    }

    void equalizeHistogram(const uint8_t* d_input, uint8_t* d_output, const uint32_t* d_histogram, size_t width, size_t height) {
        // Empty images are a no-op: total is 0 (zero grid) and scale would divide by 0.
        if (width == 0 || height == 0) {
            return;
        }
        if (d_input == nullptr || d_output == nullptr || d_histogram == nullptr) {
            throw std::invalid_argument("equalizeHistogram: input, output and histogram pointers must not be null");
        }

        const size_t total = checked_histogram_samples(width, height, "equalizeHistogram", false);
        int block = 256;
        const int grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(total, static_cast<size_t>(block)).x);
        const float scale = 255.0f / static_cast<float>(total);

        histogramEqualizeKernel<<<grid, block>>>(d_input, d_output, d_histogram, width, height, scale);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

}  // namespace cuda::algo
