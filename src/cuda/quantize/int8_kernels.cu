#include <cuda/quantize/int8_kernels.hpp>
#include "cuda/device/error.h"
#include "cuda/memory/unique_ptr.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace nova {
    namespace quantize {
        namespace cuda {

            namespace detail {

                template <bool SYMMETRIC>
                __global__ void quantize_f32_to_int8_kernel(const float* __restrict__ src, int8_t* __restrict__ dst, size_t n, float scale, float zero_point) {
                    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                    if (idx >= n) {
                        return;
                    }

                    float val = src[idx];
                    int32_t quantized;

                    if (SYMMETRIC) {
                        quantized = static_cast<int32_t>(__float2int_rn(val / scale));
                    } else {
                        quantized = static_cast<int32_t>(__float2int_rn((val - zero_point) / scale));
                    }

                    quantized = max(-127, min(127, quantized));
                    dst[idx] = static_cast<int8_t>(quantized);
                }

                template <bool SYMMETRIC>
                __global__ void dequantize_int8_to_f32_kernel(const int8_t* __restrict__ src, float* __restrict__ dst, size_t n, float scale, float zero_point) {
                    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                    if (idx >= n) {
                        return;
                    }

                    int8_t val = src[idx];
                    float dequantized;

                    if (SYMMETRIC) {
                        dequantized = static_cast<float>(val) * scale;
                    } else {
                        // Inverse of q = round((v - zero_point) / scale): v = q * scale + zero_point.
                        dequantized = static_cast<float>(val) * scale + zero_point;
                    }

                    dst[idx] = dequantized;
                }

                __global__ void build_histogram_kernel(const float* __restrict__ data, uint32_t* __restrict__ histogram, size_t n, float min_val, float max_val, int num_bins) {
                    // Dynamic shared memory sized to num_bins at launch.
                    extern __shared__ uint32_t smem[];

                    const int tid = static_cast<int>(threadIdx.x);
                    const int step = static_cast<int>(blockDim.x);
                    for (int i = tid; i < num_bins; i += step) {
                        smem[i] = 0;
                    }
                    __syncthreads();

                    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                    if (idx < n) {
                        float val = data[idx];
                        float range = max_val - min_val;
                        if (range > 1e-6f) {
                            int bin = static_cast<int>((val - min_val) / range * (num_bins - 1));
                            bin = max(0, min(num_bins - 1, bin));
                            atomicAdd(&smem[bin], 1u);
                        }
                    }

                    __syncthreads();

                    for (int i = tid; i < num_bins; i += step) {
                        atomicAdd(&histogram[i], smem[i]);
                    }
                }

                __global__ void compute_minmax_kernel(const float* __restrict__ data, size_t n, float* __restrict__ block_mins, float* __restrict__ block_maxs) {
                    __shared__ float smin[256];
                    __shared__ float smax[256];

                    size_t tid = threadIdx.x;
                    size_t idx = blockIdx.x * blockDim.x + tid;
                    size_t block_id = blockIdx.x;

                    float local_min = FLT_MAX;
                    float local_max = -FLT_MAX;

                    for (size_t i = idx; i < n; i += gridDim.x * blockDim.x) {
                        float val = data[i];
                        local_min = fminf(local_min, val);
                        local_max = fmaxf(local_max, val);
                    }

                    smin[tid] = local_min;
                    smax[tid] = local_max;
                    __syncthreads();

                    for (size_t s = blockDim.x / 2; s > 0; s /= 2) {
                        if (tid < s && idx + s < n) {
                            smin[tid] = fminf(smin[tid], smin[tid + s]);
                            smax[tid] = fmaxf(smax[tid], smax[tid + s]);
                        }
                        __syncthreads();
                    }

                    if (tid == 0) {
                        block_mins[block_id] = smin[0];
                        block_maxs[block_id] = smax[0];
                    }
                }

                /// Calibrated quantization: maps [min_val, max_val] onto the int8 span.
                __global__ void quantize_with_scale_from_histogram_kernel(const float* __restrict__ src, int8_t* __restrict__ dst, size_t n, float min_val, float max_val) {
                    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
                    if (idx >= n) {
                        return;
                    }

                    float range = max_val - min_val;
                    if (range < 1e-6f) {
                        dst[idx] = 0;
                        return;
                    }

                    float scale = range / 254.0f;
                    float val = src[idx];
                    int32_t quantized = static_cast<int32_t>(__float2int_rn((val - min_val) / scale - 127.0f));
                    quantized = max(-127, min(127, quantized));

                    dst[idx] = static_cast<int8_t>(quantized);
                }

            }  // namespace detail

            void quantize_f32_to_int8(const float* src, int8_t* dst, size_t n, QuantizationParams params, cudaStream_t stream) {
                // Empty input: skip the rejected zero-sized grid launch.
                if (n == 0) {
                    return;
                }

                constexpr size_t block_size = 256;
                size_t grid_size = (n + block_size - 1) / block_size;

                if (params.symmetric) {
                    detail::quantize_f32_to_int8_kernel<true><<<grid_size, block_size, 0, stream>>>(src, dst, n, params.scale, params.zero_point);
                } else {
                    detail::quantize_f32_to_int8_kernel<false><<<grid_size, block_size, 0, stream>>>(src, dst, n, params.scale, params.zero_point);
                }

                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) {
                    fprintf(stderr, "CUDA error in quantize_f32_to_int8: %s\n", cudaGetErrorString(err));
                }
            }

            void dequantize_int8_to_f32(const int8_t* src, float* dst, size_t n, QuantizationParams params, cudaStream_t stream) {
                // Empty input: skip the rejected zero-sized grid launch.
                if (n == 0) {
                    return;
                }

                constexpr size_t block_size = 256;
                size_t grid_size = (n + block_size - 1) / block_size;

                if (params.symmetric) {
                    detail::dequantize_int8_to_f32_kernel<true><<<grid_size, block_size, 0, stream>>>(src, dst, n, params.scale, params.zero_point);
                } else {
                    detail::dequantize_int8_to_f32_kernel<false><<<grid_size, block_size, 0, stream>>>(src, dst, n, params.scale, params.zero_point);
                }

                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) {
                    fprintf(stderr, "CUDA error in dequantize_int8_to_f32: %s\n", cudaGetErrorString(err));
                }
            }

            void quantize_f32_to_int8_async(const float* src, int8_t* dst, size_t n, QuantizationParams params, cudaStream_t stream) {
                quantize_f32_to_int8(src, dst, n, params, stream);
            }

            void dequantize_int8_to_f32_async(const int8_t* src, float* dst, size_t n, QuantizationParams params, cudaStream_t stream) {
                dequantize_int8_to_f32(src, dst, n, params, stream);
            }

            void quantize_f32_to_int8_with_calibration(const float* src, int8_t* dst, size_t n, float min_val, float max_val, cudaStream_t stream) {
                // Empty input: skip the rejected zero-sized grid launch.
                if (n == 0) {
                    return;
                }

                constexpr size_t block_size = 256;
                size_t grid_size = (n + block_size - 1) / block_size;

                detail::quantize_with_scale_from_histogram_kernel<<<grid_size, block_size, 0, stream>>>(src, dst, n, min_val, max_val);

                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) {
                    fprintf(stderr, "CUDA error in quantize_f32_to_int8_with_calibration: %s\n", cudaGetErrorString(err));
                }
            }

            void build_histogram(const float* data, uint32_t* histogram, size_t n, float min_val, float max_val, int num_bins, cudaStream_t stream) {
                // Reject zero bins; an empty sample set has no histogram.
                if (n == 0) {
                    return;
                }
                if (num_bins <= 0) {
                    throw ::std::invalid_argument("build_histogram: num_bins must be positive, got " + ::std::to_string(num_bins));
                }

                bool data_needs_copy = true;
                cudaPointerAttributes attr {};
                if (cudaPointerGetAttributes(&attr, data) == cudaSuccess) {
                    data_needs_copy = (attr.type != cudaMemoryTypeDevice);
                } else {
                    // A failed attribute query leaves a sticky CUDA error; clear it.
                    (void)cudaGetLastError();
                }

                const float* d_data = data;
                // Owned by unique_ptr so throwing calls release it.
                ::cuda::memory::unique_ptr<float> d_data_owned(data_needs_copy ? n : 0);
                if (data_needs_copy) {
                    CUDA_CHECK(cudaMemcpyAsync(d_data_owned.get(), data, n * sizeof(float), cudaMemcpyHostToDevice, stream));
                    d_data = d_data_owned.get();
                }

                CUDA_CHECK(cudaMemsetAsync(histogram, 0, num_bins * sizeof(uint32_t), stream));

                constexpr size_t block_size = 256;
                size_t grid_size = (n + block_size - 1) / block_size;

                // Dynamic shared memory holds all bins (num_bins * 4 bytes); reject sizes above
                // the default 48 KiB per-block limit.
                const size_t shared_bytes = static_cast<size_t>(num_bins) * sizeof(uint32_t);
                constexpr size_t kMaxDynamicShared = 48u * 1024u;
                if (shared_bytes > kMaxDynamicShared) {
                    throw ::std::invalid_argument(
                        "build_histogram: num_bins=" + ::std::to_string(num_bins) + " needs " + ::std::to_string(shared_bytes)
                        + " bytes of dynamic shared memory, above the " + ::std::to_string(kMaxDynamicShared)
                        + "-byte per-block limit; reduce num_bins (a histogram with more bins than samples carries no extra "
                          "information)");
                }
                detail::build_histogram_kernel<<<grid_size, block_size, shared_bytes, stream>>>(d_data, histogram, n, min_val, max_val, num_bins);
                CUDA_CHECK(cudaGetLastError());

                if (stream == nullptr) {
                    CUDA_CHECK(cudaDeviceSynchronize());
                } else {
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }

            void compute_minmax(const float* data, size_t n, float* min_val, float* max_val, cudaStream_t stream) {
                auto is_device = [](const void* ptr) -> bool {
                    cudaPointerAttributes attr {};
                    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
                        (void)cudaGetLastError();
                        return false;
                    }
                    return attr.type == cudaMemoryTypeDevice;
                };

                constexpr size_t block_size = 256;
                size_t grid_size = std::min<size_t>((n + block_size - 1) / block_size, 256);

                if (grid_size == 0) {
                    const bool min_is_device = is_device(min_val);
                    const bool max_is_device = is_device(max_val);
                    const float zero = 0.0f;
                    if (min_is_device) {
                        CUDA_CHECK(cudaMemcpy(min_val, &zero, sizeof(float), cudaMemcpyHostToDevice));
                    } else {
                        *min_val = zero;
                    }
                    if (max_is_device) {
                        CUDA_CHECK(cudaMemcpy(max_val, &zero, sizeof(float), cudaMemcpyHostToDevice));
                    } else {
                        *max_val = zero;
                    }
                    return;
                }

                const bool data_is_device = is_device(data);
                const float* d_data = data;
                // Owned by unique_ptr so throwing calls release them.
                ::cuda::memory::unique_ptr<float> d_data_owned(data_is_device ? 0 : n);
                if (!data_is_device) {
                    CUDA_CHECK(cudaMemcpyAsync(d_data_owned.get(), data, n * sizeof(float), cudaMemcpyHostToDevice, stream));
                    d_data = d_data_owned.get();
                }

                ::cuda::memory::unique_ptr<float> d_block_mins_owned(grid_size);
                ::cuda::memory::unique_ptr<float> d_block_maxs_owned(grid_size);
                float* d_block_mins = d_block_mins_owned.get();
                float* d_block_maxs = d_block_maxs_owned.get();

                detail::compute_minmax_kernel<<<grid_size, block_size, 0, stream>>>(d_data, n, d_block_mins, d_block_maxs);
                CUDA_CHECK(cudaGetLastError());

                // Synchronize the caller's stream before reading partials or releasing
                // scratch buffers that were written asynchronously. Use explicit stream 0
                // so the default legacy stream path is checked consistently.
                CUDA_CHECK(cudaStreamSynchronize(stream == nullptr ? cudaStream_t {0} : stream));

                std::vector<float> h_block_mins(grid_size);
                std::vector<float> h_block_maxs(grid_size);
                CUDA_CHECK(cudaMemcpy(h_block_mins.data(), d_block_mins, grid_size * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_block_maxs.data(), d_block_maxs, grid_size * sizeof(float), cudaMemcpyDeviceToHost));

                float local_min = FLT_MAX;
                float local_max = -FLT_MAX;
                for (size_t i = 0; i < grid_size; ++i) {
                    local_min = std::fmin(local_min, h_block_mins[i]);
                    local_max = std::fmax(local_max, h_block_maxs[i]);
                }

                // min_val/max_val may be either device pointers (write via H2D copy) or
                // ordinary host pointers (write directly); decide each pointer separately.
                const bool min_is_device = is_device(min_val);
                const bool max_is_device = is_device(max_val);
                if (min_is_device) {
                    CUDA_CHECK(cudaMemcpy(min_val, &local_min, sizeof(float), cudaMemcpyHostToDevice));
                } else {
                    *min_val = local_min;
                }
                if (max_is_device) {
                    CUDA_CHECK(cudaMemcpy(max_val, &local_max, sizeof(float), cudaMemcpyHostToDevice));
                } else {
                    *max_val = local_max;
                }
            }

        }  // namespace cuda
    }  // namespace quantize
}  // namespace nova
