#include "cuda/signal/signal_processing.h"
#include <cuda/fft/fft_types.h>

#include <cufft.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstdlib>

#include "cuda/algo/kernel_launcher.h"
#include "cuda/device/error.h"

namespace cuda::signal {

    namespace {

        size_t next_optimal_fft_size(size_t n) {
            size_t size = 1;
            while (size < n) {
                if (size > std::numeric_limits<size_t>::max() / 2) {
                    throw std::invalid_argument("fft_convolution: required FFT size overflows size_t");
                }
                size *= 2;
            }
            return size;
        }

        struct ScopedCufftPlan {
            cufftHandle handle = 0;

            ScopedCufftPlan() = default;
            ScopedCufftPlan(const ScopedCufftPlan&) = delete;
            ScopedCufftPlan& operator=(const ScopedCufftPlan&) = delete;

            ~ScopedCufftPlan() {
                if (handle != 0) {
                    (void)cufftDestroy(handle);
                }
            }
        };

        __global__ void haar_decompose_kernel(const float* input, float* approx, float* detail, size_t n) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n / 2) {
                return;
            }

            approx[idx] = (input[2 * idx] + input[2 * idx + 1]) * 0.70710678118f;
            detail[idx] = (input[2 * idx] - input[2 * idx + 1]) * 0.70710678118f;
        }

        __global__ void haar_reconstruct_kernel(const float* approx, const float* detail, float* output, size_t n) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n / 2) {
                return;
            }

            output[2 * idx] = (approx[idx] + detail[idx]) * 0.70710678118f;
            output[2 * idx + 1] = (approx[idx] - detail[idx]) * 0.70710678118f;
        }

        __global__ void fir_kernel(const float* signal, const float* coeffs, float* output, size_t signal_len, size_t num_coeffs) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= signal_len) {
                return;
            }

            // Empty filter has no taps; avoid num_coeffs - 1 underflow.
            if (num_coeffs == 0) {
                output[idx] = 0.0f;
                return;
            }

            float sum = 0.0f;
            const size_t span = num_coeffs - 1;
            const size_t start = (idx >= span) ? (idx - span) : 0;

            for (size_t j = start; j <= idx; ++j) {
                sum += signal[j] * coeffs[idx - j];
            }
            output[idx] = sum;
        }

        // Pointwise product of two spectra. A complex multiply needs all four terms;
        // multiplying the real and imaginary parts separately is not the same operation
        // and yields the wrong convolution.
        __global__ void complex_multiply_kernel(cufftComplex* a, const cufftComplex* b, int bins) {
            const int i = static_cast<int>(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
            if (i >= bins) {
                return;
            }
            const float ar = a[i].x;
            const float ai = a[i].y;
            a[i].x = ar * b[i].x - ai * b[i].y;
            a[i].y = ar * b[i].y + ai * b[i].x;
        }

        // cuFFT's C2R is unnormalised: the result is scaled by the transform length.
        __global__ void scale_kernel(float* data, float factor, int n) {
            const int i = static_cast<int>(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x);
            if (i < n) {
                data[i] *= factor;
            }
        }

        void check_cufft(cufftResult status, const char* file, int line) {
            if (status != CUFFT_SUCCESS) {
                // Report the enumerator name alongside the numeric code.
                throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + " - cuFFT error: " + ::cuda::fft::result_name(status) + " ("
                                         + std::to_string(static_cast<int>(status)) + ")");
            }
        }

#define CUFFT_CHECK(call) check_cufft(call, __FILE__, __LINE__)

    }  // namespace

    ConvolutionResult fft_convolution(const float* signal, size_t signal_len, const float* kernel, size_t kernel_len, BoundaryMode mode) {
        // Empty input yields an empty convolution (also avoids length underflow).
        if (signal_len == 0 || kernel_len == 0) {
            ConvolutionResult empty;
            empty.output = memory::Buffer<float>(0);
            empty.output_size = 0;
            return empty;
        }

        // Only ZeroPadding is implemented; reject other modes rather than ignore them.
        if (mode != BoundaryMode::ZeroPadding) {
            throw std::invalid_argument("fft_convolution: only BoundaryMode::ZeroPadding is implemented");
        }
        if (signal == nullptr || kernel == nullptr) {
            throw std::invalid_argument("fft_convolution: signal and kernel must not be null for non-empty inputs");
        }
        if (kernel_len - 1 > std::numeric_limits<size_t>::max() - signal_len) {
            throw std::invalid_argument("fft_convolution: output length overflows size_t");
        }

        const size_t output_size = signal_len + kernel_len - 1;
        const size_t fft_size = next_optimal_fft_size(output_size);
        if (fft_size > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("fft_convolution: FFT size " + std::to_string(fft_size) + " exceeds the cuFFT int limit");
        }

        ConvolutionResult result;
        result.output = memory::Buffer<float>(output_size);
        result.output_size = output_size;

        // Both inputs are device pointers, as throughout this module.
        memory::Buffer<float> signal_padded(fft_size);
        memory::Buffer<float> kernel_padded(fft_size);
        CUDA_CHECK(cudaMemset(signal_padded.data(), 0, fft_size * sizeof(float)));
        CUDA_CHECK(cudaMemset(kernel_padded.data(), 0, fft_size * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(signal_padded.data(), signal, signal_len * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(kernel_padded.data(), kernel, kernel_len * sizeof(float), cudaMemcpyDeviceToDevice));

        // Linear convolution via FFT: transform both inputs, multiply pointwise, invert.
        const int bins = static_cast<int>(fft_size / 2 + 1);
        const int block = 256;
        const int grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(static_cast<size_t>(bins), static_cast<size_t>(block)).x);

        memory::Buffer<cufftComplex> signal_spectrum(bins);
        memory::Buffer<cufftComplex> kernel_spectrum(bins);
        memory::Buffer<cufftComplex> product(bins);

        ScopedCufftPlan forward_signal;
        ScopedCufftPlan forward_kernel;
        ScopedCufftPlan inverse;
        CUFFT_CHECK(cufftPlan1d(&forward_signal.handle, static_cast<int>(fft_size), CUFFT_R2C, 1));
        CUFFT_CHECK(cufftPlan1d(&forward_kernel.handle, static_cast<int>(fft_size), CUFFT_R2C, 1));
        CUFFT_CHECK(cufftPlan1d(&inverse.handle, static_cast<int>(fft_size), CUFFT_C2R, 1));

        CUFFT_CHECK(cufftExecR2C(forward_signal.handle, reinterpret_cast<cufftReal*>(signal_padded.data()), signal_spectrum.data()));
        CUFFT_CHECK(cufftExecR2C(forward_kernel.handle, reinterpret_cast<cufftReal*>(kernel_padded.data()), kernel_spectrum.data()));

        CUDA_CHECK(cudaMemcpy(product.data(), signal_spectrum.data(), bins * sizeof(cufftComplex), cudaMemcpyDeviceToDevice));
        complex_multiply_kernel<<<grid, block>>>(product.data(), kernel_spectrum.data(), bins);
        CUDA_CHECK(cudaGetLastError());

        // C2R overwrites its input, so it gets its own copy of the product.
        CUFFT_CHECK(cufftExecC2R(inverse.handle, product.data(), reinterpret_cast<cufftReal*>(signal_padded.data())));

        const int scale_grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(fft_size, static_cast<size_t>(block)).x);
        scale_kernel<<<scale_grid, block>>>(signal_padded.data(), 1.0f / static_cast<float>(fft_size), static_cast<int>(fft_size));
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(result.output.data(), signal_padded.data(), output_size * sizeof(float), cudaMemcpyDeviceToDevice));

        return result;
    }

    WaveletResult haar_wavelet_forward(const float* signal, size_t n) {
        if (n == 0) {
            WaveletResult empty;
            empty.coefficients = memory::Buffer<float>(0);
            empty.levels = 0;
            return empty;
        }
        if (signal == nullptr) {
            throw std::invalid_argument("haar_wavelet_forward: signal must not be null when n > 0");
        }

        // The in-place layout needs exact halving at every level; other lengths are
        // silently lossy, so reject them.
        if ((n & (n - 1)) != 0) {
            throw std::invalid_argument("haar_wavelet_forward: length " + std::to_string(n) + " is not a power of two. The in-place Haar layout needs exact halving at every level; "
                                                                                              "for other lengths the rounding drops samples and the detail coefficients overwrite them, so the transform is silently "
                                                                                              "lossy. Pad the signal to the next power of two first.");
        }

        size_t levels = 0;
        size_t temp_n = n;
        while (temp_n > 1) {
            temp_n /= 2;
            levels++;
        }

        WaveletResult result;
        result.coefficients = memory::Buffer<float>(n);
        result.levels = levels;

        CUDA_CHECK(cudaMemcpy(result.coefficients.data(), signal, n * sizeof(float), cudaMemcpyDeviceToDevice));

        memory::Buffer<float> temp_approx(n);
        memory::Buffer<float> temp_detail(n);

        // Layout: approximation at [0, curr_n/2), detail at [curr_n/2, curr_n).
        for (size_t level = 0; level < levels; ++level) {
            const size_t curr_n = n >> level;
            if (curr_n < 2) {
                break;
            }

            const int grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(curr_n / 2, 256).x);
            haar_decompose_kernel<<<grid, 256>>>(result.coefficients.data(), temp_approx.data(), temp_detail.data(), curr_n);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpy(result.coefficients.data(), temp_approx.data(), (curr_n / 2) * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(result.coefficients.data() + curr_n / 2, temp_detail.data(), (curr_n / 2) * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        return result;
    }

    memory::Buffer<float> haar_wavelet_inverse(const WaveletResult& coeffs, size_t original_size) {
        // The level count and the size have to describe the same transform. A
        // mismatched pair makes `original_size >> (levels - level)` reach zero, and
        // the reconstruct kernel is then launched with a zero block count.
        if (original_size == 0) {
            return memory::Buffer<float>(0);
        }
        // Same power-of-two requirement as haar_wavelet_forward().
        if ((original_size & (original_size - 1)) != 0) {
            throw std::invalid_argument("haar_wavelet_inverse: original_size " + std::to_string(original_size) + " is not a power of two; haar_wavelet_forward rejects such lengths, so no "
                                                                                                                      "coefficient buffer this module produced can have it.");
        }
        size_t expected_levels = 0;
        for (size_t remaining = original_size; remaining > 1; remaining >>= 1) {
            ++expected_levels;
        }
        if (coeffs.levels != expected_levels) {
            throw std::invalid_argument("haar_wavelet_inverse: level count " + std::to_string(coeffs.levels) + " does not match original_size " + std::to_string(original_size)
                                        + " (expected " + std::to_string(expected_levels) + ")");
        }
        // The coefficient buffer must hold the full transform.
        if (coeffs.coefficients.size() < original_size) {
            throw std::invalid_argument("haar_wavelet_inverse: the coefficient buffer holds " + std::to_string(coeffs.coefficients.size()) + " elements but original_size is "
                                        + std::to_string(original_size));
        }

        memory::Buffer<float> result(original_size);

        CUDA_CHECK(cudaMemcpy(result.data(), coeffs.coefficients.data(), original_size * sizeof(float), cudaMemcpyDeviceToDevice));

        memory::Buffer<float> approx(original_size);
        memory::Buffer<float> detail(original_size / 2);
        memory::Buffer<float> stage(original_size);

        // Reconstruct from the deepest level outward so shallow detail coefficients
        // are not overwritten before they are used.
        for (size_t step = 0; step < coeffs.levels; ++step) {
            const size_t curr_n = original_size >> (coeffs.levels - 1 - step);

            // Mirror of the forward layout: approximation in the first half, that
            // level's detail in the second.
            CUDA_CHECK(cudaMemcpy(approx.data(), result.data(), (curr_n / 2) * sizeof(float), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(detail.data(), result.data() + curr_n / 2, (curr_n / 2) * sizeof(float), cudaMemcpyDeviceToDevice));

            // Write into a separate buffer: the kernel reads approx/detail, and
            // writing straight back into `result` would alias buffers that later
            // levels still need to read.
            const int grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(curr_n / 2, 256).x);
            haar_reconstruct_kernel<<<grid, 256>>>(approx.data(), detail.data(), stage.data(), curr_n);
            CUDA_CHECK(cudaGetLastError());

            // The reconstruction grows the region that holds reconstructed data;
            // the untouched tail of `result` (deeper-level details) is preserved.
            CUDA_CHECK(cudaMemcpy(result.data(), stage.data(), curr_n * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        return result;
    }

    FIRFilterResult fir_filter(const float* signal, size_t signal_len, const float* coefficients, size_t num_coeffs) {
        FIRFilterResult result;
        result.output = memory::Buffer<float>(signal_len);
        result.output_size = signal_len;

        if (signal_len == 0) {
            return result;
        }
        if (signal == nullptr) {
            throw std::invalid_argument("fir_filter: signal must not be null when signal_len > 0");
        }
        if (num_coeffs > 0 && coefficients == nullptr) {
            throw std::invalid_argument("fir_filter: coefficients must not be null when num_coeffs > 0");
        }

        memory::Buffer<float> d_signal(signal_len);
        memory::Buffer<float> d_coeffs(num_coeffs);
        memory::Buffer<float> d_output(signal_len);

        // Both inputs are device pointers, as in every other entry point here.
        CUDA_CHECK(cudaMemcpy(d_signal.data(), signal, signal_len * sizeof(float), cudaMemcpyDeviceToDevice));
        if (num_coeffs > 0) {
            CUDA_CHECK(cudaMemcpy(d_coeffs.data(), coefficients, num_coeffs * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        const int grid = static_cast<int>(cuda::detail::calc_grid_1d_checked(signal_len, 256).x);
        fir_kernel<<<grid, 256>>>(d_signal.data(), d_coeffs.data(), d_output.data(), signal_len, num_coeffs);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(result.output.data(), d_output.data(), signal_len * sizeof(float), cudaMemcpyDeviceToDevice));

        return result;
    }

}  // namespace cuda::signal
