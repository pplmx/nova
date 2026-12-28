#include "cuda/neural/softmax.h"

#include "cuda/device/error.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::neural {

    namespace {

        int checked_softmax_elements(int outer_dim, int inner_dim, const char* entry_point) {
            if (outer_dim <= 0 || inner_dim <= 0) {
                throw std::invalid_argument(std::string(entry_point) + ": dimensions must be positive, got " + std::to_string(outer_dim) + "x" + std::to_string(inner_dim));
            }
            const long long total = static_cast<long long>(outer_dim) * static_cast<long long>(inner_dim);
            if (total > static_cast<long long>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument(std::string(entry_point) + ": outer_dim * inner_dim = " + std::to_string(total) + " does not fit the int indexing and launch bounds");
            }
            return static_cast<int>(total);
        }

        void validate_softmax_launch(const float* input, float* output, int outer_dim, int inner_dim, const char* entry_point) {
            (void)checked_softmax_elements(outer_dim, inner_dim, entry_point);
            if (input == nullptr || output == nullptr) {
                throw std::invalid_argument(std::string(entry_point) + ": input and output must not be null");
            }
        }

    }  // namespace

    SoftmaxResult::SoftmaxResult(int outer_dim, int inner_dim)
        : output(nullptr),
          d_output(nullptr),
          outer_dim(outer_dim),
          inner_dim(inner_dim) {
        size = checked_softmax_elements(outer_dim, inner_dim, "SoftmaxResult");
        // Two allocations: release both if the second throws, since the destructor
        // will not run for a throwing constructor.
        try {
            output = new float[size];
            CUDA_CHECK(cudaMalloc(&d_output, static_cast<size_t>(size) * sizeof(float)));
        } catch (...) {
            clear();
            throw;
        }
    }

    SoftmaxResult::~SoftmaxResult() {
        clear();
    }

    SoftmaxResult::SoftmaxResult(SoftmaxResult&& other) noexcept
        : output(other.output),
          d_output(other.d_output),
          size(other.size),
          outer_dim(other.outer_dim),
          inner_dim(other.inner_dim) {
        other.output = nullptr;
        other.d_output = nullptr;
        other.size = 0;
        other.outer_dim = 0;
        other.inner_dim = 0;
    }

    SoftmaxResult& SoftmaxResult::operator=(SoftmaxResult&& other) noexcept {
        if (this != &other) {
            clear();

            output = other.output;
            d_output = other.d_output;
            size = other.size;
            outer_dim = other.outer_dim;
            inner_dim = other.inner_dim;

            other.output = nullptr;
            other.d_output = nullptr;
            other.size = 0;
            other.outer_dim = 0;
            other.inner_dim = 0;
        }
        return *this;
    }

    void SoftmaxResult::upload() {
        if (size <= 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(d_output, output, static_cast<size_t>(size) * sizeof(float), cudaMemcpyHostToDevice));
    }

    void SoftmaxResult::download() {
        if (size <= 0) {
            return;
        }
        CUDA_CHECK(cudaMemcpy(output, d_output, static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToHost));
    }

    void SoftmaxResult::clear() {
        delete[] output;
        output = nullptr;
        if (d_output) {
            cudaFree(d_output);
            d_output = nullptr;
        }
        size = 0;
        outer_dim = 0;
        inner_dim = 0;
    }

    namespace {

        __global__ void softmax_stable_kernel(const float* input, float* output, int outer_dim, int inner_dim) {
            extern __shared__ float shared_max[];
            int tid = threadIdx.x;
            int block_offset = blockIdx.x * inner_dim;

            float thread_max = -__int_as_float(0x7f800000U);
            for (int i = tid; i < inner_dim; i += blockDim.x) {
                thread_max = fmaxf(thread_max, input[block_offset + i]);
            }
            shared_max[tid] = thread_max;
            __syncthreads();

            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
                }
                __syncthreads();
            }

            float max_val = shared_max[0];

            __shared__ float shared_sum[256];
            float thread_sum = 0.0f;
            for (int i = tid; i < inner_dim; i += blockDim.x) {
                thread_sum += expf(input[block_offset + i] - max_val);
            }
            shared_sum[tid] = thread_sum;
            __syncthreads();

            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    shared_sum[tid] += shared_sum[tid + s];
                }
                __syncthreads();
            }

            float sum = shared_sum[0];

            for (int i = tid; i < inner_dim; i += blockDim.x) {
                output[block_offset + i] = expf(input[block_offset + i] - max_val) / sum;
            }
        }

        /// log(softmax(x)) = (x - max) - log(sum), avoiding softmax underflow.
        __global__ void log_softmax_kernel(const float* input, float* output, int outer_dim, int inner_dim) {
            extern __shared__ float shared_max[];
            int tid = threadIdx.x;
            int block_offset = blockIdx.x * inner_dim;

            float thread_max = -__int_as_float(0x7f800000U);
            for (int i = tid; i < inner_dim; i += blockDim.x) {
                thread_max = fmaxf(thread_max, input[block_offset + i]);
            }
            shared_max[tid] = thread_max;
            __syncthreads();

            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    shared_max[tid] = fmaxf(shared_max[tid], shared_max[tid + s]);
                }
                __syncthreads();
            }

            float max_val = shared_max[0];

            __shared__ float shared_sum[256];
            float thread_sum = 0.0f;
            for (int i = tid; i < inner_dim; i += blockDim.x) {
                thread_sum += expf(input[block_offset + i] - max_val);
            }
            shared_sum[tid] = thread_sum;
            __syncthreads();

            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s) {
                    shared_sum[tid] += shared_sum[tid + s];
                }
                __syncthreads();
            }

            const float log_sum = logf(shared_sum[0]);

            for (int i = tid; i < inner_dim; i += blockDim.x) {
                output[block_offset + i] = (input[block_offset + i] - max_val) - log_sum;
            }
        }

    }  // anonymous namespace

    void softmax(const float* input, float* output, int outer_dim, int inner_dim, cudaStream_t stream) {
        // Delegates to the row-wise reduction kernel.
        if (outer_dim <= 0 || inner_dim <= 0) {
            return;
        }
        softmax_stable(input, output, outer_dim, inner_dim, stream);
    }

    void softmax_stable(const float* input, float* output, int outer_dim, int inner_dim, cudaStream_t stream) {
        // Skip non-positive extents; a zero grid is an invalid launch.
        if (outer_dim <= 0 || inner_dim <= 0) {
            return;
        }
        validate_softmax_launch(input, output, outer_dim, inner_dim, "softmax_stable");

        int block_size = 256;
        int shared_mem = block_size * sizeof(float) * 2;

        softmax_stable_kernel<<<outer_dim, block_size, shared_mem, stream>>>(input, output, outer_dim, inner_dim);
        CUDA_CHECK(cudaGetLastError());
    }

    void log_softmax(const float* input, float* output, int outer_dim, int inner_dim, cudaStream_t stream) {
        // Skip non-positive extents; a zero grid is an invalid launch.
        if (outer_dim <= 0 || inner_dim <= 0) {
            return;
        }
        validate_softmax_launch(input, output, outer_dim, inner_dim, "log_softmax");

        const int grid_size = outer_dim;
        const int block_size = 256;
        // Two float arrays per thread in dynamic shared memory.
        const int shared_mem = block_size * sizeof(float) * 2;

        // log_softmax_kernel computes x - max - log(sum).
        log_softmax_kernel<<<grid_size, block_size, shared_mem, stream>>>(input, output, outer_dim, inner_dim);
        CUDA_CHECK(cudaGetLastError());
    }

}  // namespace cuda::neural
