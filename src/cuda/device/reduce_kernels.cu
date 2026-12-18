#include "cuda/device/device_utils.h"
#include "cuda/device/reduce_kernels.h"

#include <limits>
#include <type_traits>

namespace cuda::device {

    namespace {

        /// Identity element for a reduction operation: neutral for out-of-range slots.
        /// Bounds use bit operations because numeric_limits members are host-only
        /// without --expt-relaxed-constexpr.
        template <typename T>
        __device__ T reduce_identity(ReduceOp op) {
            if constexpr (std::numeric_limits<T>::is_integer) {
                constexpr T kAllBits = static_cast<T>(~static_cast<T>(0));
                constexpr int kWidth = static_cast<int>(sizeof(T) * 8);
                constexpr T kSignBit = static_cast<T>(static_cast<T>(1) << (kWidth - 1));
                switch (op) {
                    case ReduceOp::SUM:
                        return T {};
                    case ReduceOp::MAX:
                        return std::numeric_limits<T>::is_signed ? kSignBit : T {};
                    case ReduceOp::MIN:
                        return std::numeric_limits<T>::is_signed ? static_cast<T>(kAllBits ^ kSignBit) : kAllBits;
                }
                return T {};
            } else {
                T huge;
                if constexpr (std::is_same_v<T, float>) {
                    huge = __int_as_float(0x7F800000);
                } else {
                    huge = __longlong_as_double(0x7FF0000000000000LL);
                }
                switch (op) {
                    case ReduceOp::SUM:
                        return T {};
                    case ReduceOp::MAX:
                        return -huge;
                    case ReduceOp::MIN:
                        return huge;
                }
                return T {};
            }
        }

    }  // namespace

    // Basic parallel reduction: tree reduction over blocks of 2*blockDim.x elements.
    // __launch_bounds__(REDUCE_BLOCK_SIZE, 2) hints register usage for occupancy.
    template <typename T>
    __global__ __launch_bounds__(REDUCE_BLOCK_SIZE, 2) void reduce_basic_kernel(const T* input, T* output, size_t size, ReduceOp op) {
        __shared__ T sdata[REDUCE_BLOCK_SIZE];

        const size_t tid = threadIdx.x;

        // Initialize to the operation's identity; zero is only neutral for SUM.
        T val = reduce_identity<T>(op);

        // Each thread reduces two elements per step with grid stride 2*blockDim*gridDim,
        // covering every index exactly once while the caller caps the grid.
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * 2;
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + tid; i < size; i += stride) {
            if (op == ReduceOp::SUM) {
                val += input[i];
            } else if (op == ReduceOp::MAX) {
                val = max(val, input[i]);
            } else {
                val = min(val, input[i]);
            }

            const size_t paired = i + blockDim.x;
            if (paired < size) {
                if (op == ReduceOp::SUM) {
                    val += input[paired];
                } else if (op == ReduceOp::MAX) {
                    val = max(val, input[paired]);
                } else {
                    val = min(val, input[paired]);
                }
            }
        }

        sdata[tid] = val;
        __syncthreads();

        // Tree reduction in shared memory; each step halves active threads.
        for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (op == ReduceOp::SUM) {
                    sdata[tid] += sdata[tid + s];
                } else if (op == ReduceOp::MAX) {
                    sdata[tid] = max(sdata[tid], sdata[tid + s]);
                } else {
                    sdata[tid] = min(sdata[tid], sdata[tid + s]);
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            output[blockIdx.x] = sdata[0];
        }
    }

    // Optimized reduction using warp-shuffle primitives.
    template <typename T>
    __global__ __launch_bounds__(REDUCE_BLOCK_SIZE, 2) void reduce_optimized_kernel(const T* input, T* output, size_t size, ReduceOp op) {
        // One shared value per warp.
        __shared__ T sdata[REDUCE_OPTIMIZED_SHMEM_SIZE];

        const size_t tid = threadIdx.x;

        // Same grid-stride, two-elements-per-thread pattern as the basic kernel.
        T val = reduce_identity<T>(op);
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * 2;
        for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + tid; i < size; i += stride) {
            if (op == ReduceOp::SUM) {
                val += input[i];
            } else if (op == ReduceOp::MAX) {
                val = max(val, input[i]);
            } else {
                val = min(val, input[i]);
            }

            const size_t paired = i + blockDim.x;
            if (paired < size) {
                if (op == ReduceOp::SUM) {
                    val += input[paired];
                } else if (op == ReduceOp::MAX) {
                    val = max(val, input[paired]);
                } else {
                    val = min(val, input[paired]);
                }
            }
        }

        // Reduce within each warp first, then across warps.
        val = warp_reduce(val, op);

        if (tid % WARP_SIZE == 0) {
            sdata[tid / WARP_SIZE] = val;
        }
        __syncthreads();

        if (tid < WARP_SIZE) {
            val = (tid < blockDim.x / WARP_SIZE) ? sdata[tid] : reduce_identity<T>(op);
        }
        val = warp_reduce(val, op);

        if (tid == 0) {
            output[blockIdx.x] = val;
        }
    }

// Explicit instantiations for supported types (kernels are defined in this .cu).
#define REDUCE_KERNEL_INSTANTIATE(T)                                                 \
    template __global__ void reduce_basic_kernel<T>(const T*, T*, size_t, ReduceOp); \
    template __global__ void reduce_optimized_kernel<T>(const T*, T*, size_t, ReduceOp);

    REDUCE_KERNEL_INSTANTIATE(int)
    REDUCE_KERNEL_INSTANTIATE(float)
    REDUCE_KERNEL_INSTANTIATE(double)
    REDUCE_KERNEL_INSTANTIATE(unsigned int)

}  // namespace cuda::device
