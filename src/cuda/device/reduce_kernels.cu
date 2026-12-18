#include "cuda/device/device_utils.h"
#include "cuda/device/reduce_kernels.h"

#include <limits>
#include <type_traits>

namespace cuda::device {

    namespace {

        template <typename T>
        __device__ T combine_reduce_value(T a, T b, ReduceOp op) {
            if (op == ReduceOp::SUM) {
                return a + b;
            }
            if (op == ReduceOp::MAX) {
                return max(a, b);
            }
            return min(a, b);
        }

        /// Warp reduction for any active lane count in [1, WARP_SIZE]. The offset grows
        /// from 1 so a non-power-of-two lane count never overlaps the ranges it combines,
        /// and the mask covers only the active lanes instead of assuming a full warp.
        template <typename T>
        __device__ T warp_reduce_lanes(T val, ReduceOp op, int lanes) {
            if (lanes <= 1) {
                return val;
            }
            if (lanes > WARP_SIZE) {
                lanes = WARP_SIZE;
            }
            const unsigned mask = lanes == WARP_SIZE ? 0xffffffffu : ((1u << lanes) - 1u);
            const int lane = static_cast<int>(threadIdx.x) & (WARP_SIZE - 1);
            for (int offset = 1; offset < lanes; offset <<= 1) {
                const T other = __shfl_down_sync(mask, val, offset);
                if (lane + offset < lanes) {
                    val = combine_reduce_value(val, other, op);
                }
            }
            return val;
        }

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
            val = combine_reduce_value(val, input[i], op);

            const size_t paired = i + blockDim.x;
            if (paired < size) {
                val = combine_reduce_value(val, input[paired], op);
            }
        }

        sdata[tid] = val;
        __syncthreads();

        // The stride-doubling fold works for power-of-two and non-power-of-two block sizes;
        // halving the active count would drop the tail of a non-power-of-two block.
        const unsigned int block_size = blockDim.x;
        for (unsigned int stride = 1; stride < block_size; stride <<= 1) {
            if ((tid & ((stride << 1) - 1)) == 0 && tid + stride < block_size) {
                sdata[tid] = combine_reduce_value(sdata[tid], sdata[tid + stride], op);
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
            val = combine_reduce_value(val, input[i], op);

            const size_t paired = i + blockDim.x;
            if (paired < size) {
                val = combine_reduce_value(val, input[paired], op);
            }
        }

        // Reduce within each warp using only the lanes this block actually launches.
        const int block_size = static_cast<int>(blockDim.x);
        const int lane = static_cast<int>(tid) & (WARP_SIZE - 1);
        const int warp_id = static_cast<int>(tid) / WARP_SIZE;
        const int warp_lanes = min(WARP_SIZE, block_size - warp_id * WARP_SIZE);
        val = warp_reduce_lanes(val, op, warp_lanes);

        if (lane == 0) {
            sdata[warp_id] = val;
        }
        __syncthreads();

        const int num_warps = (block_size + WARP_SIZE - 1) / WARP_SIZE;
        if (static_cast<int>(tid) < WARP_SIZE) {
            const int final_lanes = min(WARP_SIZE, block_size);
            T warp_val = (static_cast<int>(tid) < num_warps) ? sdata[tid] : reduce_identity<T>(op);
            warp_val = warp_reduce_lanes(warp_val, op, final_lanes);
            if (tid == 0) {
                output[blockIdx.x] = warp_val;
            }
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
