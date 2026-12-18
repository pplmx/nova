#pragma once

#include <cstddef>

// Device-only: uses nvcc language extensions (threadIdx, blockDim, __syncthreads, __shfl),
// so a host translation unit cannot compile it. Do not include from host-only headers.
#include "error.h"

namespace cuda::device {

    enum class ReduceOp { SUM, MAX, MIN };

    constexpr int WARP_SIZE = 32;

    namespace detail {
        template <typename T>
        __device__ inline void combine_reduce(T& target, const T& source, ReduceOp op) {
            if (op == ReduceOp::SUM) {
                target += source;
            } else if (op == ReduceOp::MAX) {
                target = max(target, source);
            } else {
                target = min(target, source);
            }
        }
    }  // namespace detail

    template <typename T>
    __device__ T warp_reduce(T val, ReduceOp op, int lanes = WARP_SIZE) {
        if (lanes < 1) {
            return val;
        }
        if (lanes > WARP_SIZE) {
            lanes = WARP_SIZE;
        }
        const unsigned mask = lanes == WARP_SIZE ? 0xffffffffu : ((1u << lanes) - 1u);
        const int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        const int lane = tid & (WARP_SIZE - 1);
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            const T other = __shfl_down_sync(mask, val, offset);
            if (lane + offset < lanes) {
                detail::combine_reduce(val, other, op);
            }
        }
        return val;
    }

    template <typename T>
    __device__ T block_reduce(T val, ReduceOp op, T* shared_mem) {
        const int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        const int block_size = blockDim.x * blockDim.y * blockDim.z;
        if (block_size <= 0) {
            return val;
        }

        shared_mem[tid] = val;
        __syncthreads();

        if ((block_size & (block_size - 1)) == 0) {
            for (int s = block_size / 2; s >= WARP_SIZE; s /= 2) {
                if (tid < s && tid + s < block_size) {
                    detail::combine_reduce(shared_mem[tid], shared_mem[tid + s], op);
                }
                __syncthreads();
            }

            const int lanes = block_size < WARP_SIZE ? block_size : WARP_SIZE;
            if (tid < lanes) {
                val = shared_mem[tid];
                val = warp_reduce(val, op, lanes);
            }
            return val;
        }

        // Non-power-of-two block sizes cannot use the halving tree above without
        // dropping elements; fold with power-of-two strides instead.
        for (int stride = 1; stride < block_size; stride <<= 1) {
            if ((tid & (stride * 2 - 1)) == 0 && tid + stride < block_size) {
                detail::combine_reduce(shared_mem[tid], shared_mem[tid + stride], op);
            }
            __syncthreads();
        }
        return shared_mem[0];
    }

    template <typename T>
    __device__ T load_tile(const T* global, int idx, int max_idx, T default_val = T {}) {
        return idx >= 0 && idx < max_idx ? global[idx] : default_val;
    }

    template <typename T>
    __device__ void store_tile(T* global, int idx, T val, int max_idx) {
        if (idx >= 0 && idx < max_idx) {
            global[idx] = val;
        }
    }

}  // namespace cuda::device
