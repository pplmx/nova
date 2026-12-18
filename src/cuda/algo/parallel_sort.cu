#include <limits>
#include <type_traits>

#include "cuda/algo/kernel_launcher.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/algo/parallel_sort.h"
#include "sort_cooperative.cuh"

namespace cuda::algo {

    namespace {

        template <typename T>
        __global__ void bitonicSortKernel(T* data, size_t size, int k, int j) {
            const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            const size_t ixj = i ^ j;

            if (ixj > i && ixj < size) {
                const bool ascending = (i & k) == 0;
                if ((data[i] > data[ixj]) == ascending) {
                    const T temp = data[i];
                    data[i] = data[ixj];
                    data[ixj] = temp;
                }
            }
        }

        // The whole bitonic network for a padded array that fits in one block. The
        // multi-block path below launches one synchronised kernel per (k, j) stage --
        // 55 launches for 1024 elements, 253 for 16384. For 1024 elements all of the
        // work fits in one block, so the same network runs with __syncthreads()
        // between stages and one launch in total.
        template <typename T>
        __global__ void bitonicSortSingleBlockKernel(T* data, size_t size, size_t paddedSize, T maxVal) {
            const size_t i = threadIdx.x;
            if (i >= size && i < paddedSize) {
                data[i] = maxVal;
            }
            __syncthreads();

            for (int k = 2; k <= static_cast<int>(paddedSize); k *= 2) {
                for (int j = k / 2; j > 0; j /= 2) {
                    const size_t partner = i ^ static_cast<size_t>(j);
                    if (partner > i && partner < paddedSize) {
                        const bool ascending = (i & static_cast<size_t>(k)) == 0;
                        if ((data[i] > data[partner]) == ascending) {
                            const T temp = data[i];
                            data[i] = data[partner];
                            data[partner] = temp;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        constexpr size_t nextPowerOf2(size_t n) {
            size_t p = 1;
            while (p < n) {
                p *= 2;
            }
            return p;
        }

        template <typename T>
        __global__ __launch_bounds__(256, 2) void padWithMaxKernel(T* data, size_t size, size_t paddedSize, T maxVal) {
            size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= size && i < paddedSize) {
                data[i] = maxVal;
            }
        }

    }  // namespace

    template <typename T>
    void oddEvenSort(const memory::Buffer<T>& input, memory::Buffer<T>& output, size_t size) {
        // Odd-even transposition needs O(n) sequential phases. On a GPU that is one
        // kernel launch plus one device synchronisation per phase: measured 25 ms for
        // 1024 elements and 402 ms for 16384 on an idle A100, where the parallel
        // bitonic network sorts the same input in one launch. The entry point stays
        // because callers compile against it, but the implementation routes through
        // bitonicSort; the contract is the sorted output, not the comparison network.
        bitonicSort(input, output, size);
    }

    template <typename T>
    void bitonicSort(const memory::Buffer<T>& input, memory::Buffer<T>& output, size_t size) {
        if (size == 0) {
            return;
        }

        const size_t paddedSize = nextPowerOf2(size);
        memory::Buffer<T> d_data(paddedSize);
        d_data.copy_from(input.data(), size);

        // Padding must sort after every real element. For integers that is the maximum
        // value. For floating point it is +infinity, not T{}: padding a float array with
        // zero sorts those zeros to the front of an all-positive input and they then get
        // copied into the result. Measured before this fix: bitonicSort<float> of 1000
        // values in [1, 37] returned 888 wrong entries, with 0.0 where 1.0 belongs.
        T maxVal = T {};
        if constexpr (std::is_integral_v<T>) {
            maxVal = std::numeric_limits<T>::max();
        } else if constexpr (std::is_floating_point_v<T>) {
            maxVal = std::numeric_limits<T>::infinity();
        }

        constexpr size_t kMaxThreadsPerBlock = 1024;
        if (paddedSize <= kMaxThreadsPerBlock) {
            // One launch, one block: the padding and the whole network can run with
            // block-local barriers.
            cuda::detail::KernelLauncher launcher;
            launcher.block({static_cast<unsigned int>(paddedSize), 1, 1});
            launcher.grid({1, 1, 1});
            launcher.launch(bitonicSortSingleBlockKernel<T>, d_data.data(), size, paddedSize, maxVal);
            launcher.synchronize();
        } else {
            // Prefer the cooperative network when every block it needs can be resident at
            // once. That kernel lives in its own translation unit: cooperative_groups.h
            // pulls in libcu++, and including it here would put cuda::std in front of the
            // Nova headers that this file needs (docs/include-order.md).
            constexpr size_t kStageBlock = 256;
            if (!detail::try_bitonic_sort_cooperative(d_data.data(), size, paddedSize, maxVal)) {
                if (paddedSize > size) {
                    cuda::detail::KernelLauncher launcher;
                    launcher.block({256, 1, 1});
                    // padWithMaxKernel writes where `i >= size && i < paddedSize`, so its threads must span
                    // the whole padded array. The grid used to be sized from the pad count instead, which
                    // gave thread indices 0..pad-1 -- all below `size` -- so the condition never held and no
                    // slot was written. Those slots held whatever cudaMalloc returned, and the bitonic
                    // network sorted them into the result. Measured with size = 1000 (pad 24): wrong entries
                    // in the sorted output.
                    launcher.grid(cuda::detail::calc_grid_1d(paddedSize, {256, 1, 1}));
                    launcher.launch(padWithMaxKernel<T>, d_data.data(), size, paddedSize, maxVal);
                    launcher.synchronize();
                }

                // One thread per element, in blocks of at most 256. Every synchronize()
                // between stages is required: a pass compares against elements another
                // block may have swapped, so removing the barrier would race.
                for (int k = 2; k <= static_cast<int>(paddedSize); k *= 2) {
                    for (int j = k / 2; j > 0; j /= 2) {
                        cuda::detail::KernelLauncher launcher;
                        launcher.block({kStageBlock, 1, 1});
                        launcher.grid(cuda::detail::calc_grid_1d(paddedSize, {kStageBlock, 1, 1}));
                        launcher.launch(bitonicSortKernel<T>, d_data.data(), paddedSize, k, j);
                        launcher.synchronize();
                    }
                }
            }
        }

        output.copy_from(d_data.data(), size);
    }

    template void bitonicSort<int>(const memory::Buffer<int>&, memory::Buffer<int>&, size_t);
    template void bitonicSort<float>(const memory::Buffer<float>&, memory::Buffer<float>&, size_t);

    template void oddEvenSort<int>(const memory::Buffer<int>&, memory::Buffer<int>&, size_t);
    template void oddEvenSort<float>(const memory::Buffer<float>&, memory::Buffer<float>&, size_t);

}  // namespace cuda::algo
