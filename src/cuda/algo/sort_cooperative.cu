// Cooperative bitonic sort kernel, isolated from Nova's headers.
//
// This translation unit includes <cooperative_groups.h>, which pulls in libcu++. Nova declares
// its types in namespace cuda::, so any Nova header parsed after that include resolves
// unqualified std:: to cuda::std and fails (docs/include-order.md). Keeping the cooperative
// kernel here, behind a header with no libcu++ or Nova dependency, lets src/cuda/algo/parallel_sort.cu
// keep Nova's include order intact.

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "sort_cooperative.cuh"

namespace cuda::algo::detail {

    namespace {

        template <typename T>
        __global__ void bitonicSortCooperativeKernel(T* data, size_t size, size_t padded_size, T max_value) {
            namespace cg = cooperative_groups;
            cg::grid_group grid = cg::this_grid();
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < padded_size; i += stride) {
                if (i >= size) {
                    data[i] = max_value;
                }
            }
            grid.sync();

            for (int k = 2; k <= static_cast<int>(padded_size); k *= 2) {
                for (int j = k / 2; j > 0; j /= 2) {
                    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < padded_size; i += stride) {
                        const size_t partner = i ^ static_cast<size_t>(j);
                        if (partner > i && partner < padded_size) {
                            const bool ascending = (i & static_cast<size_t>(k)) == 0;
                            if ((data[i] > data[partner]) == ascending) {
                                const T temp = data[i];
                                data[i] = data[partner];
                                data[partner] = temp;
                            }
                        }
                    }
                    grid.sync();
                }
            }
        }

    }  // namespace

    template <typename T>
    auto try_bitonic_sort_cooperative(T* data, size_t size, size_t padded_size, T max_value) -> bool {
        constexpr size_t kBlock = 256;
        const size_t required_blocks = (padded_size + kBlock - 1) / kBlock;

        int device = 0;
        int multiprocessors = 0;
        int blocks_per_multiprocessor = 0;
        if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess
            || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_multiprocessor, bitonicSortCooperativeKernel<T>, static_cast<int>(kBlock), 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (required_blocks > static_cast<size_t>(multiprocessors) * static_cast<size_t>(blocks_per_multiprocessor)) {
            return false;
        }

        void* arguments[] = {&data, &size, &padded_size, &max_value};
        cudaError_t status = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(bitonicSortCooperativeKernel<T>),
                                                         dim3(static_cast<unsigned int>(required_blocks)),
                                                         dim3(static_cast<unsigned int>(kBlock)),
                                                         arguments,
                                                         0,
                                                         nullptr);
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        status = cudaDeviceSynchronize();
        if (status != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    template auto try_bitonic_sort_cooperative<int>(int*, size_t, size_t, int) -> bool;
    template auto try_bitonic_sort_cooperative<float>(float*, size_t, size_t, float) -> bool;

}  // namespace cuda::algo::detail
