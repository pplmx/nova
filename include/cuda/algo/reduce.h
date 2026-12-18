#pragma once

#include <cstddef>

#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

namespace cuda::algo {

    /**
     * @note NaN handling follows IEEE 754: reduce_sum propagates NaN, while reduce_max and
     * reduce_min ignore NaN (all-NaN input yields -infinity and +infinity respectively).
     * Callers that need to detect NaN must check separately.
     *
     * @warning input must be a DEVICE pointer; a host pointer is passed straight to the
     * kernel and faults. Copy host data into a cuda::memory::Buffer first and pass
     * buffer.data().
     */

    template <typename T>
    auto reduce_sum(const T* input, size_t size) -> T;

    template <typename T>
    auto reduce_sum_optimized(const T* input, size_t size) -> T;

    template <typename T>
    auto reduce_max(const T* input, size_t size) -> T;

    template <typename T>
    auto reduce_min(const T* input, size_t size) -> T;

}  // namespace cuda::algo
