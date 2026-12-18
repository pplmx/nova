#pragma once

/**
 * @file parallel_sort.h
 * @brief Device sorting primitives (bitonic and odd-even transposition).
 */

#include "cuda/memory/buffer.h"
#include <cstddef>

namespace cuda::algo {

    /**
     * @brief Sort by the odd-even transposition method
     *
     * Kept as a public entry point for source compatibility. The implementation now
     * routes through bitonicSort(): an odd-even transposition network needs O(n)
     * sequential phases, and on a GPU each phase costs a kernel launch plus a device
     * synchronisation. Measured on an idle A100 before this change: 25 ms for 1024
     * elements and 402 ms for 16384. The sorted output is the contract; the
     * comparison network is an implementation detail.
     *
     * @param input  Device buffer holding `size` elements
     * @param output Device buffer that receives the sorted elements
     * @param size   Number of elements to sort
     *
     * @note Accepts any size, with the same padding cost as bitonicSort.
     */
    template <typename T>
    void oddEvenSort(const memory::Buffer<T>& input, memory::Buffer<T>& output, size_t size);

    /**
     * @brief Sort by the bitonic method
     *
     * Requires no particular input order. The input is padded to the next power of
     * two internally, so any size is accepted; this is the price of a bitonic
     * network.
     *
     * @param input  Device buffer holding `size` elements
     * @param output Device buffer that receives the sorted elements
     * @param size   Number of elements to sort
     *
     * @note `output` must hold at least `size` elements and is not resized.
     *       The temporary padded buffer is `next_power_of_two(size)` elements.
     */
    template <typename T>
    void bitonicSort(const memory::Buffer<T>& input, memory::Buffer<T>& output, size_t size);

}  // namespace cuda::algo
