#pragma once

#include <cstddef>

namespace cuda::parallel::detail {

    /// Run the whole bitonic network in one cooperative launch, if the device can keep every
    /// needed block resident.
    ///
    /// Returns false when the launch is unsupported or cannot fit; the caller then uses the
    /// staged path. Kept in its own translation unit: <cooperative_groups.h> includes libcu++,
    /// and any Nova header parsed after it sees cuda::std instead of ::std
    /// (docs/include-order.md).
    template <typename T>
    auto try_bitonic_sort_cooperative(T* data, size_t size, size_t padded_size, T max_value) -> bool;

}  // namespace cuda::parallel::detail
