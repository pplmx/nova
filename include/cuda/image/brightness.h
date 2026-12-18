#pragma once

#include <cstddef>
#include <cstdint>

namespace cuda::image {

    void adjustBrightnessContrast(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float contrast_factor, float brightness_offset);

}  // namespace cuda::image
