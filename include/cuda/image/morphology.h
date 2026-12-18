#pragma once

#include <cstddef>
#include <cstdint>

/**
 * @file morphology.h
 * @brief Image filters over packed RGB data.
 *
 * Every function treats its buffers as PACKED RGB: the element count is
 * width * height * 3, not width * height. Allocating width * height bytes causes a
 * silent over-read. A zero width or height is a no-op.
 */

namespace cuda::image {

    void sharpenImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, float strength = 1.0f);

    void applyThreshold(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, uint8_t threshold);

    void erodeImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size = 3);

    void dilateImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size = 3);

    void openingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size = 3);

    void closingImage(const uint8_t* d_input, uint8_t* d_output, size_t width, size_t height, int kernel_size = 3);

}  // namespace cuda::image
