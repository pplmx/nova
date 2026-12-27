#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

// Include the header that defines CUDA_CHECK directly; device_utils.h is device-only.
#include "cuda/device/error.h"

namespace cuda::image {

    namespace detail {
        inline size_t checked_image_elements(size_t width, size_t height, size_t channels, size_t element_size) {
            if (width == 0 || height == 0 || channels == 0) {
                return 0;
            }
            if (width > std::numeric_limits<size_t>::max() / height) {
                throw std::invalid_argument("ImageBuffer: image dimensions overflow");
            }
            const size_t pixels = width * height;
            if (channels > std::numeric_limits<size_t>::max() / pixels) {
                throw std::invalid_argument("ImageBuffer: channel element count overflows");
            }
            const size_t elements = pixels * channels;
            if (elements > std::numeric_limits<size_t>::max() / element_size) {
                throw std::invalid_argument("ImageBuffer: image byte count overflows");
            }
            return elements;
        }
    }  // namespace detail

    struct ImageDimensions {
        size_t width;
        size_t height;
        size_t channels;
    };

    enum class PixelFormat { UCHAR3, FLOAT3 };

    template <PixelFormat Format>
    class ImageBuffer;

    template <>
    class ImageBuffer<PixelFormat::UCHAR3> {
    public:
        using PixelType = uint8_t;

    private:
        PixelType* d_data_ = nullptr;
        ImageDimensions dims_;
        struct Deleter {
            void operator()(PixelType* p) const { cudaFree(p); }
        };
        std::unique_ptr<PixelType, Deleter> data_owner_;

    public:
        ImageBuffer()
            : d_data_(nullptr),
              dims_ {0, 0, 0},
              data_owner_(nullptr) {}

        explicit ImageBuffer(size_t width, size_t height, size_t channels = 3)
            : dims_ {width, height, channels} {
            const size_t elements = detail::checked_image_elements(width, height, channels, sizeof(PixelType));
            if (elements > 0) {
                PixelType* raw_ptr = nullptr;
                CUDA_CHECK(cudaMalloc(&raw_ptr, elements * sizeof(PixelType)));
                data_owner_.reset(raw_ptr);
                d_data_ = data_owner_.get();
            }
        }

        ImageBuffer(const ImageBuffer&) = delete;
        ImageBuffer& operator=(const ImageBuffer&) = delete;

        ImageBuffer(ImageBuffer&& other) noexcept
            : d_data_(other.d_data_),
              dims_(other.dims_),
              data_owner_(std::move(other.data_owner_)) {
            other.d_data_ = nullptr;
            other.dims_ = {0, 0, 0};
        }

        ImageBuffer& operator=(ImageBuffer&& other) noexcept {
            if (this != &other) {
                data_owner_ = std::move(other.data_owner_);
                d_data_ = other.d_data_;
                dims_ = other.dims_;
                other.d_data_ = nullptr;
                other.dims_ = {0, 0, 0};
            }
            return *this;
        }

        [[nodiscard]] PixelType* data() const { return d_data_; }
        [[nodiscard]] ImageDimensions dimensions() const { return dims_; }
        [[nodiscard]] size_t size() const { return dims_.width * dims_.height * dims_.channels; }
        [[nodiscard]] explicit operator bool() const { return d_data_ != nullptr; }

        void upload(const PixelType* h_data) {
            if (d_data_ && h_data) {
                CUDA_CHECK(cudaMemcpy(d_data_, h_data, size() * sizeof(PixelType), cudaMemcpyHostToDevice));
            }
        }

        void download(PixelType* h_data) const {
            if (d_data_ && h_data) {
                CUDA_CHECK(cudaMemcpy(h_data, d_data_, size() * sizeof(PixelType), cudaMemcpyDeviceToHost));
            }
        }
    };

    template <>
    class ImageBuffer<PixelFormat::FLOAT3> {
    public:
        using PixelType = float;

    private:
        PixelType* d_data_ = nullptr;
        ImageDimensions dims_;
        struct Deleter {
            void operator()(PixelType* p) const { cudaFree(p); }
        };
        std::unique_ptr<PixelType, Deleter> data_owner_;

    public:
        ImageBuffer()
            : d_data_(nullptr),
              dims_ {0, 0, 0},
              data_owner_(nullptr) {}

        explicit ImageBuffer(size_t width, size_t height, size_t channels = 3)
            : dims_ {width, height, channels} {
            const size_t elements = detail::checked_image_elements(width, height, channels, sizeof(PixelType));
            if (elements > 0) {
                PixelType* raw_ptr = nullptr;
                CUDA_CHECK(cudaMalloc(&raw_ptr, elements * sizeof(PixelType)));
                data_owner_.reset(raw_ptr);
                d_data_ = data_owner_.get();
            }
        }

        ImageBuffer(const ImageBuffer&) = delete;
        ImageBuffer& operator=(const ImageBuffer&) = delete;

        ImageBuffer(ImageBuffer&& other) noexcept
            : d_data_(other.d_data_),
              dims_(other.dims_),
              data_owner_(std::move(other.data_owner_)) {
            other.d_data_ = nullptr;
            other.dims_ = {0, 0, 0};
        }

        ImageBuffer& operator=(ImageBuffer&& other) noexcept {
            if (this != &other) {
                data_owner_ = std::move(other.data_owner_);
                d_data_ = other.d_data_;
                dims_ = other.dims_;
                other.d_data_ = nullptr;
                other.dims_ = {0, 0, 0};
            }
            return *this;
        }

        [[nodiscard]] PixelType* data() const { return d_data_; }
        [[nodiscard]] ImageDimensions dimensions() const { return dims_; }
        [[nodiscard]] size_t size() const { return dims_.width * dims_.height * dims_.channels; }
        [[nodiscard]] explicit operator bool() const { return d_data_ != nullptr; }

        void upload(const PixelType* h_data) {
            if (d_data_ && h_data) {
                CUDA_CHECK(cudaMemcpy(d_data_, h_data, size() * sizeof(PixelType), cudaMemcpyHostToDevice));
            }
        }

        void download(PixelType* h_data) const {
            if (d_data_ && h_data) {
                CUDA_CHECK(cudaMemcpy(h_data, d_data_, size() * sizeof(PixelType), cudaMemcpyDeviceToHost));
            }
        }
    };

}  // namespace cuda::image
