#pragma once

/**
 * @file stream_buffer.h
 * @brief Stream-ordered RAII device buffer using cudaMallocAsync/cudaFreeAsync
 */

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cuda/device/error.h"

namespace cuda::memory {

    /**
     * @brief Owns a device allocation ordered on a CUDA stream
     *
     * Unlike Buffer, destruction enqueues cudaFreeAsync on the owning stream instead of
     * issuing a host-synchronizing cudaFree. Use this for per-call scratch buffers that
     * are consumed by work submitted to the same stream.
     */
    template <typename T>
    class StreamBuffer {
    public:
        StreamBuffer() = default;

        explicit StreamBuffer(size_t count, cudaStream_t stream = nullptr)
            : stream_(stream) {
            allocate(count);
        }

        ~StreamBuffer() { release_noexcept(); }

        StreamBuffer(const StreamBuffer&) = delete;
        StreamBuffer& operator=(const StreamBuffer&) = delete;

        StreamBuffer(StreamBuffer&& other) noexcept
            : data_(other.data_),
              size_(other.size_),
              stream_(other.stream_) {
            other.data_ = nullptr;
            other.size_ = 0;
            other.stream_ = nullptr;
        }

        StreamBuffer& operator=(StreamBuffer&& other) noexcept {
            if (this != &other) {
                release_noexcept();
                data_ = std::exchange(other.data_, nullptr);
                size_ = std::exchange(other.size_, 0);
                stream_ = std::exchange(other.stream_, nullptr);
            }
            return *this;
        }

        T* data() { return data_; }
        const T* data() const { return data_; }
        size_t size() const { return size_; }
        cudaStream_t stream() const { return stream_; }

        void swap(StreamBuffer& other) noexcept {
            using std::swap;
            swap(data_, other.data_);
            swap(size_, other.size_);
            swap(stream_, other.stream_);
        }

    private:
        void allocate(size_t count) {
            if (count == 0) {
                return;
            }
            if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
                throw ::std::length_error("StreamBuffer: element count overflows byte size");
            }
            void* raw = nullptr;
            CUDA_CHECK(cudaMallocAsync(&raw, count * sizeof(T), stream_));
            data_ = static_cast<T*>(raw);
            size_ = count;
        }

        void release_noexcept() noexcept {
            if (data_ == nullptr) {
                return;
            }
            const cudaError_t status = cudaFreeAsync(data_, stream_);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
            }
            data_ = nullptr;
            size_ = 0;
        }

        T* data_ = nullptr;
        size_t size_ = 0;
        cudaStream_t stream_ = nullptr;
    };

}  // namespace cuda::memory
