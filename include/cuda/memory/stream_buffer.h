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
              stream_(other.stream_),
              device_(other.device_) {
            other.data_ = nullptr;
            other.size_ = 0;
            other.stream_ = nullptr;
            other.device_ = -1;
        }

        StreamBuffer& operator=(StreamBuffer&& other) noexcept {
            if (this != &other) {
                release_noexcept();
                data_ = std::exchange(other.data_, nullptr);
                size_ = std::exchange(other.size_, 0);
                stream_ = std::exchange(other.stream_, nullptr);
                device_ = std::exchange(other.device_, -1);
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
            swap(device_, other.device_);
        }

    private:
        void allocate(size_t count) {
            if (count == 0) {
                return;
            }
            if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
                throw ::std::length_error("StreamBuffer: element count overflows byte size");
            }

            // cudaMallocAsync allocates from the stream's device (or the current device
            // for the legacy null stream). Preserve the caller's active device and record
            // the owning device so destruction frees from the matching context even if
            // the caller switches devices in the meantime.
            int caller_device = 0;
            CUDA_CHECK(cudaGetDevice(&caller_device));
            int target_device = caller_device;
            if (stream_ != nullptr) {
                CUDA_CHECK(cudaStreamGetDevice(stream_, &target_device));
            }
            const bool switched = target_device != caller_device;
            if (switched) {
                CUDA_CHECK(cudaSetDevice(target_device));
            }
            void* raw = nullptr;
            const cudaError_t status = cudaMallocAsync(&raw, count * sizeof(T), stream_);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
                if (switched) {
                    (void)cudaSetDevice(caller_device);
                    (void)cudaGetLastError();
                }
                throw ::cuda::device::CudaException(status, __FILE__, __LINE__);
            }
            if (switched) {
                CUDA_CHECK(cudaSetDevice(caller_device));
            }
            data_ = static_cast<T*>(raw);
            size_ = count;
            device_ = target_device;
        }

        void release_noexcept() noexcept {
            if (data_ == nullptr) {
                return;
            }

            int caller_device = -1;
            const bool have_caller = cudaGetDevice(&caller_device) == cudaSuccess;
            if (!have_caller) {
                (void)cudaGetLastError();
            }
            bool switched = false;
            if (have_caller && device_ >= 0 && caller_device != device_) {
                if (cudaSetDevice(device_) == cudaSuccess) {
                    switched = true;
                } else {
                    (void)cudaGetLastError();
                }
            }
            const cudaError_t status = cudaFreeAsync(data_, stream_);
            if (status != cudaSuccess) {
                (void)cudaGetLastError();
            }
            if (switched && cudaSetDevice(caller_device) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            data_ = nullptr;
            size_ = 0;
            device_ = -1;
        }

        T* data_ = nullptr;
        size_t size_ = 0;
        cudaStream_t stream_ = nullptr;
        int device_ = -1;
    };

}  // namespace cuda::memory
