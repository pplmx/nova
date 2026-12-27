#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <stdexcept>

#include "cuda/device/error.h"

namespace cuda::stream {

    /**
     * @class Stream
     * @brief Move-only owner of a cudaStream_t
     *
     * Moving onto an existing Stream destroys its stream first. query() reports
     * cudaErrorNotReady as false and rethrows other errors; its result is advisory.
     */
    class Stream {
    public:
        Stream() { CUDA_CHECK(cudaStreamCreate(&stream_)); }

        explicit Stream(unsigned int flags) { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags)); }

        Stream(int priority, unsigned int flags) { CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, flags, priority)); }

        ~Stream() {
            if (stream_) {
                cudaStreamDestroy(stream_);
            }
        }

        Stream(const Stream&) = delete;
        Stream& operator=(const Stream&) = delete;

        Stream(Stream&& other) noexcept
            : stream_(other.stream_) {
            other.stream_ = nullptr;
        }

        Stream& operator=(Stream&& other) noexcept {
            if (this != &other) {
                if (stream_) {
                    cudaStreamDestroy(stream_);
                }
                stream_ = other.stream_;
                other.stream_ = nullptr;
            }
            return *this;
        }

        cudaStream_t get() const { return stream_; }
        cudaStream_t operator*() const { return stream_; }

        void synchronize() const { CUDA_CHECK(cudaStreamSynchronize(require_handle())); }

        bool query() const {
            cudaError_t err = cudaStreamQuery(require_handle());
            if (err == cudaSuccess) {
                return true;
            }
            if (err == cudaErrorNotReady) {
                return false;
            }
            // Throw directly: CUDA_CHECK(err) declares its own err, shadowing this one (UB).
            throw ::cuda::device::CudaException(err, __FILE__, __LINE__);
            return false;
        }

    private:
        cudaStream_t require_handle() const {
            if (stream_ == nullptr) {
                throw std::logic_error("Stream: operation on a moved-from stream (handle is null)");
            }
            return stream_;
        }

        cudaStream_t stream_ {nullptr};
    };

    [[nodiscard]] inline std::unique_ptr<Stream> make_stream() {
        return std::make_unique<Stream>();
    }

    [[nodiscard]] inline std::unique_ptr<Stream> make_stream(unsigned int flags) {
        return std::make_unique<Stream>(flags);
    }

}  // namespace cuda::stream
