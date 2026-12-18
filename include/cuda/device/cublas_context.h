#pragma once

#include <cublas_v2.h>
#include <stdexcept>

#include "cuda/device/error.h"

namespace cuda::device {

    // Uses the canonical (guarded) CUBLAS_CHECK from cuda/device/error.h,
    // which throws cuda::device::CublasException (an std::runtime_error
    // subtype), instead of a local redefinition whose winner depended on
    // include order.
    class CublasContext {
    public:
        CublasContext() { CUBLAS_CHECK(cublasCreate(&handle_)); }

        ~CublasContext() { cublasDestroy(handle_); }

        CublasContext(const CublasContext&) = delete;
        CublasContext& operator=(const CublasContext&) = delete;

        CublasContext(CublasContext&& other) noexcept
            : handle_(other.handle_) {
            other.handle_ = nullptr;
        }

        CublasContext& operator=(CublasContext&& other) noexcept {
            if (this != &other) {
                if (handle_) {
                    cublasDestroy(handle_);
                }
                handle_ = other.handle_;
                other.handle_ = nullptr;
            }
            return *this;
        }

        [[nodiscard]] cublasHandle_t get() const { return handle_; }

    private:
        cublasHandle_t handle_ {nullptr};
    };

}  // namespace cuda::device
