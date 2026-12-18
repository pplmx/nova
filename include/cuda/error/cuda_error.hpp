/**
 * @file cuda_error.hpp
 * @brief CUDA error handling with descriptive messages and recovery hints
 * @defgroup error Error Handling
 * @ingroup device
 */

#pragma once

#include <string>

#include <cuda_runtime.h>
#include <system_error>
#include <string_view>
#include <cstdint>

namespace nova::error {

    /**
     * @brief Information about a CUDA error including context
     * @struct cuda_error_info
     * @ingroup error
     */
    struct cuda_error_info {
        /** @brief The CUDA error code */
        cudaError_t code;

        /** @brief Name of the operation that failed (e.g., "cudaMalloc") */
        const char* operation {nullptr};

        /** @brief Source file where error occurred */
        const char* file {nullptr};

        /** @brief Line number in source file */
        int line {0};

        /** @brief Device ID where error occurred (-1 if unknown) */
        int device_id {-1};

        /** @brief Stream where error occurred (nullptr if not applicable) */
        void* stream {nullptr};

        /**
         * @brief Get formatted error message
         * @return Human-readable error message including operation, error string, file, and line
         */
        [[nodiscard]] std::string message() const noexcept;

        /// @return Actionable suggestion for resolving the error
        [[nodiscard]] std::string_view recovery_hint() const noexcept;
    };

    /**
     * @brief CUDA error category for std::error_code integration
     * @class cuda_error_category
     * @ingroup error
     */
    class cuda_error_category : public std::error_category {
    public:
        /**
         * @brief Returns the name of the category
         * @return "cuda"
         */
        [[nodiscard]] const char* name() const noexcept override { return "cuda"; }

        /**
         * @brief Returns the error message for a given error code
         * @param ev Numeric error code (cudaError_t value)
         * @return Human-readable error string from CUDA runtime
         */
        [[nodiscard]] std::string message(int ev) const override;

        /**
         * @brief Returns a recovery hint for a given error
         * @param ev Numeric error code (cudaError_t value)
         * @return Actionable suggestion for resolving the error
         */
        [[nodiscard]] std::string_view recovery_hint(int ev) const noexcept;
    };

    /**
     * @brief Get the CUDA error category instance
     * @return Reference to the singleton cuda_error_category
     * @ingroup error
     */
    const std::error_category& cuda_category() noexcept;

    /**
     * @brief Create an error_code from a CUDA error
     * @param err CUDA error code
     * @return std::error_code for the CUDA error
     * @ingroup error
     */
    inline std::error_code make_error_code(
        cudaError_t err, const char* operation = nullptr, const char* file = nullptr, int line = 0, int device = -1, void* stream = nullptr) noexcept {
        return std::error_code(static_cast<int>(err), cuda_category());
    }

    /**
     * @brief Exception thrown when CUDA operations fail
     * @class cuda_exception
     * @ingroup error
     */
    class cuda_exception : public std::system_error {
    public:
        /**
         * @brief Construct a cuda_exception
         * @param err CUDA error code
         * @param operation Name of the operation that failed
         * @param file Source file name
         * @param line Line number
         * @param device Device ID
         * @param stream Stream pointer
         */
        explicit cuda_exception(cudaError_t err, const char* operation = nullptr, const char* file = nullptr, int line = 0, int device = -1, void* stream = nullptr);

        /**
         * @brief Get error information
         * @return cuda_error_info struct with full error context
         */
        [[nodiscard]] cuda_error_info info() const noexcept { return info_; }

    private:
        cuda_error_info info_;
    };

    /**
     * @brief RAII guard for checking CUDA errors
     * @class cuda_error_guard
     * @ingroup error
     *
     * Throws cuda_exception on error; captures the current device ID if not provided.
     */
    class cuda_error_guard {
    public:
        /**
         * @brief Construct a cuda_error_guard
         * @param operation Name of the operation being guarded
         * @param device Device ID (-1 to auto-detect)
         * @param stream Stream pointer (nullptr for default stream)
         * @param file Source file name (typically __FILE__)
         * @param line Line number (typically __LINE__)
         */
        cuda_error_guard(const char* operation, int device = -1, void* stream = nullptr, const char* file = nullptr, int line = 0) noexcept;
        ~cuda_error_guard();

        cuda_error_guard(const cuda_error_guard&) = delete;
        cuda_error_guard& operator=(const cuda_error_guard&) = delete;

        /**
         * @brief Check a CUDA return value
         * @param err CUDA error code to check
         * @throws cuda_exception if err != cudaSuccess
         *
         * @note If an error has already been recorded, subsequent checks are ignored
         */
        void check(cudaError_t err);

        /**
         * @brief Check if no error occurred
         * @return true if all checks passed, false if an error was recorded
         */
        [[nodiscard]] bool ok() const noexcept { return ok_; }

        /**
         * @brief Get error information
         * @return cuda_error_info struct with error context
         */
        [[nodiscard]] const cuda_error_info& info() const noexcept { return info_; }

    private:
        cuda_error_info info_;
        bool ok_ {true};
    };

}  // namespace nova::error
