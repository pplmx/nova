/**
 * @file cublas_error.hpp
 * @brief cuBLAS error handling with structured diagnostics
 * @defgroup cublas_error cuBLAS Error Handling
 * @ingroup error
 */

#pragma once

#include <string>

#include <cublas_v2.h>
#include <system_error>
#include <string_view>

namespace nova::error {

    /**
     * @brief Get the name string for a cuBLAS status code
     * @param status The cuBLAS status code
     * @return Human-readable name string (e.g., "CUBLAS_STATUS_SUCCESS")
     * @ingroup cublas_error
     */
    const char* cublas_status_name(cublasStatus_t status) noexcept;

    /**
     * @brief Information about a cuBLAS error including context
     * @struct cublas_error_info
     * @ingroup cublas_error
     */
    struct cublas_error_info {
        /** @brief The cuBLAS status code */
        cublasStatus_t status;

        /** @brief Name of the operation that failed (e.g., "cublasGemm_v2") */
        const char* operation {nullptr};

        /** @brief Source file where error occurred */
        const char* file {nullptr};

        /** @brief Line number in source file */
        int line {0};

        /**
         * @brief Get formatted error message
         * @return Human-readable error message including operation and error string
         * @ingroup cublas_error
         */
        [[nodiscard]] std::string_view message() const noexcept;

        /**
         * @brief Get recovery hint for this error
         * @return Actionable suggestion for resolving the error
         * @ingroup cublas_error
         */
        [[nodiscard]] std::string_view recovery_hint() const noexcept;
    };

    /**
     * @brief cuBLAS error category for std::error_code integration
     * @class cublas_error_category
     * @ingroup cublas_error
     */
    class cublas_error_category : public std::error_category {
    public:
        /**
         * @brief Returns the name of the category
         * @return "cublas"
         */
        [[nodiscard]] const char* name() const noexcept override { return "cublas"; }

        /**
         * @brief Returns the error message for a given status code
         * @param ev Numeric status code (cublasStatus_t value)
         * @return Human-readable error string
         * @ingroup cublas_error
         */
        [[nodiscard]] std::string message(int ev) const override;

        /**
         * @brief Returns a recovery hint for a given status
         * @param ev Numeric status code (cublasStatus_t value)
         * @return Actionable suggestion for resolving the error
         * @ingroup cublas_error
         */
        [[nodiscard]] std::string_view recovery_hint(int ev) const noexcept;
    };

    /**
     * @brief Get the cuBLAS error category instance
     * @return Reference to the singleton cublas_error_category
     * @ingroup cublas_error
     */
    const std::error_category& cublas_category() noexcept;

    /**
     * @brief Create an error_code from a cuBLAS status
     * @param status cuBLAS status code
     * @return std::error_code for the cuBLAS status
     * @ingroup cublas_error
     */
    inline std::error_code make_error_code(cublasStatus_t status, const char* operation = nullptr, const char* file = nullptr, int line = 0) noexcept {
        return std::error_code(static_cast<int>(status), cublas_category());
    }

    /**
     * @brief Exception thrown when cuBLAS operations fail
     * @class cublas_exception
     * @ingroup cublas_error
     */
    class cublas_exception : public std::system_error {
    public:
        /**
         * @brief Construct a cublas_exception
         * @param status cuBLAS status code
         * @param operation Name of the operation that failed
         * @param file Source file name
         * @param line Line number
         */
        explicit cublas_exception(cublasStatus_t status, const char* operation = nullptr, const char* file = nullptr, int line = 0);

        /**
         * @brief Get error information
         * @return cublas_error_info struct with full error context
         */
        [[nodiscard]] cublas_error_info info() const noexcept { return info_; }

    private:
        cublas_error_info info_;
    };

    /**
     * @brief RAII guard for checking cuBLAS errors
     * @class cublas_error_guard
     * @ingroup cublas_error
     *
     * Captures operation context and throws cublas_exception on error.
     */
    class cublas_error_guard {
    public:
        /**
         * @brief Construct a cublas_error_guard
         * @param operation Name of the operation being guarded
         * @param file Source file name (typically __FILE__)
         * @param line Line number (typically __LINE__)
         */
        cublas_error_guard(const char* operation, const char* file = nullptr, int line = 0) noexcept;
        ~cublas_error_guard();

        cublas_error_guard(const cublas_error_guard&) = delete;
        cublas_error_guard& operator=(const cublas_error_guard&) = delete;

        /**
         * @brief Check a cuBLAS return value
         * @param status cuBLAS status code to check
         * @throws cublas_exception if status != CUBLAS_STATUS_SUCCESS
         *
         * @note If an error has already been recorded, subsequent checks are ignored
         */
        void check(cublasStatus_t status);

        /**
         * @brief Check if no error occurred
         * @return true if all checks passed, false if an error was recorded
         */
        [[nodiscard]] bool ok() const noexcept { return ok_; }

        /**
         * @brief Get error information
         * @return cublas_error_info struct with error context
         */
        [[nodiscard]] const cublas_error_info& info() const noexcept { return info_; }

    private:
        cublas_error_info info_;
        bool ok_ {true};
    };

/**
 * @brief Check a cuBLAS call and throw on error
 * @param call cuBLAS API call to check
 * @def CUBLAS_CHECK
 * @ingroup cublas_error
 */
// device/error.h defines CUBLAS_CHECK with different semantics; yield to it when present.
#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(call)                                                                 \
    do {                                                                                   \
        static_assert(sizeof(#call) > 0, "CUBLAS_CHECK requires a cuBLAS call");           \
        nova::error::cublas_error_guard nova_cublas_err_guard {#call, __FILE__, __LINE__}; \
        nova_cublas_err_guard.check(call);                                                 \
    } while (0)
#endif

}  // namespace nova::error
