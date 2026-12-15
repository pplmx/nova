/**
 * @file cusparse_context.hpp
 * @brief cuSPARSE context management
 * @defgroup cusparse_context cuSPARSE Context
 * @ingroup sparse
 *
 * Provides RAII wrapper for cuSPARSE library initialization and handle management.
 *
 * @note Automatically initializes cuSPARSE on construction
 * @warning NOT thread-safe for concurrent use, despite what an earlier version of this
 * note claimed. handle_ and stream_ belong to a process-wide singleton with no lock, and
 * set_stream() and bind_stream() write both; sparse_ops.cu binds its stream before every SpMV.
 * Two threads running SpMV concurrently therefore race, and one can end up issuing its
 * operation on the other's stream. The per-thread SpMV workspace in sparse_ops.cu does not
 * make the shared handle safe to use from several threads at once.
 *
 * Making this thread-safe is not a local edit: a cuSPARSE handle carries stream affinity, so
 * either each thread gets its own handle (extra driver resources) or the stream is never
 * changed and every caller passes its own to cusparseSpMV. Until one of those is done, treat
 * sparse operations as one thread per process.
 */

#pragma once

#include <cusparse.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

/**
 * @brief Check cuSPARSE call and throw on error
 * @param expr cuSPARSE API call
 *
 * @def CUSPARSE_CHECK
 * @ingroup cusparse_context
 */
#define CUSPARSE_CHECK(expr)                                                                         \
    do {                                                                                             \
        cusparseStatus_t status = (expr);                                                            \
        if (status != CUSPARSE_STATUS_SUCCESS) {                                                     \
            throw std::runtime_error("cuSPARSE error: " + std::to_string(static_cast<int>(status))); \
        }                                                                                            \
    } while (0)

namespace nova::sparse::detail {

    /**
     * @brief RAII wrapper for cuSPARSE handle
     * @class CusparseContext
     * @ingroup cusparse_context
     */
    class CusparseContext {
    public:
        static CusparseContext& get();

        cusparseHandle_t handle() { return handle_; }
        cudaStream_t stream() { return stream_; }
        void set_stream(cudaStream_t stream);

        /**
         * @brief Make `stream` the handle's stream and report a cuSPARSE refusal
         *
         * set_stream() ignored cusparseSetStream's status, so a rejected stream left
         * the handle on its previous stream and the following operation ran on the
         * wrong one. Binding through this call keeps stream_ and the handle in sync
         * and throws instead of silently continuing on the old stream.
         */
        void bind_stream(cudaStream_t stream) {
            CUSPARSE_CHECK(cusparseSetStream(handle_, stream));
            stream_ = stream;
        }

        CusparseContext(const CusparseContext&) = delete;
        CusparseContext& operator=(const CusparseContext&) = delete;
        CusparseContext(CusparseContext&&) = delete;
        CusparseContext& operator=(CusparseContext&&) = delete;

    private:
        CusparseContext();
        ~CusparseContext();

        cusparseHandle_t handle_ = nullptr;
        cudaStream_t stream_ = nullptr;
    };

}  // namespace nova::sparse::detail
