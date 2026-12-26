#include <cusparse.h>
#include <cuda_runtime.h>
#include <library_types.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "cuda/sparse/matrix.hpp"
#include "cuda/sparse/cusparse_context.hpp"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/device/error.h"

namespace nova::sparse {

    namespace detail {

        namespace {

            /// Per-thread cuSPARSE SpMV external workspace, reused per (device, stream)
            /// so concurrent streams never share a buffer. Allocated and grown with
            /// cudaMallocAsync/cudaFreeAsync on the owning stream, so reuse does not wait
            /// on the device. Never freed at thread exit (CUDA teardown is unsafe); a
            /// context reset is detected by the pointer validation below.
            struct SpmvWorkspace {
                void* data = nullptr;
                size_t bytes = 0;
                int device = -1;
                cudaStream_t stream = nullptr;
            };

            thread_local std::vector<SpmvWorkspace> spmv_workspaces;

            void* acquire_spmv_workspace(size_t required_bytes, cudaStream_t stream) {
                if (required_bytes == 0) {
                    return nullptr;
                }

                int device = 0;
                CUDA_CHECK(cudaGetDevice(&device));

                for (auto& workspace : spmv_workspaces) {
                    if (workspace.device != device || workspace.stream != stream) {
                        continue;
                    }
                    if (workspace.data != nullptr) {
                        // Verify the cached pointer still belongs to this device/context.
                        cudaPointerAttributes attributes {};
                        const cudaError_t status = cudaPointerGetAttributes(&attributes, workspace.data);
                        if (status != cudaSuccess) {
                            (void)cudaGetLastError();
                            workspace.data = nullptr;
                            workspace.bytes = 0;
                        } else if (attributes.type != cudaMemoryTypeDevice || attributes.device != device) {
                            workspace.data = nullptr;
                            workspace.bytes = 0;
                        }
                    }
                    if (workspace.bytes >= required_bytes) {
                        return workspace.data;
                    }

                    void* replacement = nullptr;
                    CUDA_CHECK(cudaMallocAsync(&replacement, required_bytes, stream));
                    if (workspace.data != nullptr) {
                        // Stream-ordered after the products that used the old buffer.
                        CUDA_CHECK(cudaFreeAsync(workspace.data, stream));
                    }
                    workspace.data = replacement;
                    workspace.bytes = required_bytes;
                    return replacement;
                }

                void* data = nullptr;
                CUDA_CHECK(cudaMallocAsync(&data, required_bytes, stream));
                spmv_workspaces.push_back(SpmvWorkspace {data, required_bytes, device, stream});
                return data;
            }

            /// Owns the three cuSPARSE descriptors for one product so an exception
            /// from a checked call in the middle does not leak them.
            class SpmvDescriptors {
            public:
                SpmvDescriptors() = default;
                SpmvDescriptors(const SpmvDescriptors&) = delete;
                SpmvDescriptors& operator=(const SpmvDescriptors&) = delete;
                ~SpmvDescriptors() { release(); }

                cusparseSpMatDescr_t mat = nullptr;
                cusparseDnVecDescr_t x = nullptr;
                cusparseDnVecDescr_t y = nullptr;

                void release() {
                    if (mat != nullptr) {
                        (void)cusparseDestroySpMat(mat);
                        mat = nullptr;
                    }
                    if (x != nullptr) {
                        (void)cusparseDestroyDnVec(x);
                        x = nullptr;
                    }
                    if (y != nullptr) {
                        (void)cusparseDestroyDnVec(y);
                        y = nullptr;
                    }
                }

                void release_checked() {
                    if (mat != nullptr) {
                        const cusparseSpMatDescr_t handle = mat;
                        mat = nullptr;
                        CUSPARSE_CHECK(cusparseDestroySpMat(handle));
                    }
                    if (x != nullptr) {
                        const cusparseDnVecDescr_t handle = x;
                        x = nullptr;
                        CUSPARSE_CHECK(cusparseDestroyDnVec(handle));
                    }
                    if (y != nullptr) {
                        const cusparseDnVecDescr_t handle = y;
                        y = nullptr;
                        CUSPARSE_CHECK(cusparseDestroyDnVec(handle));
                    }
                }
            };

        }  // namespace

        template <typename T>
        struct CusparseTraits;

        template <>
        struct CusparseTraits<float> {
            static constexpr cudaDataType_t type = CUDA_R_32F;
        };

        template <>
        struct CusparseTraits<double> {
            static constexpr cudaDataType_t type = CUDA_R_64F;
        };

        template <typename T>
        void spmv_impl(const SparseMatrix<T>& A, const T* x, T* y, cudaStream_t stream, bool synchronize, cusparseOperation_t operation) {
            auto& ctx = CusparseContext::get();
            // Always bind the stream, including nullptr (the default stream).
            ctx.bind_stream(stream);

            const bool transpose = (operation == CUSPARSE_OPERATION_TRANSPOSE);
            const int x_size = transpose ? A.rows() : A.cols();
            const int y_size = transpose ? A.cols() : A.rows();

            SpmvDescriptors descriptors;

            CUSPARSE_CHECK(cusparseCreateCsr(&descriptors.mat,
                                             A.rows(),
                                             A.cols(),
                                             A.nnz(),
                                             const_cast<int*>(A.row_offsets()),
                                             const_cast<int*>(A.col_indices()),
                                             const_cast<T*>(A.values()),
                                             CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_32I,
                                             CUSPARSE_INDEX_BASE_ZERO,
                                             CusparseTraits<T>::type));

            CUSPARSE_CHECK(cusparseCreateDnVec(&descriptors.x, x_size, const_cast<T*>(x), CusparseTraits<T>::type));

            CUSPARSE_CHECK(cusparseCreateDnVec(&descriptors.y, y_size, y, CusparseTraits<T>::type));

            T alpha = T {1};
            T beta = T {0};

            // beta == 0 overwrites y, but cuSPARSE may read it first; clear it to avoid
            // uninitialised reads.
            if (beta == T {0}) {
                CUDA_CHECK(cudaMemsetAsync(y, 0, static_cast<size_t>(y_size) * sizeof(T), stream));
            }

            size_t buffer_size = 0;
            CUSPARSE_CHECK(cusparseSpMV_bufferSize(
                ctx.handle(), operation, &alpha, descriptors.mat, descriptors.x, &beta, descriptors.y, CusparseTraits<T>::type, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size));

            void* workspace = acquire_spmv_workspace(buffer_size, stream);

            CUSPARSE_CHECK(
                cusparseSpMV(ctx.handle(), operation, &alpha, descriptors.mat, descriptors.x, &beta, descriptors.y, CusparseTraits<T>::type, CUSPARSE_SPMV_ALG_DEFAULT, workspace));

            // Observe a launch failure in CUDA last-error state without waiting.
            // Synchronous entry points wait on this operation's stream; async do not.
            CUDA_CHECK(cudaGetLastError());
            if (synchronize) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            descriptors.release_checked();
        }

    }  // namespace detail

    template <typename T>
    void spmv(const SparseMatrix<T>& A, const T* x, T* y) {
        detail::spmv_impl(A, x, y, nullptr, true, CUSPARSE_OPERATION_NON_TRANSPOSE);
    }

    template <typename T>
    void spmv(const SparseMatrix<T>& A, const std::vector<T>& x, std::vector<T>& y) {
        // Reject mismatched input rather than reading past a shorter vector.
        if (x.size() != static_cast<size_t>(A.cols())) {
            throw std::invalid_argument("spmv: input vector has " + std::to_string(x.size()) + " elements but the matrix has " + std::to_string(A.cols()) + " columns");
        }

        // Snapshot the input if x and y alias: resizing y before reading x can otherwise
        // shrink/destroy the input vector before the device copy reads it.
        std::vector<T> x_snapshot;
        const T* x_data = x.data();
        if (&x == &y) {
            x_snapshot = x;
            x_data = x_snapshot.data();
        }

        // Size the output to A.rows(), discarding any previous contents.
        y.resize(static_cast<size_t>(A.rows()));

        cuda::memory::Buffer<T> d_x(A.cols());
        cuda::memory::Buffer<T> d_y(A.rows());

        d_x.copy_from(x_data, static_cast<size_t>(A.cols()));
        detail::spmv_impl(A, d_x.data(), d_y.data(), nullptr, true, CUSPARSE_OPERATION_NON_TRANSPOSE);
        d_y.copy_to(y.data(), static_cast<size_t>(A.rows()));
    }

    template <typename T>
    void spmv_async(const SparseMatrix<T>& A, const T* x, T* y, cudaStream_t stream) {
        detail::spmv_impl(A, x, y, stream, false, CUSPARSE_OPERATION_NON_TRANSPOSE);
    }

    template <typename T>
    void spmv_transpose(const SparseMatrix<T>& A, const T* x, T* y) {
        detail::spmv_impl(A, x, y, nullptr, true, CUSPARSE_OPERATION_TRANSPOSE);
    }

    template <typename T>
    void spmv_transpose_async(const SparseMatrix<T>& A, const T* x, T* y, cudaStream_t stream) {
        detail::spmv_impl(A, x, y, stream, false, CUSPARSE_OPERATION_TRANSPOSE);
    }

    template void spmv<float>(const SparseMatrix<float>&, const float*, float*);
    template void spmv<double>(const SparseMatrix<double>&, const double*, double*);
    template void spmv<float>(const SparseMatrix<float>&, const std::vector<float>&, std::vector<float>&);
    template void spmv<double>(const SparseMatrix<double>&, const std::vector<double>&, std::vector<double>&);
    template void spmv_async<float>(const SparseMatrix<float>&, const float*, float*, cudaStream_t);
    template void spmv_async<double>(const SparseMatrix<double>&, const double*, double*, cudaStream_t);
    template void spmv_transpose<float>(const SparseMatrix<float>&, const float*, float*);
    template void spmv_transpose<double>(const SparseMatrix<double>&, const double*, double*);
    template void spmv_transpose_async<float>(const SparseMatrix<float>&, const float*, float*, cudaStream_t);
    template void spmv_transpose_async<double>(const SparseMatrix<double>&, const double*, double*, cudaStream_t);

}  // namespace nova::sparse
