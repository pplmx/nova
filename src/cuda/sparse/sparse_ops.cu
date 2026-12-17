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

            /// Per-thread cuSPARSE SpMV external workspace.
            ///
            /// The workspace used to be a fresh cuda::memory::Buffer per call: an
            /// allocation and a free per product, the free also synchronising the
            /// device, which is what made the "async" entry points block. The buffer
            /// is reused across calls instead, keyed by (device, stream) so two
            /// streams used from one thread never share a workspace an earlier
            /// product may still read.
            ///
            /// Allocated with cudaMallocAsync on the owning stream and released
            /// the same way when a larger matrix needs more space, so neither
            /// growing nor reusing the workspace waits for the device. Buffers are
            /// deliberately never freed from a thread-exit destructor: CUDA calls
            /// during teardown are unsafe in this tree (reduce.cu uses the same
            /// policy). A context reset leaves the cached pointer unregistered;
            /// the reuse validation below drops that record and allocates again.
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
                        // A cached pointer from a context that has since been reset
                        // answers cudaPointerGetAttributes() with type unregistered
                        // and device -2; tests here call cudaDeviceReset() between
                        // fixtures. Verify before handing it to cuSPARSE.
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
            // Always bind the stream, including nullptr. The previous code skipped
            // nullptr, so a synchronous product after an asynchronous one ran on
            // the asynchronous caller's stream instead of the default stream.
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

            // beta == 0 means y is overwritten, so its incoming contents are irrelevant to
            // the result — but cuSPARSE still reads it. Its vector_scalar_multiply fast path,
            // chosen for small matrices, loads y before scaling it by beta. Passing an
            // uninitialised buffer is harmless for the answer and misleading for any tool that
            // checks for uninitialised reads: compute-sanitizer --tool initcheck reported 22
            // such reads across the sparse suites, all of them here. Clearing y keeps the
            // contract honest.
            if (beta == T {0}) {
                CUDA_CHECK(cudaMemsetAsync(y, 0, static_cast<size_t>(y_size) * sizeof(T), stream));
            }

            size_t buffer_size = 0;
            CUSPARSE_CHECK(cusparseSpMV_bufferSize(
                ctx.handle(), operation, &alpha, descriptors.mat, descriptors.x, &beta, descriptors.y, CusparseTraits<T>::type, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size));

            void* workspace = acquire_spmv_workspace(buffer_size, stream);

            CUSPARSE_CHECK(
                cusparseSpMV(ctx.handle(), operation, &alpha, descriptors.mat, descriptors.x, &beta, descriptors.y, CusparseTraits<T>::type, CUSPARSE_SPMV_ALG_DEFAULT, workspace));

            // cuSPARSE reports a launch failure through the CUDA last-error state as
            // well; observe it here without waiting for the kernel. The synchronous
            // entry points then wait on this operation's stream (not the whole
            // device), preserving their documented guarantee that the result is
            // complete when they return. The async entry points do not wait.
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
        // Reject a mismatched input instead of copying A.cols() elements out of a
        // shorter vector: that read past the host buffer and produced a
        // plausible-looking wrong answer with no error anywhere.
        if (x.size() != static_cast<size_t>(A.cols())) {
            throw std::invalid_argument("spmv: input vector has " + std::to_string(x.size()) + " elements but the matrix has " + std::to_string(A.cols()) + " columns");
        }

        // The output is this function's result, so size it here. Previously the
        // caller had to pre-size y exactly: an empty (or short) one made the
        // cudaMemcpy fail with "invalid argument", and a longer one kept its stale
        // tail past rows().
        y.resize(static_cast<size_t>(A.rows()));

        cuda::memory::Buffer<T> d_x(A.cols());
        cuda::memory::Buffer<T> d_y(A.rows());

        d_x.copy_from(x.data(), static_cast<size_t>(A.cols()));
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
