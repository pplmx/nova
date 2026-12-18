#include "cuda/neural/matmul.h"

#include "cuda/device/error.h"

#include <stdexcept>

namespace cuda::neural {

    namespace {
        cublasHandle_t g_cublas_handle = nullptr;
    }

    cublasHandle_t get_cublas_handle() {
        if (!g_cublas_handle) {
            CUBLAS_CHECK(cublasCreate(&g_cublas_handle));
        }
        return g_cublas_handle;
    }

    void matmul(const float* A, const float* B, float* C, int m, int n, int k, MatmulOptions options) {
        cublasHandle_t handle = options.handle ? options.handle : get_cublas_handle();

        // Restore the shared handle's stream afterwards so callers using no stream
        // are not redirected.
        cublasSetStream(handle, options.stream);
        struct StreamRestore {
            cublasHandle_t handle;
            ~StreamRestore() { (void)cublasSetStream(handle, nullptr); }
        } restore {handle};

        float alpha = options.alpha;
        float beta = options.beta;

        CUBLAS_CHECK(cublasSgemm(handle, options.trans_a, options.trans_b, n, m, k, &alpha, B, n, A, k, &beta, C, n));
    }

    void matmul_batch(const float* A, const float* B, float* C, int batch_count, int m, int n, int k, MatmulOptions options) {
        cublasHandle_t handle = options.handle ? options.handle : get_cublas_handle();

        // Bind and restore the shared handle's stream as recommended in matmul().
        cublasSetStream(handle, options.stream);
        struct StreamRestore {
            cublasHandle_t handle;
            ~StreamRestore() { (void)cublasSetStream(handle, nullptr); }
        } restore {handle};

        // Leading dimensions for row-major inputs passed to column-major cuBLAS.
        int lda = options.trans_a == CUBLAS_OP_N ? k : m;
        int ldb = options.trans_b == CUBLAS_OP_N ? n : k;
        int ldc = n;

        // Contiguously stacked batch matrices: each stride is one full matrix.
        const long long stride_a = static_cast<long long>(m) * k;
        const long long stride_b = static_cast<long long>(k) * n;
        const long long stride_c = static_cast<long long>(m) * n;

        float alpha = options.alpha;
        float beta = options.beta;

        CUBLAS_CHECK(
            cublasSgemmStridedBatched(handle, options.trans_a, options.trans_b, n, m, k, &alpha, B, ldb, stride_b, A, lda, stride_a, &beta, C, ldc, stride_c, batch_count));
    }

}  // namespace cuda::neural
