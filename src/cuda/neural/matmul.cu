#include "cuda/neural/matmul.h"

#include "cuda/device/error.h"

#include <mutex>
#include <stdexcept>

namespace cuda::neural {

    namespace {
        std::mutex g_handle_mutex;
        cublasHandle_t g_cublas_handle = nullptr;

        cublasHandle_t ensure_handle_locked() {
            if (!g_cublas_handle) {
                CUBLAS_CHECK(cublasCreate(&g_cublas_handle));
            }
            return g_cublas_handle;
        }
    }  // namespace

    cublasHandle_t get_cublas_handle() {
        std::lock_guard<std::mutex> lock(g_handle_mutex);
        return ensure_handle_locked();
    }

    void matmul(const float* A, const float* B, float* C, int m, int n, int k, MatmulOptions options) {
        // The process-wide default handle is shared; serialize its stream binding and
        // GEMM while caller-provided handles remain independent.
        std::unique_lock<std::mutex> default_handle_lock;
        cublasHandle_t handle = options.handle;
        if (handle == nullptr) {
            default_handle_lock = std::unique_lock<std::mutex>(g_handle_mutex);
            handle = ensure_handle_locked();
        }

        // Bind the requested stream and restore the handle's previous stream on every path.
        cudaStream_t previous_stream = nullptr;
        CUBLAS_CHECK(cublasGetStream(handle, &previous_stream));
        CUBLAS_CHECK(cublasSetStream(handle, options.stream));
        struct StreamRestore {
            cublasHandle_t handle;
            cudaStream_t previous;
            ~StreamRestore() { (void)cublasSetStream(handle, previous); }
        } restore {handle, previous_stream};

        float alpha = options.alpha;
        float beta = options.beta;

        // Row-major C[m x n] = opA(A) * opB(B) maps to column-major C^T = opB(B_cm) * opA(A_cm):
        // swap the operands and operations, and use each operand's stored leading dimension.
        const cublasOperation_t op_b = options.trans_b;
        const cublasOperation_t op_a = options.trans_a;
        const int ldb = options.trans_b == CUBLAS_OP_N ? n : k;
        const int lda = options.trans_a == CUBLAS_OP_N ? k : m;
        CUBLAS_CHECK(cublasSgemm(handle, op_b, op_a, n, m, k, &alpha, B, ldb, A, lda, &beta, C, n));
    }

    void matmul_batch(const float* A, const float* B, float* C, int batch_count, int m, int n, int k, MatmulOptions options) {
        std::unique_lock<std::mutex> default_handle_lock;
        cublasHandle_t handle = options.handle;
        if (handle == nullptr) {
            default_handle_lock = std::unique_lock<std::mutex>(g_handle_mutex);
            handle = ensure_handle_locked();
        }

        // Bind the requested stream and restore the handle's previous stream on every path.
        cudaStream_t previous_stream = nullptr;
        CUBLAS_CHECK(cublasGetStream(handle, &previous_stream));
        CUBLAS_CHECK(cublasSetStream(handle, options.stream));
        struct StreamRestore {
            cublasHandle_t handle;
            cudaStream_t previous;
            ~StreamRestore() { (void)cublasSetStream(handle, previous); }
        } restore {handle, previous_stream};

        // Column-major mapping uses swapped operands/operations and stored leading dimensions.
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
            cublasSgemmStridedBatched(handle, options.trans_b, options.trans_a, n, m, k, &alpha, B, ldb, stride_b, A, lda, stride_a, &beta, C, ldc, stride_c, batch_count));
    }

}  // namespace cuda::neural
