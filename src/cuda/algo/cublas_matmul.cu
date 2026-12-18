#include "cuda/device/cublas_context.h"
#include "cuda/algo/cublas_matmul.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

namespace cuda::algo {

    // C = A * B for row-major A(mxk), B(kxn), C(mxn). cuBLAS is column-major, so
    // row-major A reads as A^T and C^T = B^T * A^T is one call with swapped operands,
    // dimensions (n, m, k), lda = n, ldb = k, ldc = m.
    void matrixMultiply(const memory::Buffer<float>& a, const memory::Buffer<float>& b, memory::Buffer<float>& c, int m, int n, int k) {
        if (m <= 0 || n <= 0 || k <= 0) {
            return;
        }

        device::CublasContext ctx;

        const float alpha = 1.0f;
        const float beta = 0.0f;

        CUBLAS_CHECK(cublasSgemm(ctx.get(),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 /*m=*/n,
                                 /*n=*/m,
                                 /*k=*/k,
                                 &alpha,
                                 b.data(),
                                 /*lda=*/n,
                                 a.data(),
                                 /*ldb=*/k,
                                 &beta,
                                 c.data(),
                                 /*ldc=*/n));
    }

    // Double-precision overload using cublasDgemm.
    void matrixMultiply(const memory::Buffer<double>& a, const memory::Buffer<double>& b, memory::Buffer<double>& c, int m, int n, int k) {
        if (m <= 0 || n <= 0 || k <= 0) {
            return;
        }

        device::CublasContext ctx;

        const double alpha = 1.0;
        const double beta = 0.0;

        // Same row-major/column-major swap as the float overload.
        CUBLAS_CHECK(cublasDgemm(ctx.get(),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 /*m=*/n,
                                 /*n=*/m,
                                 /*k=*/k,
                                 &alpha,
                                 b.data(),
                                 /*lda=*/n,
                                 a.data(),
                                 /*ldb=*/k,
                                 &beta,
                                 c.data(),
                                 /*ldc=*/n));
    }

}  // namespace cuda::algo
