#include "cuda/device/cublas_context.h"
#include "cuda/algo/cublas_matmul.h"
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace cuda::algo {

    namespace {

        size_t checked_product(int a, int b, const char* name, const char* entry_point) {
            if (static_cast<size_t>(a) > std::numeric_limits<size_t>::max() / static_cast<size_t>(b)) {
                throw std::invalid_argument(std::string(entry_point) + ": " + name + " element count overflows size_t");
            }
            return static_cast<size_t>(a) * static_cast<size_t>(b);
        }

        template <typename T>
        void validate_matmul_buffers(const memory::Buffer<T>& a, const memory::Buffer<T>& b, const memory::Buffer<T>& c, int m, int n, int k, const char* entry_point) {
            const size_t a_elements = checked_product(m, k, "A (m * k)", entry_point);
            const size_t b_elements = checked_product(k, n, "B (k * n)", entry_point);
            const size_t c_elements = checked_product(m, n, "C (m * n)", entry_point);
            if (a.size() < a_elements || b.size() < b_elements || c.size() < c_elements) {
                throw std::invalid_argument(std::string(entry_point) + ": buffers too small for " + std::to_string(m) + "x" + std::to_string(n) + " = " + std::to_string(m) + "x"
                                            + std::to_string(k) + " * " + std::to_string(k) + "x" + std::to_string(n) + " (need A=" + std::to_string(a_elements)
                                            + ", B=" + std::to_string(b_elements) + ", C=" + std::to_string(c_elements) + " elements)");
            }
            if (a.data() == nullptr || b.data() == nullptr || c.data() == nullptr) {
                throw std::invalid_argument(std::string(entry_point) + ": matrix buffers must be non-null for positive dimensions");
            }
        }

    }  // namespace

    // C = A * B for row-major A(mxk), B(kxn), C(mxn). cuBLAS is column-major, so
    // row-major A reads as A^T and C^T = B^T * A^T is one call with swapped operands,
    // dimensions (n, m, k), lda = n, ldb = k, ldc = m.
    void matrixMultiply(const memory::Buffer<float>& a, const memory::Buffer<float>& b, memory::Buffer<float>& c, int m, int n, int k) {
        if (m <= 0 || n <= 0 || k <= 0) {
            return;
        }
        validate_matmul_buffers(a, b, c, m, n, k, "matrixMultiply");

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
        validate_matmul_buffers(a, b, c, m, n, k, "matrixMultiply");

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
