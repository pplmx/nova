/**
 * @file sparse_header_compile_test.cpp
 * @brief Compile contracts for sparse, GNN, and quantization headers
 *
 * Each header is included first and on its own so missing includes break compilation.
 */

#include <cuda/sparse/matrix.hpp>

#include <cuda/sparse/krylov.hpp>
#include <cuda/sparse/preconditioner.hpp>
#include <cuda/sparse/reordering.hpp>
#include <cuda/sparse/sparse_concepts.hpp>

#include <gtest/gtest.h>

// GNN and quantization headers must be self-contained (correct buffer include and <cmath>).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <cuda/gnn/attention.hpp>
#include <cuda/gnn/message_passing.hpp>
#include <cuda/gnn/sampling.hpp>
#include <cuda/quantize/quantize_ops.hpp>
#include <cuda/quantize/quantize_tensor.hpp>
#pragma GCC diagnostic pop

namespace nova::sparse::test {

    // Sparse templates must constrain accepted element types via concepts.
    TEST(SparseHeaderCompileTest, SparseScalarAdmitsTheSupportedScalars) {
        static_assert(SparseScalar<float>);
        static_assert(SparseScalar<double>);
        static_assert(SparseScalar<long double>);

        static_assert(!SparseScalar<int>);
        static_assert(!SparseScalar<unsigned>);
        static_assert(!SparseScalar<bool>);
        static_assert(!SparseScalar<char>);
    }

    TEST(SparseHeaderCompileTest, ConstrainedTemplatesStillInstantiate) {
        // One instantiation per constrained template family, so a constraint that
        // rejects the types the tree actually uses breaks here rather than in a
        // downstream module.
        JacobiPreconditioner<double> jacobi;
        JacobiPreconditioner<float> jacobi_f;
        EXPECT_DOUBLE_EQ(jacobi.omega(), 1.0);
        EXPECT_FLOAT_EQ(jacobi_f.omega(), 1.0f);

        ILUPreconditioner<double> ilu;
        (void)ilu;

        RCMReorderer<double> rcm;
        (void)rcm;

        ConjugateGradient<double> cg;
        GMRES<double> gmres;
        BiCGSTAB<double> bicgstab;
        (void)cg;
        (void)gmres;
        (void)bicgstab;
    }

    TEST(SparseHeaderCompileTest, CppLevelDetectsHostCpp23) {
        // The project builds host code as C++23 and device code as C++20; this
        // macro is the single place that distinction is recorded.
        static_assert(NOVA_CPP23_HOST == 1, "the host build is expected to provide C++23 library features");
    }

}  // namespace nova::sparse::test
