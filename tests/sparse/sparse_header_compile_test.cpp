/**
 * @file sparse_header_compile_test.cpp
 * @brief Compile contracts for sparse, GNN, and quantization headers
 *
 * These headers are included first and on their own so a missing include inside any
 * of them breaks this translation unit instead of only appearing at an eventual use.
 */

#include <cuda/sparse/matrix.hpp>

#include <cuda/sparse/krylov.hpp>
#include <cuda/sparse/preconditioner.hpp>
#include <cuda/sparse/reordering.hpp>
#include <cuda/sparse/sparse_concepts.hpp>

#include <gtest/gtest.h>

// Same contract for the GNN and quantization headers. Both used to include
// <cuda/memory/buffer.hpp>, a path that does not exist (the real header is
// buffer.h) and whose Buffer type neither of them uses; each also relied on
// math functions without including <cmath>. Neither directory is part of the
// compiled build, so nothing caught it.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <cuda/gnn/attention.hpp>
#include <cuda/gnn/message_passing.hpp>
#include <cuda/gnn/sampling.hpp>
#include <cuda/quantize/quantize_ops.hpp>
#include <cuda/quantize/quantize_tensor.hpp>
#pragma GCC diagnostic pop

namespace nova::sparse::test {

    // The sparse templates used to accept any T and then fail deep inside the
    // implementation: SparseMatrix<std::string> produced six unrelated errors about
    // narrowing and missing operators. The concepts make the requirement part of
    // the interface. These pin which types are accepted, since a concept that is
    // too narrow would silently reject a legitimate instantiation.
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
