/**
 * @file sparse_concepts.hpp
 * @brief Constraints for the scalar type used by the sparse templates
 * @defgroup sparse_concepts Sparse Concepts
 * @ingroup sparse
 *
 * Constrains scalar types to the arithmetic operations the sparse templates
 * require, so unsupported instantiations fail with a clear constraint error.
 *
 * @note Host-only (C++23). The device-reachable sparse headers (matrix.hpp,
 *       cusparse_context.hpp) stay unconstrained because nvcc cannot compile
 *       concepts.
 */

#ifndef NOVA_CUDA_SPARSE_CONCEPTS_HPP
#define NOVA_CUDA_SPARSE_CONCEPTS_HPP

#include <cuda/cpp_level.hpp>

#include <concepts>
#include <type_traits>

namespace nova::sparse {

    NOVA_REQUIRE_CPP23_HOST("sparse_concepts.hpp")

    /**
     * @brief Scalar type an iterative solver or preconditioner can work with
     *
     * Floating-point arithmetic is required by the triangular solves and residual
     * norms; complex types are not supported by the kernels.
     */
    template <typename T>
    concept SparseScalar = std::floating_point<T>;

}  // namespace nova::sparse

#endif  // NOVA_CUDA_SPARSE_CONCEPTS_HPP
