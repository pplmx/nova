/**
 * @file preconditioner.hpp
 * @brief Iterative solver preconditioners
 * @defgroup preconditioner Preconditioners
 * @ingroup sparse
 *
 * Provides preconditioners to accelerate iterative solver convergence:
 * - Jacobi (diagonal) preconditioner
 * - ILU(0) incomplete LU factorization
 *
 * Example usage:
 * @code
 * auto jacobi = std::make_unique<JacobiPreconditioner<float>>();  // omega defaults to 1.0
 * GMRES<float> gmres;
 * gmres.set_preconditioner(std::move(jacobi));
 * auto result = gmres.solve(A, b, x);  // solve() calls setup(A) before iterating
 * @endcode
 *
 * @see krylov.hpp For solver implementations
 */

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "cuda/sparse/matrix.hpp"
#include "cuda/sparse/sparse_concepts.hpp"
#include "cuda/memory/buffer.h"
#include "cuda/device/error.h"
#include <memory>
#include <stdexcept>
#include <cmath>
#include <limits>

namespace nova::sparse {

    NOVA_REQUIRE_CPP23_HOST("preconditioner.hpp")

    namespace memory = cuda::memory;

    /**
     * @brief Error for preconditioner operations
     * @class PreconditionerError
     * @ingroup preconditioner
     */
    class PreconditionerError : public std::runtime_error {
    public:
        /** @brief Construct with error message */
        explicit PreconditionerError(const std::string& msg)
            : std::runtime_error(msg) {}
    };

    /**
     * @brief Base class for preconditioners
     * @class Preconditioner
     * @tparam T Element type
     * @ingroup preconditioner
     *
     * Preconditioners transform the linear system Ax = b to a form
     * that converges faster with iterative methods.
     */
    template <SparseScalar T>
    class Preconditioner {
    public:
        virtual ~Preconditioner() = default;

        virtual void setup(const SparseMatrix<T>& A) = 0;

        virtual void apply(const T* in, T* out) = 0;

        virtual void apply(const memory::Buffer<T>& in, memory::Buffer<T>& out) = 0;
    };

    template <SparseScalar T>
    class JacobiPreconditioner : public Preconditioner<T> {
    public:
        explicit JacobiPreconditioner(T omega = T {1.0})
            : omega_(omega) {
            if (omega <= T {0} || omega > T {2}) {
                throw PreconditionerError("JacobiPreconditioner: omega must be in (0, 2], got " + std::to_string(static_cast<double>(omega)));
            }
        }

        void setup(const SparseMatrix<T>& A) override {
            const int n = A.rows();

            diagonal_.resize(n);
            std::vector<T> h_diagonal(n);

            // SparseMatrix accessors return device pointers; stage host copies first.
            std::vector<T> h_values;
            std::vector<int> h_row_offsets;
            std::vector<int> h_col_indices;
            A.copy_to_host(h_values, h_row_offsets, h_col_indices);

            for (int i = 0; i < n; ++i) {
                const int row_start = h_row_offsets[i];
                const int row_end = h_row_offsets[i + 1];
                T diag_val = T {0};

                // Accumulate all duplicate diagonal entries: CSR semantics sum them,
                // and duplicate cancellation must not be mistaken for a valid diagonal.
                for (int idx = row_start; idx < row_end; ++idx) {
                    if (h_col_indices[idx] == i) {
                        diag_val += h_values[idx];
                    }
                }

                if (!std::isfinite(diag_val) || std::abs(diag_val) < std::numeric_limits<T>::epsilon()) {
                    throw PreconditionerError("JacobiPreconditioner: zero, non-finite or near-zero diagonal entry at row " + std::to_string(i)
                                              + ". Consider using a different preconditioner or matrix reordering.");
                }

                h_diagonal[i] = T {1.0} / diag_val;
            }

            diagonal_.copy_from(h_diagonal.data(), n);
        }

        void apply(const T* in, T* out) override {
            const int n = diagonal_.size();
            // in/out are host buffers, but diagonal_ lives on the device.
            std::vector<T> h_diag(n), h_out(n);
            diagonal_.copy_to(h_diag.data(), n);

            for (int i = 0; i < n; ++i) {
                h_out[i] = omega_ * h_diag[i] * in[i];
            }

            std::copy(h_out.begin(), h_out.end(), out);
        }

        void apply(const memory::Buffer<T>& in, memory::Buffer<T>& out) override {
            const int n = diagonal_.size();
            if (in.size() != static_cast<size_t>(n)) {
                throw PreconditionerError("JacobiPreconditioner::apply: input has " + std::to_string(in.size()) + " elements but the diagonal has " + std::to_string(n));
            }
            out.resize(n);

            std::vector<T> h_in(n), h_diag(n), h_out(n);
            in.copy_to(h_in.data(), n);
            diagonal_.copy_to(h_diag.data(), n);

            for (int i = 0; i < n; ++i) {
                h_out[i] = omega_ * h_diag[i] * h_in[i];
            }

            out.copy_from(h_out.data(), n);
        }

        T omega() const { return omega_; }

    private:
        memory::Buffer<T> diagonal_;
        T omega_;
    };

    // ILU(0) is not implemented; every operation throws PreconditionerError.
    // Use JacobiPreconditioner instead.
    template <SparseScalar T>
    class ILUPreconditioner : public Preconditioner<T> {
    public:
        ILUPreconditioner() = default;

        void setup(const SparseMatrix<T>& A) override {
            (void)A;
            throw PreconditionerError(
                "ILUPreconditioner::setup: ILU(0) factorization is not implemented. "
                "Use JacobiPreconditioner instead.");
        }

        void apply(const T* in, T* out) override {
            (void)in;
            (void)out;
            throw PreconditionerError(
                "ILUPreconditioner::apply: ILU(0) triangular solve is not implemented. "
                "Use JacobiPreconditioner instead.");
        }

        void apply(const memory::Buffer<T>& in, memory::Buffer<T>& out) override {
            (void)in;
            (void)out;
            throw PreconditionerError(
                "ILUPreconditioner::apply: ILU(0) triangular solve is not implemented. "
                "Use JacobiPreconditioner instead.");
        }
    };

}  // namespace nova::sparse
