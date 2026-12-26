/**
 * @file solver_workspace.hpp
 * @brief Workspace management for iterative sparse solvers
 * @defgroup solver_workspace Solver Workspace
 * @ingroup sparse
 *
 * Manages temporary vectors used by iterative solvers (CG, GMRES, BiCGSTAB).
 * Pre-allocates all required workspace to avoid allocation overhead during solve.
 *
 * @see krylov.hpp For solver implementations
 */

#ifndef NOVA_CUDA_SPARSE_SOLVER_WORKSPACE_HPP
#define NOVA_CUDA_SPARSE_SOLVER_WORKSPACE_HPP

#include "solver_errors.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <sstream>
#include <string>
#include <vector>

namespace nova {
    namespace sparse {

        /**
         * @brief Workspace for iterative solvers
         * @class SolverWorkspace
         * @tparam T Element type
         * @ingroup solver_workspace
         *
         * Pre-allocates temporary vectors used by Krylov subspace methods.
         */
        template <typename T>
        class SolverWorkspace {
        public:
            /** @brief Default constructor creates empty workspace */
            SolverWorkspace()
                : size_(0) {}

            /**
             * @brief Construct and allocate workspace
             * @param size Problem size (number of unknowns)
             */
            explicit SolverWorkspace(int size)
                : size_(0) {
                resize(size);
            }

            /**
             * @brief Resize workspace for new problem size
             * @param size Problem size
             */
            void resize(int size) {
                // Negative size would convert to a huge size_t; reject explicitly.
                if (size < 0) {
                    throw std::invalid_argument("SolverWorkspace::resize: size must not be negative");
                }
                if (size == size_) {
                    return;
                }

                // Build all resized copies first so any allocation throw leaves the
                // original vectors and size_ untouched.
                const size_t new_size = static_cast<size_t>(size);
                std::vector<T> new_r(r_);
                new_r.resize(new_size);
                std::vector<T> new_p(p_);
                new_p.resize(new_size);
                std::vector<T> new_Ap(Ap_);
                new_Ap.resize(new_size);
                std::vector<T> new_r_tilde(r_tilde_);
                new_r_tilde.resize(new_size);
                std::vector<T> new_p_hat(p_hat_);
                new_p_hat.resize(new_size);
                std::vector<T> new_s(s_);
                new_s.resize(new_size);
                std::vector<T> new_t(t_);
                new_t.resize(new_size);

                r_.swap(new_r);
                p_.swap(new_p);
                Ap_.swap(new_Ap);
                r_tilde_.swap(new_r_tilde);
                p_hat_.swap(new_p_hat);
                s_.swap(new_s);
                t_.swap(new_t);
                size_ = size;
            }

            void reset() {
                std::fill(r_.begin(), r_.end(), T {0});
                std::fill(p_.begin(), p_.end(), T {0});
                std::fill(Ap_.begin(), Ap_.end(), T {0});
                std::fill(r_tilde_.begin(), r_tilde_.end(), T {0});
                std::fill(p_hat_.begin(), p_hat_.end(), T {0});
                std::fill(s_.begin(), s_.end(), T {0});
                std::fill(t_.begin(), t_.end(), T {0});
            }

            int size() const { return size_; }

            std::vector<T>& r() { return r_; }
            std::vector<T>& p() { return p_; }
            std::vector<T>& Ap() { return Ap_; }
            std::vector<T>& r_tilde() { return r_tilde_; }
            std::vector<T>& p_hat() { return p_hat_; }
            std::vector<T>& s() { return s_; }
            std::vector<T>& t() { return t_; }

            const std::vector<T>& r() const { return r_; }
            const std::vector<T>& p() const { return p_; }
            const std::vector<T>& Ap() const { return Ap_; }
            const std::vector<T>& r_tilde() const { return r_tilde_; }
            const std::vector<T>& p_hat() const { return p_hat_; }
            const std::vector<T>& s() const { return s_; }
            const std::vector<T>& t() const { return t_; }

        private:
            int size_;
            std::vector<T> r_, p_, Ap_;
            std::vector<T> r_tilde_, p_hat_, s_, t_;
        };

    }  // namespace sparse
}  // namespace nova

#endif
