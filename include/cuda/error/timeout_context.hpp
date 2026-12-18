/**
 * @file timeout_context.hpp
 * @brief Hierarchical timeout context management
 * @defgroup timeout_context Hierarchical Timeout Context
 * @ingroup timeout
 */

#pragma once

#include "cuda/error/timeout.hpp"

namespace nova::error {

    /**
     * @brief Hierarchical timeout context with parent deadline propagation
     * @class timeout_context
     * @ingroup timeout_context
     *
     * Child contexts inherit parent deadlines while adding their own timeout.
     * The effective deadline is min(parent_deadline, start_time + timeout).
     */
    class timeout_context {
    public:
        /**
         * @brief Construct a timeout context
         * @param parent Parent context (nullptr for root)
         * @param timeout Additional timeout allowance
         * @param name Operation name used when registering with the manager
         */
        timeout_context(timeout_context* parent, std::chrono::milliseconds timeout, std::string_view name = "child");
        ~timeout_context();

        timeout_context(const timeout_context&) = delete;
        timeout_context& operator=(const timeout_context&) = delete;

        /**
         * @brief Get the operation ID
         * @return Operation identifier, or 0 if the manager refused to track this context
         */
        [[nodiscard]] operation_id id() const noexcept { return id_; }

        /**
         * @brief Whether the manager is actually tracking this context
         *
         * False when start_operation() refused; is_expired() and remaining() are meaningless then.
         */
        [[nodiscard]] bool is_tracked() const;

        /**
         * @brief Check if deadline has passed
         * @return true if past the effective deadline; false also for untracked contexts, so
         *         check is_tracked() first.
         */
        [[nodiscard]] bool is_expired() const;

        /**
         * @brief Get remaining time until deadline, clamped at zero.
         *
         * Use is_expired() and is_tracked() to distinguish expired from untracked.
         */
        [[nodiscard]] std::chrono::milliseconds remaining() const;

        /**
         * @brief Register a callback for deadline expiration, process-wide
         * @param cb Callback invoked when any tracked operation's deadline is reached
         *
         * Not scoped to this context: forwards to timeout_manager::set_callback(), which holds
         * one process-wide callback. A second registration replaces the first.
         */
        void set_deadline_callback(timeout_callback cb);

    private:
        operation_id id_;
        timeout_context* parent_ {nullptr};
    };

    /**
     * @brief RAII wrapper for scoped timeout context
     * @class scoped_timeout
     * @ingroup timeout_context
     *
     * Registers a timeout_context and cleans it up on destruction.
     */
    class [[nodiscard]] scoped_timeout {
    public:
        /**
         * @brief Construct a scoped_timeout
         * @param name Operation name
         * @param timeout Timeout duration
         */
        scoped_timeout(std::string_view name, std::chrono::milliseconds timeout);
        ~scoped_timeout();

        scoped_timeout(const scoped_timeout&) = delete;
        scoped_timeout& operator=(const scoped_timeout&) = delete;

        /**
         * @brief Get the underlying timeout context
         * @return Reference to the timeout_context
         */
        [[nodiscard]] timeout_context& context() noexcept { return ctx_; }

    private:
        timeout_context ctx_;
    };

}  // namespace nova::error
