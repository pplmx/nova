/**
 * @file timeout_context.hpp
 * @brief Hierarchical timeout context management
 * @defgroup timeout_context Hierarchical Timeout Context
 * @ingroup timeout
 *
 * Provides hierarchical timeout tracking where child contexts inherit
 * parent deadlines and can specify additional time allowances.
 *
 * Example usage:
 * @code
 * {
 *     scoped_timeout outer("batch_process", std::chrono::minutes(10));
 *     for (auto& item : batch) {
 *         if (outer.context().is_expired()) break;
 *         process_item(item);  // With inherited deadline context
 *     }
 * }
 * @endcode
 *
 * @see timeout.hpp For basic timeout management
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
         * False when start_operation() refused for hitting max_concurrent_operations. A
         * refused context still answers is_expired() and remaining(); it answers them about an
         * operation that does not exist, so they are meaningless rather than wrong. Check this
         * before acting on either.
         */
        [[nodiscard]] bool is_tracked() const;

        /**
         * @brief Check if deadline has passed
         * @return true if current time exceeds effective deadline; false if this context is
         *         not tracked at all, which reads as "time remains" and must not be trusted
         *         without is_tracked()
         */
        [[nodiscard]] bool is_expired() const;

        /**
         * @brief Get remaining time until deadline
         *
         * Clamped at zero: an expired context reports 0, not a negative remainder. Use
         * is_expired() to distinguish "expired" from "just under a millisecond left", and
         * is_tracked() to distinguish both from "not being tracked".
         */
        [[nodiscard]] std::chrono::milliseconds remaining() const;

        /**
         * @brief Register a callback for deadline expiration, process-wide
         * @param cb Callback invoked when any tracked operation's deadline is reached
         *
         * NOT scoped to this context, despite where it is declared. It forwards to
         * timeout_manager::set_callback(), and the manager holds ONE callback for the whole
         * process, so a second context calling this replaces the first one's callback and the
         * first never runs again.
         *
         * Measured: two contexts with 30 ms deadlines in the same process, each registering its
         * own counter, produced a_calls == 0 and b_calls == 1 after both deadlines passed. The
         * manager then invoked that one callback once per expired operation, so the surviving
         * callback also received the OTHER context's id -- the guard it does on
         * `op_id == id` in the lambda it installs is what keeps that from firing.
         *
         * So: at most one deadline callback can be live per process, and it must decide for
         * itself which operations it cares about. A per-context user callback would need the
         * manager to store one per operation id; that is a change to what the manager owns, not
         * to this forwarder.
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
     * Automatically manages a timeout_context with automatic cleanup.
     * Provides access to the underlying context for deadline checking.
     *
     * Example:
     * @code
     * void processWithDeadline(std::string_view name, auto duration) {
     *     scoped_timeout timer(name, duration);
     *     // Check deadline during processing
     *     if (timer.context().is_expired()) return;
     *     // Continue processing...
     * }
     * @endcode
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
