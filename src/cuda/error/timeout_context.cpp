#include "cuda/error/timeout_context.hpp"
#include <utility>

namespace nova::error {

    timeout_context::timeout_context(timeout_context* parent, std::chrono::milliseconds timeout, std::string_view name)
        : parent_(parent) {
        auto& manager = timeout_manager::instance();
        if (!parent || !parent->is_tracked()) {
            id_ = manager.start_operation(name, timeout);
            return;
        }

        // Effective deadline is min(parent deadline, now + timeout); zero inherits the parent.
        const auto now = std::chrono::steady_clock::now();
        auto deadline = manager.get_deadline(parent->id_);
        if (timeout != std::chrono::milliseconds::zero()) {
            const auto own_deadline = now + timeout;
            if (own_deadline < deadline) {
                deadline = own_deadline;
            }
        }
        const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        id_ = manager.start_operation_with_deadline(name, deadline, duration);
    }

    timeout_context::~timeout_context() {
        timeout_manager::instance().end_operation(id_);
    }

    bool timeout_context::is_tracked() const {
        return timeout_manager::instance().is_tracked(id_);
    }

    bool timeout_context::is_expired() const {
        return timeout_manager::instance().is_expired(id_);
    }

    std::chrono::milliseconds timeout_context::remaining() const {
        return timeout_manager::instance().get_remaining(id_);
    }

    void timeout_context::set_deadline_callback(timeout_callback cb) {
        timeout_manager::instance().set_callback(std::move(cb));
    }

    scoped_timeout::scoped_timeout(std::string_view name, std::chrono::milliseconds timeout)
        : ctx_(nullptr, timeout, name) {}

    scoped_timeout::~scoped_timeout() = default;

}  // namespace nova::error
