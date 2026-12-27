#include "cuda/error/timeout.hpp"
#include <utility>

#include <chrono>
#include <cstdio>
#include <thread>

namespace nova::error {

    timeout_manager::timeout_manager() {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::lock_guard<std::mutex> lock(mutex_);
        start_watchdog_locked();
    }

    timeout_manager::~timeout_manager() {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::vector<std::jthread> threads_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_watchdog_locked(threads_to_join);
        }
        threads_to_join.clear();
    }

    timeout_manager& timeout_manager::instance() {
        static timeout_manager instance;
        return instance;
    }

    operation_id timeout_manager::start_operation_locked(std::string_view name,
                                                         std::chrono::steady_clock::time_point start,
                                                         std::chrono::steady_clock::time_point deadline,
                                                         std::chrono::milliseconds timeout_duration) {
        if (operations_.size() >= max_concurrent_) {
            return 0;
        }
        operation_id id = next_id_++;

        operation_context ctx;
        ctx.id = id;
        ctx.name = name;
        ctx.start_time = start;
        ctx.deadline = deadline;
        ctx.timeout_duration = timeout_duration;
        ctx.cancelled = false;

        operations_.emplace(id, std::move(ctx));

        if (watchdog_enabled_ && watchdog_threads_.empty()) {
            start_watchdog_locked();
        }

        return id;
    }

    operation_id timeout_manager::start_operation(std::string_view name, std::chrono::milliseconds timeout) {
        // Serialized with stop/join so a new watchdog cannot start while old threads are exiting.
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::lock_guard<std::mutex> lock(mutex_);

        if (timeout.count() == 0) {
            timeout = default_timeout_;
        }
        const auto now = std::chrono::steady_clock::now();
        return start_operation_locked(name, now, now + timeout, timeout);
    }

    operation_id timeout_manager::start_operation_with_deadline(std::string_view name, std::chrono::steady_clock::time_point deadline, std::chrono::milliseconds timeout_duration) {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = std::chrono::steady_clock::now();
        return start_operation_locked(name, now, deadline, timeout_duration);
    }

    void timeout_manager::update_timeout(operation_id id, std::chrono::milliseconds new_timeout) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = operations_.find(id);
        if (it != operations_.end()) {
            it->second.deadline = std::chrono::steady_clock::now() + new_timeout;
            it->second.timeout_duration = new_timeout;
            // A changed deadline is a fresh timeout window, so allow the callback to fire again.
            it->second.notified = false;
        }
    }

    void timeout_manager::cancel_operation(operation_id id) {
        // Cancellation releases the slot immediately; is_cancelled() reports true for
        // both a cancelled entry and an untracked id.
        timeout_callback callback;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = operations_.find(id);
            if (it == operations_.end()) {
                return;
            }
            it->second.cancelled = true;
            operations_.erase(it);
            callback = callback_;
        }
        if (callback) {
            callback(id, make_timeout_error(timeout_error_code::timeout_cancelled));
        }
    }

    void timeout_manager::end_operation(operation_id id) {
        std::lock_guard<std::mutex> lock(mutex_);
        operations_.erase(id);
    }

    std::chrono::milliseconds timeout_manager::get_remaining(operation_id id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = operations_.find(id);
        if (it == operations_.end()) {
            return std::chrono::milliseconds {0};
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= it->second.deadline) {
            return std::chrono::milliseconds {0};
        }
        return std::chrono::duration_cast<std::chrono::milliseconds>(it->second.deadline - now);
    }

    std::chrono::steady_clock::time_point timeout_manager::get_deadline(operation_id id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = operations_.find(id);
        if (it == operations_.end()) {
            return std::chrono::steady_clock::time_point::min();
        }
        return it->second.deadline;
    }

    bool timeout_manager::is_expired(operation_id id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = operations_.find(id);
        if (it == operations_.end()) {
            return false;
        }
        return std::chrono::steady_clock::now() > it->second.deadline;
    }

    bool timeout_manager::is_tracked(operation_id id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return operations_.find(id) != operations_.end();
    }

    bool timeout_manager::is_cancelled(operation_id id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = operations_.find(id);
        if (it == operations_.end()) {
            return true;
        }
        return it->second.cancelled;
    }

    void timeout_manager::set_callback(timeout_callback cb) {
        std::lock_guard<std::mutex> lock(mutex_);
        callback_ = std::move(cb);
    }

    void timeout_manager::set_config(const timeout_config& config) {
        // Hold the lifecycle lock across the join: check_timeouts() only needs mutex_, which
        // is released before joining, and no new watchdog may start until the old one is gone.
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::vector<std::jthread> threads_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            default_timeout_ = config.default_timeout;
            max_concurrent_ = config.max_concurrent_operations;
            watchdog_interval_ms_ = config.watchdog_interval.count();
            watchdog_enabled_ = config.watchdog_enabled;

            if (config.watchdog_enabled) {
                if (watchdog_threads_.empty()) {
                    start_watchdog_locked();
                } else {
                    wake_watchdog();
                }
            } else {
                stop_watchdog_locked(threads_to_join);
            }
        }
        threads_to_join.clear();
    }

    timeout_config timeout_manager::get_config() const {
        std::lock_guard<std::mutex> lock(mutex_);
        timeout_config config;
        config.default_timeout = default_timeout_;
        config.watchdog_interval = std::chrono::milliseconds {watchdog_interval_ms_.load()};
        config.watchdog_enabled = watchdog_enabled_;
        config.max_concurrent_operations = max_concurrent_;
        return config;
    }

    size_t timeout_manager::active_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return operations_.size();
    }

    void timeout_manager::reset() {
        // Hold the lifecycle lock so the default enabled flag is not exposed and no new
        // watchdog starts until the old thread has exited and been joined.
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::vector<std::jthread> threads_to_join;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_watchdog_locked(threads_to_join);
        }
        // Join after releasing mutex_; check_timeouts() takes it before exiting.
        threads_to_join.clear();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            operations_.clear();
            callback_ = nullptr;
            const timeout_config defaults;
            default_timeout_ = defaults.default_timeout;
            watchdog_interval_ms_ = defaults.watchdog_interval.count();
            max_concurrent_ = defaults.max_concurrent_operations;
            watchdog_enabled_ = defaults.watchdog_enabled;
        }
    }

    void timeout_manager::start_watchdog_locked() {
        watchdog_running_.store(true);
        watchdog_threads_.emplace_back([this]() { watchdog_loop(); });
    }

    void timeout_manager::stop_watchdog_locked(std::vector<std::jthread>& threads_to_join) {
        {
            std::lock_guard<std::mutex> wait_lock(watchdog_wait_mutex_);
            watchdog_running_.store(false);
        }
        watchdog_wait_cv_.notify_all();
        threads_to_join.swap(watchdog_threads_);
    }

    void timeout_manager::wake_watchdog() {
        { std::lock_guard<std::mutex> wait_lock(watchdog_wait_mutex_); }
        watchdog_wait_cv_.notify_all();
    }

    void timeout_manager::watchdog_loop() {
        while (watchdog_running_.load()) {
            check_timeouts();
            auto interval = std::chrono::milliseconds(watchdog_interval_ms_.load());
            if (interval.count() <= 0) {
                interval = std::chrono::milliseconds {1};
            }
            std::unique_lock<std::mutex> wait_lock(watchdog_wait_mutex_);
            if (!watchdog_running_.load()) {
                break;
            }
            watchdog_wait_cv_.wait_for(wait_lock, interval);
        }
    }

    void timeout_manager::check_timeouts() {
        // Collect expired operations under the lock, then call back without it.
        std::vector<operation_id> expired;
        timeout_callback callback;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto now = std::chrono::steady_clock::now();

            for (const auto& [id, ctx] : operations_) {
                if (!ctx.cancelled && !ctx.notified && now > ctx.deadline) {
                    expired.push_back(id);
                }
            }
            // Mark before releasing so later passes do not re-report these operations.
            for (const auto& id : expired) {
                operations_.at(id).notified = true;
            }
            callback = callback_;
        }

        if (!callback) {
            return;
        }
        for (const auto& id : expired) {
            try {
                callback(id, make_timeout_error(timeout_error_code::operation_timed_out));
            } catch (...) {
                // A callback exception must not terminate the watchdog thread.
            }
        }
    }

    timeout_guard::timeout_guard(std::string_view name, std::chrono::milliseconds timeout)
        : id_(timeout_manager::instance().start_operation(name, timeout)) {}

    timeout_guard::~timeout_guard() {
        if (active_) {
            timeout_manager::instance().end_operation(id_);
        }
    }

    timeout_guard::timeout_guard(timeout_guard&& other) noexcept
        : id_(other.id_),
          active_(other.active_) {
        other.active_ = false;
    }

    timeout_guard& timeout_guard::operator=(timeout_guard&& other) noexcept {
        if (this != &other) {
            if (active_) {
                timeout_manager::instance().end_operation(id_);
            }
            id_ = other.id_;
            active_ = other.active_;
            other.active_ = false;
        }
        return *this;
    }

    bool timeout_guard::is_expired() const {
        return timeout_manager::instance().is_expired(id_);
    }

    std::chrono::milliseconds timeout_guard::remaining() const {
        return timeout_manager::instance().get_remaining(id_);
    }

    void timeout_guard::cancel() {
        if (active_) {
            timeout_manager::instance().cancel_operation(id_);
            active_ = false;
        }
    }

    void timeout_guard::extend(std::chrono::milliseconds additional) {
        const auto current = timeout_manager::instance().get_remaining(id_);
        timeout_manager::instance().update_timeout(id_, current + additional);
    }

}  // namespace nova::error
