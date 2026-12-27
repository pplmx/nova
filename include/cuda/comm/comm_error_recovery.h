#pragma once

#include <algorithm>

#include <cmath>
#include <functional>
#include <type_traits>
#include <memory>
#include <mutex>
#include <random>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#include <atomic>
#include <chrono>
#include <thread>
#include <optional>
#include <cuda_runtime.h>

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace nova::comm {

    enum class ErrorSeverity { Recoverable, Transient, Permanent };

    enum class ErrorCategory { Timeout, NetworkError, HardwareError, InvalidArgument, InternalError, Unknown };

    struct CommError {
        ErrorCategory category;
        ErrorSeverity severity;
        std::string message;
        int device_id;
        cudaStream_t stream;
        std::chrono::steady_clock::time_point timestamp;

        bool is_recoverable() const { return severity == ErrorSeverity::Recoverable || severity == ErrorSeverity::Transient; }
    };

    class HealthMonitor {
    public:
        static HealthMonitor& instance();

        void start();
        void stop();
        bool is_running() const;

        void register_comm(void* comm_id, cudaStream_t stream);
        void unregister_comm(void* comm_id);

        void set_timeout_threshold(std::chrono::seconds timeout);
        void set_check_interval(std::chrono::milliseconds interval);
        void set_stall_confirmations(int count);

        using ErrorCallback = std::function<void(const CommError&)>;
        void set_error_callback(ErrorCallback callback);

        struct HealthStatus {
            void* comm_id;
            bool is_healthy;
            bool is_stalled;
            std::chrono::milliseconds last_progress;
        };

        std::optional<HealthStatus> get_status(void* comm_id) const;

    private:
        HealthMonitor() = default;
        ~HealthMonitor();
        HealthMonitor(const HealthMonitor&) = delete;
        HealthMonitor& operator=(const HealthMonitor&) = delete;

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class RetryHandler {
    public:
        static RetryHandler& instance();

        struct RetryConfig {
            int max_attempts = 3;
            std::chrono::milliseconds initial_delay {100};
            std::chrono::milliseconds max_delay {10000};
            double backoff_multiplier = 2.0;
            bool use_jitter = true;
        };

        struct State {
            RetryConfig config;
            std::atomic<int> consecutive_failures {0};
            std::atomic<bool> circuit_open {false};
            std::chrono::steady_clock::time_point circuit_opened_at;
            std::chrono::seconds circuit_breaker_window {60};
            std::default_random_engine rng {std::random_device {}()};
            mutable std::mutex mutex;

            void record_success() {
                std::lock_guard<std::mutex> lock(mutex);
                consecutive_failures.store(0, std::memory_order_relaxed);
            }

            void record_failure() {
                std::lock_guard<std::mutex> lock(mutex);
                consecutive_failures.fetch_add(1, std::memory_order_relaxed);
                if (consecutive_failures.load(std::memory_order_relaxed) >= 5) {
                    // Publish the timestamp before the flag so a reader cannot see an
                    // open breaker with an epoch-zero timestamp.
                    circuit_opened_at = std::chrono::steady_clock::now();
                    circuit_open.store(true, std::memory_order_release);
                }
            }

            int get_max_attempts() const {
                std::lock_guard<std::mutex> lock(mutex);
                return config.max_attempts;
            }

            bool is_circuit_open() {
                std::lock_guard<std::mutex> lock(mutex);
                if (!circuit_open.load(std::memory_order_acquire)) {
                    return false;
                }
                const auto elapsed = std::chrono::steady_clock::now() - circuit_opened_at;
                if (elapsed > circuit_breaker_window) {
                    circuit_open.store(false, std::memory_order_release);
                    consecutive_failures.store(0, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }

            int get_retry_delay_ms(int attempt) {
                std::lock_guard<std::mutex> lock(mutex);
                const double base_delay = static_cast<double>(config.initial_delay.count());
                const double ceiling = std::max(0.0, static_cast<double>(config.max_delay.count()));

                // Grow in double and clamp before narrowing so large attempts cannot
                // overflow int or turn the delay negative.
                double raw_delay = base_delay;
                if (attempt > 1) {
                    raw_delay *= std::pow(config.backoff_multiplier, static_cast<double>(attempt - 1));
                }
                if (!std::isfinite(raw_delay) || raw_delay > ceiling) {
                    raw_delay = ceiling;
                }
                raw_delay = std::max(0.0, raw_delay);
                int delay = static_cast<int>(std::min(raw_delay, static_cast<double>(std::numeric_limits<int>::max())));

                if (config.use_jitter) {
                    // Subtract a jitter spread downward so the delay never exceeds the ceiling.
                    const int spread = std::max(0, delay / 2);
                    std::uniform_int_distribution<int> dist(0, spread);
                    delay -= dist(rng);
                }

                return delay;
            }
        };

        void set_config(const RetryConfig& config);
        RetryConfig get_config() const;

        template <typename Func>
        auto execute_with_retry(Func&& func, const std::string& operation_name) -> std::invoke_result_t<Func> {
            // Template definitions must be visible at every call site.
            if (is_circuit_open()) {
                throw std::runtime_error("Circuit breaker is open for: " + operation_name);
            }

            const int max_attempts = impl_->get_max_attempts();
            int attempt = 0;
            while (true) {
                try {
                    // Support both void and non-void callables so the retry loop and
                    // circuit-breaker bookkeeping are shared.
                    if constexpr (std::is_void_v<std::invoke_result_t<Func>>) {
                        func();
                        impl_->record_success();
                        return;
                    } else {
                        auto result = func();
                        impl_->record_success();
                        return result;
                    }
                } catch (const std::exception&) {
                    ++attempt;
                    if (attempt >= max_attempts) {
                        impl_->record_failure();
                        throw;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(impl_->get_retry_delay_ms(attempt)));
                }
            }
        }

        void reset_circuit_breaker();
        bool is_circuit_open() const;

    private:
        // State must be complete before the template above uses it.
        RetryHandler() = default;

        std::unique_ptr<State> impl_;
    };

    class ErrorClassifier {
    public:
        static ErrorClassifier& instance();

        ErrorCategory classify_from_nccl(int nccl_result);
        ErrorSeverity classify_severity(ErrorCategory category, const std::string& details);

        bool is_transient_error(ErrorCategory category) const;
        bool is_permanent_error(ErrorCategory category) const;

        std::string get_error_message(ErrorCategory category) const;

    private:
        ErrorClassifier() = default;

        bool is_timeout_indicative(ErrorCategory category) const;
        bool is_network_indicative(ErrorCategory category) const;
    };

    class CommErrorRecovery {
    public:
        static CommErrorRecovery& instance();

        /// Wire this object to the health monitor and start it.
        void initialize();
        void shutdown();

        void on_comm_error(const CommError& error);
        bool should_retry(const CommError& error);

        /// Runs @p func under the retry policy.
        template <typename CollectiveFunc>
        auto wrap_collective(CollectiveFunc&& func, const std::string& operation_name) -> std::invoke_result_t<CollectiveFunc> {
            // Template definitions must be visible at every call site.
            return RetryHandler::instance().execute_with_retry([&func]() { return func(); }, operation_name);
        }

        void set_timeout_threshold(std::chrono::seconds timeout);

    private:
        CommErrorRecovery() = default;

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace nova::comm
