#include "cuda/comm/comm_error_recovery.h"
#include <utility>

#include <random>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#if NOVA_NCCL_ENABLED
#include <nccl.h>
#endif

namespace nova::comm {

    struct HealthMonitor::Impl {
        std::atomic<bool> running {false};
        std::thread monitor_thread;
        std::chrono::seconds timeout_threshold {60};
        /// Milliseconds. Atomic because the monitor thread reads it outside state_mutex
        /// while set_check_interval() writes it under the lock.
        std::atomic<std::chrono::milliseconds::rep> check_interval_ms {1000};
        ErrorCallback error_callback;

        struct CommState {
            cudaStream_t stream;
            std::chrono::steady_clock::time_point last_check;
            bool is_healthy = true;
            bool is_stalled = false;
            int consecutive_not_ready = 0;
        };

        std::unordered_map<void*, CommState> comm_states;
        mutable std::shared_mutex state_mutex;

        int stall_confirmations_required = 3;
    };

    HealthMonitor& HealthMonitor::instance() {
        static HealthMonitor monitor;
        // Pass the function-local static explicitly; a lambda cannot capture it
        // by reference.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<HealthMonitor::Impl>();
            return true;
        }(monitor);
        (void)initialized;
        return monitor;
    }

    HealthMonitor::~HealthMonitor() {
        stop();
    }

    void HealthMonitor::start() {
        if (impl_->running.load()) {
            return;
        }

        impl_->running.store(true);
        impl_->monitor_thread = std::thread([this]() {
            while (impl_->running.load()) {
                // Collect callbacks under the lock, then invoke them after
                // releasing it to avoid self-deadlock if a callback re-enters.
                ErrorCallback callback;
                std::vector<CommError> to_report;
                {
                    // Unique lock: this loop writes every field of CommState, so
                    // a shared lock would race concurrent get_status() readers.
                    std::unique_lock lock(impl_->state_mutex);
                    callback = impl_->error_callback;
                    const auto now = std::chrono::steady_clock::now();
                    for (auto& [comm_id, state] : impl_->comm_states) {
                        (void)comm_id;
                        cudaError_t result = cudaStreamQuery(state.stream);
                        if (result == cudaErrorNotReady) {
                            state.consecutive_not_ready++;
                            const auto elapsed = now - state.last_check;
                            if (elapsed > impl_->timeout_threshold && state.consecutive_not_ready >= impl_->stall_confirmations_required) {
                                if (!state.is_stalled) {
                                    state.is_healthy = false;
                                    state.is_stalled = true;

                                    CommError error;
                                    error.category = ErrorCategory::Timeout;
                                    error.severity = ErrorSeverity::Recoverable;
                                    error.message = "Communicator stalled for " + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(elapsed).count()) + "s ("
                                                    + std::to_string(state.consecutive_not_ready) + " confirmations)";
                                    error.device_id = 0;
                                    error.stream = state.stream;
                                    error.timestamp = now;
                                    to_report.push_back(std::move(error));
                                }
                            }
                        } else if (result == cudaSuccess) {
                            state.last_check = now;
                            state.is_healthy = true;
                            state.is_stalled = false;
                            state.consecutive_not_ready = 0;
                        } else {
                            // Any other query result is a real stream error, not "not ready".
                            const bool report_error = state.is_healthy || state.is_stalled;
                            state.consecutive_not_ready = 0;
                            state.is_stalled = false;
                            if (report_error) {
                                state.is_healthy = false;

                                CommError error;
                                error.category =
                                    (result == cudaErrorInvalidValue || result == cudaErrorInvalidResourceHandle) ? ErrorCategory::InvalidArgument : ErrorCategory::HardwareError;
                                error.severity = ErrorSeverity::Permanent;
                                error.message = std::string("Communicator stream error: ") + cudaGetErrorString(result);
                                error.device_id = 0;
                                error.stream = state.stream;
                                error.timestamp = now;
                                to_report.push_back(std::move(error));
                            }
                        }
                    }
                }
                for (const auto& error : to_report) {
                    if (callback) {
                        callback(error);
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(impl_->check_interval_ms.load()));
            }
        });
    }

    void HealthMonitor::stop() {
        impl_->running.store(false);
        if (impl_->monitor_thread.joinable()) {
            impl_->monitor_thread.join();
        }
    }

    bool HealthMonitor::is_running() const {
        return impl_->running.load();
    }

    void HealthMonitor::register_comm(void* comm_id, cudaStream_t stream) {
        std::unique_lock lock(impl_->state_mutex);
        impl_->comm_states[comm_id] = {stream, std::chrono::steady_clock::now(), true, false};
    }

    void HealthMonitor::unregister_comm(void* comm_id) {
        std::unique_lock lock(impl_->state_mutex);
        impl_->comm_states.erase(comm_id);
    }

    // Every setter below writes a field the monitor thread reads each pass, so
    // all take state_mutex.
    void HealthMonitor::set_timeout_threshold(std::chrono::seconds timeout) {
        std::unique_lock lock(impl_->state_mutex);
        impl_->timeout_threshold = timeout;
    }

    void HealthMonitor::set_check_interval(std::chrono::milliseconds interval) {
        // Keep the interval positive so the monitor does not spin.
        std::unique_lock lock(impl_->state_mutex);
        const auto ms = interval.count() > 0 ? interval.count() : 1;
        impl_->check_interval_ms.store(ms);
    }

    void HealthMonitor::set_stall_confirmations(int count) {
        std::unique_lock lock(impl_->state_mutex);
        impl_->stall_confirmations_required = std::max(1, count);
    }

    void HealthMonitor::set_error_callback(ErrorCallback callback) {
        std::unique_lock lock(impl_->state_mutex);
        impl_->error_callback = std::move(callback);
    }

    std::optional<HealthMonitor::HealthStatus> HealthMonitor::get_status(void* comm_id) const {
        std::shared_lock lock(impl_->state_mutex);
        auto it = impl_->comm_states.find(comm_id);
        if (it == impl_->comm_states.end()) {
            return std::nullopt;
        }

        HealthStatus status;
        status.comm_id = comm_id;
        status.is_healthy = it->second.is_healthy;
        status.is_stalled = it->second.is_stalled;
        status.last_progress = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - it->second.last_check);
        return status;
    }

    RetryHandler& RetryHandler::instance() {
        static RetryHandler handler;
        // Pass the function-local static explicitly; a lambda cannot capture it
        // by reference.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<RetryHandler::State>();
            return true;
        }(handler);
        (void)initialized;
        return handler;
    }

    void RetryHandler::set_config(const RetryConfig& config) {
        impl_->config = config;
    }

    RetryHandler::RetryConfig RetryHandler::get_config() const {
        return impl_->config;
    }

    void RetryHandler::reset_circuit_breaker() {
        impl_->consecutive_failures.store(0);
        impl_->circuit_open.store(false);
    }

    bool RetryHandler::is_circuit_open() const {
        if (!impl_->circuit_open.load()) {
            return false;
        }

        auto elapsed = std::chrono::steady_clock::now() - impl_->circuit_opened_at;
        if (elapsed > impl_->circuit_breaker_window) {
            impl_->circuit_open.store(false);
            impl_->consecutive_failures.store(0);
            return false;
        }

        return true;
    }

    ErrorClassifier& ErrorClassifier::instance() {
        // Stateless: every classification is a pure function of its arguments, so
        // there is nothing to allocate here.
        static ErrorClassifier classifier;
        return classifier;
    }

    ErrorCategory ErrorClassifier::classify_from_nccl(int nccl_result) {
#if NOVA_NCCL_ENABLED
        if (nccl_result == ncclSuccess) {
            return ErrorCategory::Unknown;
        }

        if (nccl_result == ncclUnhandledCudaError) {
            return ErrorCategory::NetworkError;
        }
        if (nccl_result == ncclRemoteError) {
            return ErrorCategory::NetworkError;
        }
        if (nccl_result == ncclInProgress) {
            // Not an error: the operation is still running. Reporting Unknown keeps
            // it out of the retry path.
            return ErrorCategory::Unknown;
        }
        // Only enumerators present in every released nccl.h are used here.
        if (nccl_result == ncclSystemError) {
            // A system error in NCCL is a transport/host-level failure, not a
            // hardware fault; keep it in the network bucket so retry applies.
            return ErrorCategory::NetworkError;
        }
        if (nccl_result == ncclInternalError) {
            return ErrorCategory::InternalError;
        }
        if (nccl_result == ncclInvalidArgument) {
            return ErrorCategory::InvalidArgument;
        }
        if (nccl_result == ncclInvalidUsage) {
            return ErrorCategory::InvalidArgument;
        }
#endif

        return ErrorCategory::Unknown;
    }

    ErrorSeverity ErrorClassifier::classify_severity(ErrorCategory category, const std::string& details) {
        if (is_permanent_error(category)) {
            return ErrorSeverity::Permanent;
        }

        if (category == ErrorCategory::Timeout) {
            if (details.find("intermittent") != std::string::npos) {
                return ErrorSeverity::Transient;
            }
            return ErrorSeverity::Recoverable;
        }

        if (category == ErrorCategory::NetworkError) {
            return ErrorSeverity::Transient;
        }

        return ErrorSeverity::Recoverable;
    }

    bool ErrorClassifier::is_transient_error(ErrorCategory category) const {
        return is_timeout_indicative(category) || is_network_indicative(category);
    }

    bool ErrorClassifier::is_permanent_error(ErrorCategory category) const {
        return category == ErrorCategory::InvalidArgument || category == ErrorCategory::InternalError;
    }

    bool ErrorClassifier::is_timeout_indicative(ErrorCategory category) const {
        return category == ErrorCategory::Timeout;
    }

    bool ErrorClassifier::is_network_indicative(ErrorCategory category) const {
        return category == ErrorCategory::NetworkError;
    }

    std::string ErrorClassifier::get_error_message(ErrorCategory category) const {
        switch (category) {
            case ErrorCategory::Timeout:
                return "Operation timed out";
            case ErrorCategory::NetworkError:
                return "Network communication error";
            case ErrorCategory::HardwareError:
                return "Hardware error detected";
            case ErrorCategory::InvalidArgument:
                return "Invalid argument passed to NCCL";
            case ErrorCategory::InternalError:
                return "Internal NCCL error";
            default:
                return "Unknown error";
        }
    }

    struct CommErrorRecovery::Impl {
        // Point at the singletons immediately so should_retry() and
        // on_comm_error() work before initialize().
        HealthMonitor* health_monitor = &HealthMonitor::instance();
        RetryHandler* retry_handler = &RetryHandler::instance();
        ErrorClassifier* error_classifier = &ErrorClassifier::instance();
        std::chrono::seconds timeout_threshold {60};
        std::atomic<bool> initialized {false};
    };

    CommErrorRecovery& CommErrorRecovery::instance() {
        static CommErrorRecovery recovery;
        // Pass the function-local static explicitly; a lambda cannot capture it
        // by reference.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<CommErrorRecovery::Impl>();
            return true;
        }(recovery);
        (void)initialized;
        return recovery;
    }

    void CommErrorRecovery::initialize() {
        impl_->health_monitor = &HealthMonitor::instance();
        impl_->retry_handler = &RetryHandler::instance();
        impl_->error_classifier = &ErrorClassifier::instance();

        impl_->health_monitor->set_error_callback([this](const CommError& error) { on_comm_error(error); });

        impl_->health_monitor->start();
        impl_->initialized.store(true);
    }

    void CommErrorRecovery::shutdown() {
        // The pointers above refer to never-destroyed singletons, so stopping the
        // monitor is all that is needed; they stay valid for a later initialize().
        if (impl_->health_monitor) {
            impl_->health_monitor->stop();
        }
        impl_->initialized.store(false);
    }

    void CommErrorRecovery::on_comm_error(const CommError& error) {
        if (error.is_recoverable()) {
            impl_->retry_handler->reset_circuit_breaker();
        }
    }

    bool CommErrorRecovery::should_retry(const CommError& error) {
        if (!error.is_recoverable()) {
            return false;
        }

        return impl_->error_classifier->is_transient_error(error.category) || error.severity == ErrorSeverity::Recoverable;
    }

    void CommErrorRecovery::set_timeout_threshold(std::chrono::seconds timeout) {
        impl_->timeout_threshold = timeout;
        if (impl_->health_monitor) {
            impl_->health_monitor->set_timeout_threshold(timeout);
        }
    }

}  // namespace nova::comm
