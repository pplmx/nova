#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "cuda/memory_error/memory_error_handler.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <thread>
#include <mutex>
#include <shared_mutex>
#include <iostream>

namespace nova::memory {

    namespace {
        thread_local const DeviceHealthMonitor* monitor_thread_owner = nullptr;

        int64_t steady_now_ns() {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        size_t query_device_used_memory(int device_id) {
            if (device_id < 0) {
                return 0;
            }
            int previous_device = -1;
            if (cudaGetDevice(&previous_device) != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }
            const bool switched = previous_device != device_id;
            if (switched && cudaSetDevice(device_id) != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }

            size_t free_memory = 0;
            size_t total_memory = 0;
            size_t used_memory = 0;
            if (cudaMemGetInfo(&free_memory, &total_memory) == cudaSuccess && total_memory >= free_memory) {
                used_memory = total_memory - free_memory;
            } else {
                (void)cudaGetLastError();
            }

            if (switched && cudaSetDevice(previous_device) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            return used_memory;
        }

    }  // namespace

    struct DeviceHealthMonitor::Impl {
        std::atomic<bool> running {false};
        std::thread monitor_thread;

        // Lifecycle serialization and join coordination for start/stop_monitoring().
        std::mutex lifecycle_mutex;
        std::condition_variable lifecycle_cv;
        bool joining {false};

        // Wakes the monitor loop promptly when stopped or reconfigured.
        std::mutex wait_mutex;
        std::condition_variable wait_cv;

        // Guarded by wait_mutex (with interval_generation) so sleepers re-read on reconfiguration.
        int64_t check_interval_ms {5000};
        uint64_t interval_generation {0};
        std::atomic<float> warning_threshold {0.9f};
        std::atomic<float> critical_threshold {0.95f};
        HealthCallback health_callback;
        /// Guards health_callback only; thresholds are atomic and the interval is under wait_mutex.
        mutable std::mutex callback_mutex;

        std::unordered_map<int, DeviceHealth> health_cache;
        mutable std::shared_mutex cache_mutex;
    };

    DeviceHealthMonitor& DeviceHealthMonitor::instance() {
        static DeviceHealthMonitor monitor;
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<DeviceHealthMonitor::Impl>();
            return true;
        }(monitor);
        (void)initialized;
        return monitor;
    }

    DeviceHealthMonitor::~DeviceHealthMonitor() {
        if (!impl_) {
            return;
        }
        stop_monitoring();
        std::lock_guard<std::mutex> lock(impl_->lifecycle_mutex);
        if (impl_->monitor_thread.joinable() && impl_->monitor_thread.get_id() == std::this_thread::get_id()) {
            impl_->monitor_thread.detach();
        }
    }

    void DeviceHealthMonitor::start_monitoring() {
        if (monitor_thread_owner == this) {
            return;
        }

        std::unique_lock<std::mutex> lock(impl_->lifecycle_mutex);
        impl_->lifecycle_cv.wait(lock, [this]() { return !impl_->joining; });
        if (impl_->running.load() && impl_->monitor_thread.joinable()) {
            return;
        }

        if (impl_->monitor_thread.joinable()) {
            std::thread stale = std::move(impl_->monitor_thread);
            if (stale.get_id() == std::this_thread::get_id()) {
                stale.detach();
            } else {
                impl_->joining = true;
                lock.unlock();
                stale.join();
                lock.lock();
                impl_->joining = false;
                impl_->lifecycle_cv.notify_all();
            }
        }

        impl_->running.store(true);
        impl_->monitor_thread = std::thread([this]() {
            monitor_thread_owner = this;
            const auto sleep_interval = [this]() {
                // Read the interval under wait_mutex so a concurrent setter cannot update it
                // between our load and the wait, which would lose the wake-up.
                std::unique_lock<std::mutex> wait_lock(impl_->wait_mutex);
                const auto interval = std::chrono::milliseconds {impl_->check_interval_ms};
                const uint64_t generation = impl_->interval_generation;
                impl_->wait_cv.wait_for(wait_lock, interval.count() > 0 ? interval : std::chrono::milliseconds {1}, [this, generation]() {
                    return !impl_->running.load() || impl_->interval_generation != generation;
                });
            };

            while (impl_->running.load()) {
                int device_count = 0;
                cudaError_t err = cudaGetDeviceCount(&device_count);

                if (err != cudaSuccess) {
                    sleep_interval();
                    continue;
                }

                for (int i = 0; i < device_count && impl_->running.load(); ++i) {
                    DeviceHealth health;
                    health.device_id = i;

                    cudaError_t set_err = cudaSetDevice(i);
                    if (set_err != cudaSuccess) {
                        sleep_interval();
                        continue;
                    }

                    size_t free_mem = 0, total_mem = 0;
                    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
                        sleep_interval();
                        continue;
                    }

                    health.memory_used = total_mem - free_mem;
                    health.memory_total = total_mem;

                    float utilization = static_cast<float>(health.memory_used) / total_mem;
                    health.utilization = utilization;

                    health.is_healthy = (utilization < impl_->critical_threshold.load());
                    health.ecc_errors = 0;

                    if (utilization >= impl_->critical_threshold.load()) {
                        health.status_message = "Critical: Memory usage above " + std::to_string(static_cast<int>(utilization * 100)) + "%";
                    } else if (utilization >= impl_->warning_threshold.load()) {
                        health.status_message = "Warning: Memory usage above " + std::to_string(static_cast<int>(utilization * 100)) + "%";
                    } else {
                        health.status_message = "Healthy";
                    }

                    {
                        std::unique_lock cache_lock(impl_->cache_mutex);
                        impl_->health_cache[i] = health;
                    }

                    // Copy under callback_mutex and invoke outside it to allow re-entry.
                    HealthCallback callback;
                    {
                        std::lock_guard callback_lock(impl_->callback_mutex);
                        callback = impl_->health_callback;
                    }
                    if (callback) {
                        try {
                            callback(health);
                        } catch (...) {
                            // A user health callback must not terminate the monitor thread.
                        }
                    }
                }

                if (!impl_->running.load()) {
                    break;
                }
                sleep_interval();
            }
            monitor_thread_owner = nullptr;
        });
    }

    void DeviceHealthMonitor::stop_monitoring() {
        if (!impl_) {
            return;
        }
        const auto request_stop = [this]() {
            {
                std::lock_guard<std::mutex> wait_lock(impl_->wait_mutex);
                impl_->running.store(false);
            }
            impl_->wait_cv.notify_all();
        };

        if (monitor_thread_owner == this) {
            // Cannot join the calling thread; the loop exits after the callback returns.
            request_stop();
            return;
        }

        std::unique_lock<std::mutex> lock(impl_->lifecycle_mutex);
        impl_->lifecycle_cv.wait(lock, [this]() { return !impl_->joining; });
        request_stop();

        std::thread to_join;
        if (impl_->monitor_thread.joinable()) {
            to_join = std::move(impl_->monitor_thread);
            impl_->joining = true;
        }
        if (!to_join.joinable()) {
            return;
        }
        lock.unlock();
        to_join.join();
        lock.lock();
        impl_->joining = false;
        impl_->lifecycle_cv.notify_all();
    }

    DeviceHealthMonitor::DeviceHealth DeviceHealthMonitor::get_health(int device_id) {
        std::shared_lock lock(impl_->cache_mutex);
        if (impl_->health_cache.count(device_id)) {
            return impl_->health_cache.at(device_id);
        }

        // Unknown devices report is_healthy = false, matching the "Unknown" status.
        DeviceHealth health;
        health.device_id = device_id;
        health.is_healthy = false;
        health.memory_used = 0;
        health.memory_total = 0;
        health.utilization = 0.0f;
        health.ecc_errors = 0;
        health.status_message = "Unknown";
        return health;
    }

    bool DeviceHealthMonitor::is_device_healthy(int device_id) const {
        std::shared_lock lock(impl_->cache_mutex);
        if (impl_->health_cache.count(device_id)) {
            return impl_->health_cache.at(device_id).is_healthy;
        }
        // Not measured is not healthy; return false for unknown ids.
        return false;
    }

    void DeviceHealthMonitor::set_check_interval(std::chrono::milliseconds interval) {
        // Zero or negative would busy-poll cudaMemGetInfo.
        if (interval.count() <= 0) {
            throw std::invalid_argument("set_check_interval: interval must be positive, got " + std::to_string(interval.count()) + " ms");
        }
        {
            std::lock_guard<std::mutex> wait_lock(impl_->wait_mutex);
            impl_->check_interval_ms = interval.count();
            ++impl_->interval_generation;
        }
        impl_->wait_cv.notify_all();
    }

    void DeviceHealthMonitor::set_memory_threshold(float warning_threshold, float critical_threshold) {
        // Warning must stay strictly below critical so the Warning band is reachable.
        if (!(warning_threshold >= 0.0f) || !(critical_threshold <= 1.0f)) {
            throw std::invalid_argument("set_memory_threshold: thresholds are fractions of the device, got warning=" + std::to_string(warning_threshold)
                                        + " critical=" + std::to_string(critical_threshold));
        }
        if (warning_threshold >= critical_threshold) {
            throw std::invalid_argument("set_memory_threshold: warning threshold (" + std::to_string(warning_threshold) + ") must be strictly below critical ("
                                        + std::to_string(critical_threshold) + "); otherwise the warning state can never be reported");
        }
        impl_->warning_threshold.store(warning_threshold);
        impl_->critical_threshold.store(critical_threshold);
    }

    void DeviceHealthMonitor::set_health_callback(HealthCallback callback) {
        std::lock_guard lock(impl_->callback_mutex);
        impl_->health_callback = std::move(callback);
    }

    struct MemoryErrorHandler::Impl {
        std::atomic<int> current_tp_degree {1};
        std::atomic<int> total_errors {0};
        std::atomic<int> critical_errors {0};
        std::atomic<int> recoverable_errors {0};
        std::atomic<int> reductions_triggered {0};
        std::atomic<size_t> peak_memory_usage {0};
        std::atomic<int64_t> start_time_ns {steady_now_ns()};

        std::vector<std::function<void(const MemoryError&)>> error_callbacks;
        std::mutex callback_mutex;

        DegradationManager::DegradationLevel degradation_level = DegradationManager::DegradationLevel::Nominal;
    };

    MemoryErrorHandler& MemoryErrorHandler::instance() {
        static MemoryErrorHandler handler;
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<MemoryErrorHandler::Impl>();
            return true;
        }(handler);
        (void)initialized;
        return handler;
    }

    void MemoryErrorHandler::initialize() {
        impl_->start_time_ns.store(steady_now_ns());
        DeviceHealthMonitor::instance().start_monitoring();
    }

    void MemoryErrorHandler::shutdown() {
        DeviceHealthMonitor::instance().stop_monitoring();
    }

    void MemoryErrorHandler::handle_error(const MemoryError& error) {
        impl_->total_errors.fetch_add(1);

        if (error.severity == MemoryErrorSeverity::Critical || error.severity == MemoryErrorSeverity::Fatal) {
            impl_->critical_errors.fetch_add(1);
        } else {
            impl_->recoverable_errors.fetch_add(1);
        }

        if (should_reduce_parallelism(error)) {
            impl_->reductions_triggered.fetch_add(1);
        }

        // Record the observed device usage at the error point; peak_memory_usage is a
        // telemetry high-water mark rather than a placeholder.
        const size_t used_memory = query_device_used_memory(error.device_id);
        if (used_memory > 0) {
            size_t current_peak = impl_->peak_memory_usage.load();
            while (used_memory > current_peak && !impl_->peak_memory_usage.compare_exchange_weak(current_peak, used_memory)) {}
        }

        // Copy the callback out and invoke it outside callback_mutex to allow re-entry.
        std::function<void(const MemoryError&)> callback;
        {
            std::lock_guard lock(impl_->callback_mutex);
            if (!impl_->error_callbacks.empty()) {
                callback = impl_->error_callbacks.front();
            }
        }

        if (callback) {
            callback(error);
        }

        std::cerr << "[MemoryError] " << error.message << " (severity: " << static_cast<int>(error.severity) << ")" << " device: " << error.device_id
                  << " CUDA error: " << error.get_cuda_error_string() << std::endl;
    }

    void MemoryErrorHandler::register_error_callback(std::function<void(const MemoryError&)> callback) {
        std::lock_guard lock(impl_->callback_mutex);
        if (!callback) {
            // An empty callback unregisters.
            impl_->error_callbacks.clear();
            return;
        }
        // One callback at a time: re-registering replaces, so a destroyed
        // listener's lambda cannot outlive it.
        impl_->error_callbacks.clear();
        impl_->error_callbacks.push_back(std::move(callback));
    }

    bool MemoryErrorHandler::should_reduce_parallelism(const MemoryError& error) {
        if (error.severity == MemoryErrorSeverity::Fatal) {
            return true;
        }

        if (error.category == MemoryErrorCategory::AllocationFailure) {
            return true;
        }

        if (error.category == MemoryErrorCategory::ECCError) {
            return true;
        }

        return false;
    }

    bool MemoryErrorHandler::should_fallback_to_cpu(const MemoryError& error) {
        if (error.severity == MemoryErrorSeverity::Fatal) {
            return true;
        }

        if (error.category == MemoryErrorCategory::MemoryCorruption) {
            return true;
        }

        if (impl_->reductions_triggered.load() >= 3) {
            return true;
        }

        return false;
    }

    int MemoryErrorHandler::get_recommended_tp_degree() const {
        int reductions = impl_->reductions_triggered.load();
        int current = impl_->current_tp_degree.load();

        if (reductions == 0) {
            return current;
        }

        return std::max(1, current - reductions);
    }

    void MemoryErrorHandler::set_current_tp_degree(int degree) {
        // Positive degree required; get_recommended_tp_degree() subtracts reductions from it.
        if (degree <= 0) {
            throw std::invalid_argument("set_current_tp_degree: degree must be positive, got " + std::to_string(degree));
        }
        impl_->current_tp_degree.store(degree);
    }

    MemoryErrorHandler::Telemetry MemoryErrorHandler::get_telemetry() const {
        Telemetry tel;
        tel.total_errors = impl_->total_errors.load();
        tel.critical_errors = impl_->critical_errors.load();
        tel.recoverable_errors = impl_->recoverable_errors.load();
        tel.reductions_triggered = impl_->reductions_triggered.load();
        tel.peak_memory_usage = impl_->peak_memory_usage.load();
        const int64_t start_ns = impl_->start_time_ns.load();
        const int64_t elapsed_ns = std::max<int64_t>(0, steady_now_ns() - start_ns);
        tel.uptime = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::nanoseconds {elapsed_ns});
        return tel;
    }

    void MemoryErrorHandler::reset_telemetry() {
        impl_->total_errors.store(0);
        impl_->critical_errors.store(0);
        impl_->recoverable_errors.store(0);
        impl_->reductions_triggered.store(0);
        impl_->peak_memory_usage.store(0);
        impl_->start_time_ns.store(steady_now_ns());
    }

    CudaErrorDetector& CudaErrorDetector::instance() {
        static CudaErrorDetector detector;
        return detector;
    }

    MemoryErrorCategory CudaErrorDetector::classify_error(cudaError_t error) {
        if (is_allocation_failure(error)) {
            return MemoryErrorCategory::AllocationFailure;
        }
        if (error == cudaErrorECCUncorrectable) {
            return MemoryErrorCategory::ECCError;
        }
        if (error == cudaErrorIllegalAddress || error == cudaErrorMisalignedAddress) {
            return MemoryErrorCategory::MemoryCorruption;
        }
        if (is_peer_access_error(error)) {
            return MemoryErrorCategory::PeerAccessError;
        }
        return MemoryErrorCategory::CudaError;
    }

    MemoryErrorSeverity CudaErrorDetector::classify_severity(MemoryErrorCategory category, cudaError_t error) {
        if (category == MemoryErrorCategory::MemoryCorruption) {
            return MemoryErrorSeverity::Fatal;
        }
        if (category == MemoryErrorCategory::ECCError) {
            return MemoryErrorSeverity::Fatal;
        }

        if (category == MemoryErrorCategory::AllocationFailure) {
            if (is_out_of_memory(error)) {
                return MemoryErrorSeverity::Critical;
            }
            return MemoryErrorSeverity::Recoverable;
        }

        if (is_invalid_value(error)) {
            return MemoryErrorSeverity::Warning;
        }

        return MemoryErrorSeverity::Recoverable;
    }

    std::string CudaErrorDetector::get_error_description(cudaError_t error) {
        const char* err_str = cudaGetErrorString(error);
        if (err_str) {
            return std::string(err_str);
        }
        return "Unknown CUDA error";
    }

    bool CudaErrorDetector::is_memory_related(cudaError_t error) {
        return is_out_of_memory(error) || error == cudaErrorMemoryAllocation || error == cudaErrorInitializationError || error == cudaErrorECCUncorrectable
               || error == cudaErrorIllegalAddress || error == cudaErrorMisalignedAddress;
    }

    bool CudaErrorDetector::is_allocation_failure(cudaError_t error) {
        return is_out_of_memory(error) || error == cudaErrorMemoryAllocation;
    }

    bool CudaErrorDetector::is_out_of_memory(cudaError_t error) {
        return error == cudaErrorMemoryAllocation;
    }

    bool CudaErrorDetector::is_peer_access_error(cudaError_t error) {
        return error == cudaErrorPeerAccessAlreadyEnabled || error == cudaErrorPeerAccessNotEnabled;
    }

    bool CudaErrorDetector::is_invalid_value(cudaError_t error) {
        return error == cudaErrorInvalidValue || error == cudaErrorInvalidDevice || error == cudaErrorInvalidKernelImage;
    }

    struct DegradationManager::Impl {
        std::atomic<DegradationLevel> level {DegradationLevel::Nominal};
        std::mutex mutex;
        int base_tp_degree = 1;
        float batch_reduction_factor = 1.0f;
        int recovery_attempts = 0;
    };

    DegradationManager& DegradationManager::instance() {
        static DegradationManager manager;
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<DegradationManager::Impl>();
            return true;
        }(manager);
        (void)initialized;
        return manager;
    }

    void DegradationManager::apply_degradation(DegradationLevel level) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->level.store(level);
    }

    DegradationManager::DegradationLevel DegradationManager::get_current_level() const {
        return impl_->level.load();
    }

    void DegradationManager::reduce_tensor_parallelism(int device_count) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->base_tp_degree = std::max(1, device_count);
        impl_->level.store(DegradationLevel::ReducedTP);
    }

    void DegradationManager::increase_batch_size_reduction(float factor) {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->batch_reduction_factor *= factor;
        impl_->level.store(DegradationLevel::ReducedBatch);
    }

    void DegradationManager::trigger_cpu_fallback() {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->level.store(DegradationLevel::CPUFallback);
    }

    bool DegradationManager::can_recover(DegradationLevel level) const {
        return level != DegradationLevel::Abort && level != DegradationLevel::CPUFallback;
    }

    void DegradationManager::attempt_recovery() {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->recovery_attempts++;
        impl_->level.store(DegradationLevel::Nominal);
    }

    MemoryError CudaErrorDetector::create_error(cudaError_t error, int device_id, size_t attempted_size) {
        // Classify through this detector so category and severity match the rest of the API.
        MemoryError mem_error;
        mem_error.cuda_error = error;
        mem_error.device_id = device_id;
        mem_error.attempted_size = attempted_size;
        mem_error.timestamp = std::chrono::steady_clock::now();
        mem_error.category = classify_error(error);
        mem_error.severity = classify_severity(mem_error.category, error);
        mem_error.message = get_error_description(error);
        return mem_error;
    }

    MemoryError make_memory_error(cudaError_t error, int device_id, size_t attempted_size, MemoryErrorCategory category) {
        MemoryError mem_error;
        mem_error.cuda_error = error;
        mem_error.device_id = device_id;
        mem_error.attempted_size = attempted_size;
        mem_error.category = category;
        mem_error.timestamp = std::chrono::steady_clock::now();

        auto& detector = CudaErrorDetector::instance();
        mem_error.severity = detector.classify_severity(category, error);
        mem_error.message = detector.get_error_description(error);

        return mem_error;
    }

}  // namespace nova::memory
