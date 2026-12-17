#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "cuda/memory_error/memory_error_handler.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <mutex>
#include <shared_mutex>
#include <iostream>

namespace nova::memory {

    struct DeviceHealthMonitor::Impl {
        std::atomic<bool> running {false};
        std::thread monitor_thread;

        // Read by the monitor thread on every pass and assigned by the setters on any thread. They
        // were plain members, so every set_* call raced the loop using them. TSan reports the
        // callback specifically, because reading and assigning a std::function touch its internal
        // pointers. comm_error_recovery.cpp's equivalent already made its interval atomic and takes
        // its callback under a mutex; this is the same treatment.
        //
        // The interval is stored as a millisecond count because std::chrono::milliseconds is not an
        // atomic-friendly type; the store and the load convert at the edges.
        std::atomic<int64_t> check_interval_ms {5000};
        std::atomic<float> warning_threshold {0.9f};
        std::atomic<float> critical_threshold {0.95f};
        HealthCallback health_callback;
        /// Guards health_callback only; the two thresholds and the interval above are atomic.
        mutable std::mutex callback_mutex;

        std::unordered_map<int, DeviceHealth> health_cache;
        mutable std::shared_mutex cache_mutex;
        std::chrono::steady_clock::time_point start_time;
    };

    DeviceHealthMonitor& DeviceHealthMonitor::instance() {
        // impl_ is a unique_ptr the class never allocated: the constructor is
        // `= default`, so every member dereferenced a null Impl and the first call
        // through any of them crashed. Allocate it here, where the singleton is
        // created and the lifetime is unambiguous.
        static DeviceHealthMonitor monitor;
        // A lambda cannot capture a function-local static by reference, so the
        // object is passed in explicitly instead.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<DeviceHealthMonitor::Impl>();
            return true;
        }(monitor);
        (void)initialized;
        return monitor;
    }

    DeviceHealthMonitor::~DeviceHealthMonitor() {
        stop_monitoring();
    }

    void DeviceHealthMonitor::start_monitoring() {
        if (impl_->running.load()) {
            return;
        }

        impl_->start_time = std::chrono::steady_clock::now();
        impl_->running.store(true);

        impl_->monitor_thread = std::thread([this]() {
            while (impl_->running.load()) {
                int device_count = 0;
                cudaError_t err = cudaGetDeviceCount(&device_count);

                if (err != cudaSuccess) {
                    std::this_thread::sleep_for(std::chrono::milliseconds {impl_->check_interval_ms.load()});
                    continue;
                }

                for (int i = 0; i < device_count; ++i) {
                    DeviceHealth health;
                    health.device_id = i;

                    cudaError_t set_err = cudaSetDevice(i);
                    if (set_err != cudaSuccess) {
                        std::this_thread::sleep_for(std::chrono::milliseconds {impl_->check_interval_ms.load()});
                        continue;
                    }

                    size_t free_mem = 0, total_mem = 0;
                    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) {
                        std::this_thread::sleep_for(std::chrono::milliseconds {impl_->check_interval_ms.load()});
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
                        std::unique_lock lock(impl_->cache_mutex);
                        impl_->health_cache[i] = health;
                    }

                    // Copied under the mutex and invoked outside it, so the assignment in
                    // set_health_callback cannot be read mid-write, and a callback that calls back
                    // into the monitor cannot deadlock on callback_mutex.
                    HealthCallback callback;
                    {
                        std::lock_guard lock(impl_->callback_mutex);
                        callback = impl_->health_callback;
                    }
                    if (callback) {
                        callback(health);
                    }
                }

                std::this_thread::sleep_for(std::chrono::milliseconds {impl_->check_interval_ms.load()});
            }
        });
    }

    void DeviceHealthMonitor::stop_monitoring() {
        impl_->running.store(false);
        if (impl_->monitor_thread.joinable()) {
            impl_->monitor_thread.join();
        }
    }

    DeviceHealthMonitor::DeviceHealth DeviceHealthMonitor::get_health(int device_id) {
        std::shared_lock lock(impl_->cache_mutex);
        if (impl_->health_cache.count(device_id)) {
            return impl_->health_cache.at(device_id);
        }

        // Note is_healthy = false: this record describes a device that was never measured.
        // The field used to be `true` while status_message said "Unknown", so the two halves
        // of one record disagreed, and is_device_healthy() -- which returns this same flag for
        // known devices -- had to special-case the unknown path to answer `false`. A caller
        // reading the struct directly saw "healthy" for a device the monitor had never seen.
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
        // Nothing has been measured for this device, so there is no evidence that it is
        // healthy; reporting `true` here was an unmeasured claim, and it contradicted the
        // sibling query: get_health() answers "Unknown" for the same id. Measured before this
        // change, with monitoring running, ids -1, 8 and 99 all reported healthy:
        //
        //     get_health(-1)          -> msg "Unknown"
        //     is_device_healthy(-1)   -> true
        //
        // `false` is the conservative answer for "not measured" -- a caller that gates work on
        // device health must not proceed on an id the monitor has never seen.
        return false;
    }

    void DeviceHealthMonitor::set_check_interval(std::chrono::milliseconds interval) {
        // The monitor thread sleeps on this value at the end of every pass. Zero or negative makes
        // the sleep a no-op, so the thread busy-polls cudaMemGetInfo on every device as fast as it
        // can -- a monitoring feature that becomes the load it is meant to watch.
        if (interval.count() <= 0) {
            throw std::invalid_argument("set_check_interval: interval must be positive, got " + std::to_string(interval.count()) + " ms");
        }
        impl_->check_interval_ms.store(interval.count());
    }

    void DeviceHealthMonitor::set_memory_threshold(float warning_threshold, float critical_threshold) {
        // The monitor evaluates these in order:
        //     is_healthy = utilization < critical;
        //     if (utilization >= critical) "Critical"
        //     else if (utilization >= warning) "Warning"
        //
        // So warning must stay strictly below critical. With the pair inverted, the Warning branch
        // is unreachable: anything that would warn is already past critical, and a device jumps
        // straight from Healthy to Critical with no intermediate state. Equal values leave no
        // warning band at all. Nothing checked either case; the pair was stored as given.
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
        std::chrono::steady_clock::time_point start_time;

        std::vector<std::function<void(const MemoryError&)>> error_callbacks;
        std::mutex callback_mutex;

        DegradationManager::DegradationLevel degradation_level = DegradationManager::DegradationLevel::Nominal;
    };

    MemoryErrorHandler& MemoryErrorHandler::instance() {
        static MemoryErrorHandler handler;
        // A lambda cannot capture a function-local static by reference, so the
        // object is passed in explicitly instead.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<MemoryErrorHandler::Impl>();
            return true;
        }(handler);
        (void)initialized;
        return handler;
    }

    void MemoryErrorHandler::initialize() {
        impl_->start_time = std::chrono::steady_clock::now();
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

        // Copy the callback out, release the lock, then call it.
        //
        // The callback ran while callback_mutex was held, and register_error_callback() takes the
        // same mutex -- so a callback that unregistered itself deadlocked the calling thread, and
        // a standard non-recursive mutex cannot help. That is a plausible thing for a callback to
        // do: it has just learned the device is failing, and its next move may be to stop being
        // called. A callback that triggers another memory error has the same effect.
        //
        // The list holds at most one callback (register_error_callback replaces rather than
        // appends), so copying it is one function object. Calling into user code outside the lock
        // is the same rule timeout_manager.cpp states for its own callback.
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
            // Passing an empty function is how a caller unregisters. Storing it
            // made the list call bad_function_call on the next error, and because
            // the list only ever grew there was no way to take a callback back.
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
        // get_recommended_tp_degree() computes std::max(1, current - reductions), so a degree of 0
        // or below is not a tensor-parallel group size; storing one makes the recommendation
        // arithmetic start from a value that cannot describe the deployment.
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
        tel.uptime = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - impl_->start_time);
        return tel;
    }

    void MemoryErrorHandler::reset_telemetry() {
        impl_->total_errors.store(0);
        impl_->critical_errors.store(0);
        impl_->recoverable_errors.store(0);
        impl_->reductions_triggered.store(0);
        impl_->peak_memory_usage.store(0);
    }

    CudaErrorDetector& CudaErrorDetector::instance() {
        static CudaErrorDetector detector;
        return detector;
    }

    MemoryErrorCategory CudaErrorDetector::classify_error(cudaError_t error) {
        if (is_allocation_failure(error)) {
            return MemoryErrorCategory::AllocationFailure;
        }
        if (is_peer_access_error(error)) {
            return MemoryErrorCategory::PeerAccessError;
        }
        if (error == cudaErrorMemoryAllocation || error == cudaErrorInitializationError) {
            return MemoryErrorCategory::CudaError;
        }
        return MemoryErrorCategory::CudaError;
    }

    MemoryErrorSeverity CudaErrorDetector::classify_severity(MemoryErrorCategory category, cudaError_t error) {
        if (category == MemoryErrorCategory::MemoryCorruption) {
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
        return is_out_of_memory(error) || error == cudaErrorMemoryAllocation || error == cudaErrorInitializationError;
    }

    bool CudaErrorDetector::is_allocation_failure(cudaError_t error) {
        return is_out_of_memory(error) || error == cudaErrorMemoryAllocation;
    }

    bool CudaErrorDetector::is_out_of_memory(cudaError_t error) {
        return error == cudaErrorLaunchOutOfResources || error == cudaErrorMemoryAllocation;
    }

    bool CudaErrorDetector::is_peer_access_error(cudaError_t error) {
        return error == cudaErrorPeerAccessAlreadyEnabled || error == cudaErrorPeerAccessNotEnabled;
    }

    bool CudaErrorDetector::is_invalid_value(cudaError_t error) {
        return error == cudaErrorInvalidValue || error == cudaErrorInvalidDevice || error == cudaErrorInvalidKernelImage;
    }

    struct DegradationManager::Impl {
        std::atomic<DegradationLevel> level {DegradationLevel::Nominal};
        int base_tp_degree = 1;
        float batch_reduction_factor = 1.0f;
        int recovery_attempts = 0;
    };

    DegradationManager& DegradationManager::instance() {
        static DegradationManager manager;
        // A lambda cannot capture a function-local static by reference, so the
        // object is passed in explicitly instead.
        static const bool initialized = [](auto& instance) {
            instance.impl_ = std::make_unique<DegradationManager::Impl>();
            return true;
        }(manager);
        (void)initialized;
        return manager;
    }

    void DegradationManager::apply_degradation(DegradationLevel level) {
        impl_->level.store(level);
    }

    DegradationManager::DegradationLevel DegradationManager::get_current_level() const {
        return impl_->level.load();
    }

    void DegradationManager::reduce_tensor_parallelism(int device_count) {
        impl_->base_tp_degree = std::max(1, device_count);
        impl_->level.store(DegradationLevel::ReducedTP);
    }

    void DegradationManager::increase_batch_size_reduction(float factor) {
        impl_->batch_reduction_factor *= factor;
        impl_->level.store(DegradationLevel::ReducedBatch);
    }

    void DegradationManager::trigger_cpu_fallback() {
        impl_->level.store(DegradationLevel::CPUFallback);
    }

    bool DegradationManager::can_recover(DegradationLevel level) const {
        return level != DegradationLevel::Abort && level != DegradationLevel::CPUFallback;
    }

    void DegradationManager::attempt_recovery() {
        impl_->recovery_attempts++;
        impl_->level.store(DegradationLevel::Nominal);
    }

    MemoryError CudaErrorDetector::create_error(cudaError_t error, int device_id, size_t attempted_size) {
        // Was declared in the header but never defined, so any caller failed to
        // link. Classify through this detector so the category and severity match
        // the rest of the API.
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
