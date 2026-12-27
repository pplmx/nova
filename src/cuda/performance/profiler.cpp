#include <cuda/utility/json_escape.h>
#include "cuda/performance/profiler.h"

#include "cuda/device/error.h"

#include <fstream>
#include <mutex>
#include <iomanip>
#include <algorithm>

namespace cuda::performance {

    ScopedTimer::ScopedTimer(const char* name, Profiler& profiler)
        : name_(name),
          profiler_(profiler),
          valid_(false) {
        if (!profiler_.is_enabled()) {
            return;
        }

        // Guard event creation so a failure releases every event already created.
        CUDA_CHECK(cudaEventCreate(&start_));
        cudaError_t err = cudaEventCreate(&stop_);
        if (err == cudaSuccess) {
            err = cudaEventRecord(start_, 0);
        }
        if (err != cudaSuccess) {
            if (start_ != nullptr) {
                (void)cudaEventDestroy(start_);
                start_ = nullptr;
            }
            if (stop_ != nullptr) {
                (void)cudaEventDestroy(stop_);
                stop_ = nullptr;
            }
            // Throw directly: CUDA_CHECK's parameter would shadow this local `err`.
            throw ::cuda::device::CudaException(err, __FILE__, __LINE__);
        }
        valid_ = true;
    }

    ScopedTimer::~ScopedTimer() {
        if (!valid_) {
            return;
        }

        // Not using CUDA_CHECK here: throwing in a destructor is undefined behavior
        // (C++11 destructors default to noexcept). Event cleanup failures are
        // non-critical — the process is likely already in error state if these
        // fail.
        if (cudaEventRecord(stop_, 0) == cudaSuccess && cudaEventSynchronize(stop_) == cudaSuccess) {
            float time_ms = 0.0f;
            if (cudaEventElapsedTime(&time_ms, start_, stop_) == cudaSuccess) {
                // The timer name is caller-owned; report it only when valid.
                profiler_.record_kernel(name_ != nullptr ? name_ : "", time_ms);
            }
        }
        (void)cudaGetLastError();

        if (start_ != nullptr) {
            (void)cudaEventDestroy(start_);
            start_ = nullptr;
        }
        if (stop_ != nullptr) {
            (void)cudaEventDestroy(stop_);
            stop_ = nullptr;
        }
    }

    Profiler& Profiler::instance() {
        static Profiler profiler;
        return profiler;
    }

    void Profiler::start_timer(const char* name) {
        if (!enabled_) {
            return;
        }

        std::lock_guard lock(mutex_);

        // Guard owns the events until the map insert takes over.
        ActiveTimer timer;
        struct PendingEvents {
            ActiveTimer& timer;
            bool handed_off = false;
            ~PendingEvents() noexcept {
                if (!handed_off) {
                    if (timer.start != nullptr) {
                        (void)cudaEventDestroy(timer.start);
                    }
                    if (timer.stop != nullptr) {
                        (void)cudaEventDestroy(timer.stop);
                    }
                }
            }
        } pending {timer};

        CUDA_CHECK(cudaEventCreate(&timer.start));
        CUDA_CHECK(cudaEventCreate(&timer.stop));
        CUDA_CHECK(cudaEventRecord(timer.start, 0));
        timer.cpu_start = std::chrono::steady_clock::now();

        cudaEvent_t replaced_start = nullptr;
        cudaEvent_t replaced_stop = nullptr;
        const auto existing = active_timers_.find(name);
        if (existing != active_timers_.end()) {
            replaced_start = existing->second.start;
            replaced_stop = existing->second.stop;
        }

        active_timers_[name] = timer;
        pending.handed_off = true;

        // Replacing an active timer with the same name must not leak its old events.
        if (replaced_start != nullptr) {
            (void)cudaEventDestroy(replaced_start);
        }
        if (replaced_stop != nullptr) {
            (void)cudaEventDestroy(replaced_stop);
        }
    }

    void Profiler::stop_timer(const char* name) {
        if (!enabled_) {
            return;
        }

        std::lock_guard lock(mutex_);

        auto it = active_timers_.find(name);
        if (it == active_timers_.end()) {
            return;
        }

        ActiveTimer timer = it->second;
        active_timers_.erase(it);

        struct EventPairGuard {
            ActiveTimer& timer;
            ~EventPairGuard() noexcept {
                if (timer.start != nullptr) {
                    (void)cudaEventDestroy(timer.start);
                }
                if (timer.stop != nullptr) {
                    (void)cudaEventDestroy(timer.stop);
                }
            }
        } guard {timer};

        CUDA_CHECK(cudaEventRecord(timer.stop, 0));
        CUDA_CHECK(cudaEventSynchronize(timer.stop));

        float time_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&time_ms, timer.start, timer.stop));

        // Append directly rather than calling record_kernel(), which would re-lock mutex_.
        kernel_metrics_.push_back({std::string(name), time_ms, 0, 0.0f});

        cudaError_t destroy_error = cudaSuccess;
        if (timer.start != nullptr) {
            destroy_error = cudaEventDestroy(timer.start);
            timer.start = nullptr;
        }
        if (timer.stop != nullptr) {
            const cudaError_t stop_error = cudaEventDestroy(timer.stop);
            timer.stop = nullptr;
            if (destroy_error == cudaSuccess) {
                destroy_error = stop_error;
            }
        }
        if (destroy_error != cudaSuccess) {
            throw ::cuda::device::CudaException(destroy_error, __FILE__, __LINE__);
        }
    }

    void Profiler::record_kernel(const char* name, float time_ms) {
        std::lock_guard lock(mutex_);
        kernel_metrics_.push_back({std::string(name), time_ms, 0, 0.0f});
    }

    void Profiler::record_memory_op(const char* name, size_t bytes, float time_ms) {
        std::lock_guard lock(mutex_);

        float bandwidth_gbps = 0.0f;
        if (time_ms > 0.0f) {
            bandwidth_gbps = (bytes / (1e9)) / (time_ms / 1e3);
        }

        kernel_metrics_.push_back({std::string(name), time_ms, bytes, bandwidth_gbps});
    }

    void Profiler::record_collective(const char* name, const char* op_type, float time_ms, int num_ranks) {
        std::lock_guard lock(mutex_);
        collective_metrics_.push_back({std::string(name), std::string(op_type), time_ms, num_ranks});
    }

    std::vector<Profiler::KernelMetrics> Profiler::get_kernel_metrics() const {
        std::lock_guard lock(mutex_);
        return kernel_metrics_;
    }

    std::vector<Profiler::CollectiveMetrics> Profiler::get_collective_metrics() const {
        std::lock_guard lock(mutex_);
        return collective_metrics_;
    }

    float Profiler::get_total_kernel_time() const {
        std::lock_guard lock(mutex_);
        float total = 0.0f;
        for (const auto& m : kernel_metrics_) {
            total += m.time_ms;
        }
        return total;
    }

    float Profiler::get_total_memory_bandwidth() const {
        std::lock_guard lock(mutex_);
        double total_bytes = 0.0;
        double total_time_ms = 0.0;
        for (const auto& m : kernel_metrics_) {
            if (m.bytes_transferred == 0) {
                continue;
            }
            total_bytes += static_cast<double>(m.bytes_transferred);
            if (m.time_ms > 0.0f) {
                total_time_ms += static_cast<double>(m.time_ms);
            }
        }
        if (total_time_ms <= 0.0) {
            return 0.0f;
        }
        return static_cast<float>((total_bytes / 1e9) / (total_time_ms / 1e3));
    }

    float Profiler::get_total_collective_time() const {
        std::lock_guard lock(mutex_);
        float total = 0.0f;
        for (const auto& m : collective_metrics_) {
            total += m.time_ms;
        }
        return total;
    }

    void Profiler::export_json(const std::string& filepath) const {
        std::lock_guard lock(mutex_);

        float total_kernel = 0.0f;
        for (const auto& m : kernel_metrics_) {
            total_kernel += m.time_ms;
        }

        float total_collective = 0.0f;
        for (const auto& m : collective_metrics_) {
            total_collective += m.time_ms;
        }

        std::ofstream out(filepath);
        if (!out) {
            return;
        }

        out << "{\n";
        out << "  \"kernel_metrics\": [\n";
        for (size_t i = 0; i < kernel_metrics_.size(); ++i) {
            const auto& m = kernel_metrics_[i];
            out << "    {\n";
            out << "      \"name\": \"" << cuda::utility::escape_json_string(m.name) << "\",\n";
            out << "      \"time_ms\": " << std::fixed << std::setprecision(3) << m.time_ms << ",\n";
            out << "      \"bytes_transferred\": " << m.bytes_transferred << ",\n";
            out << "      \"bandwidth_gbps\": " << m.bandwidth_gbps << "\n";
            out << "    }" << (i < kernel_metrics_.size() - 1 ? "," : "") << "\n";
        }
        out << "  ],\n";

        out << "  \"collective_metrics\": [\n";
        for (size_t i = 0; i < collective_metrics_.size(); ++i) {
            const auto& m = collective_metrics_[i];
            out << "    {\n";
            out << "      \"name\": \"" << cuda::utility::escape_json_string(m.name) << "\",\n";
            out << "      \"op_type\": \"" << cuda::utility::escape_json_string(m.op_type) << "\",\n";
            out << "      \"time_ms\": " << m.time_ms << ",\n";
            out << "      \"num_ranks\": " << m.num_ranks << "\n";
            out << "    }" << (i < collective_metrics_.size() - 1 ? "," : "") << "\n";
        }
        out << "  ],\n";

        out << "  \"summary\": {\n";
        out << "    \"total_kernel_time_ms\": " << total_kernel << ",\n";
        out << "    \"total_collective_time_ms\": " << total_collective << ",\n";
        out << "    \"kernel_count\": " << kernel_metrics_.size() << ",\n";
        out << "    \"collective_count\": " << collective_metrics_.size() << "\n";
        out << "  }\n";
        out << "}\n";

        out.close();
    }

    void Profiler::reset() {
        std::lock_guard lock(mutex_);
        for (auto& [name, timer] : active_timers_) {
            (void)name;
            if (timer.start != nullptr) {
                (void)cudaEventDestroy(timer.start);
            }
            if (timer.stop != nullptr) {
                (void)cudaEventDestroy(timer.stop);
            }
        }
        kernel_metrics_.clear();
        collective_metrics_.clear();
        active_timers_.clear();
    }

}  // namespace cuda::performance
