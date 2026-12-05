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

        // The two events are created by throwing calls, and the destructor skips everything when
        // !valid_ -- so a failure between them left the first event owned by nobody. Measured: failing
        // the second creation left one live event. Creation is guarded here instead, so whichever of
        // the three calls throws releases what exists.
        CUDA_CHECK(cudaEventCreate(&start_));
        cudaError_t err = cudaEventCreate(&stop_);
        if (err == cudaSuccess) {
            err = cudaEventRecord(start_, 0);
        }
        if (err != cudaSuccess) {
            cudaEventDestroy(start_);
            start_ = nullptr;
            stop_ = nullptr;
            // Thrown directly, NOT through CUDA_CHECK: the macro expands to
            //     cudaError_t err = err;
            // because its own parameter shadows this local, so the exception carried an
            // indeterminate value instead of the failure that got us here. gcc reports it as
            // "'err' may be used uninitialized" pointing at the macro's throw line.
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
        cudaEventRecord(stop_, 0);
        cudaEventSynchronize(stop_);

        float time_ms = 0.0f;
        cudaEventElapsedTime(&time_ms, start_, stop_);

        profiler_.record_kernel(name_, time_ms);

        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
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

        // start_timer() takes two events and then inserts the timer into a map, and stop_timer() is
        // the only place that destroys them. A failed second create, a failed record, or a
        // std::string/unordered_map allocation that throws bad_alloc therefore leaked what had
        // already been created -- and neither handle was initialised, so cleanup could not tell.
        //
        // The guard owns them until the map insert has taken over.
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

        active_timers_[name] = std::move(timer);
        pending.handed_off = true;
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

        auto& timer = it->second;
        CUDA_CHECK(cudaEventRecord(timer.stop, 0));
        CUDA_CHECK(cudaEventSynchronize(timer.stop));

        float time_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&time_ms, timer.start, timer.stop));

        // record_kernel() takes mutex_ itself, so calling it here deadlocked: this function
        // already holds that lock and std::mutex is not recursive. Measured — start_timer()
        // followed by stop_timer() never returned. The record is appended directly instead,
        // which is what record_kernel does, under the lock this frame already owns.
        kernel_metrics_.push_back({std::string(name), time_ms, 0, 0.0f});

        CUDA_CHECK(cudaEventDestroy(timer.start));
        CUDA_CHECK(cudaEventDestroy(timer.stop));
        active_timers_.erase(it);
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
        float total = 0.0f;
        for (const auto& m : kernel_metrics_) {
            total += m.bandwidth_gbps * (m.time_ms / 1000.0f);
        }
        return total;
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
        kernel_metrics_.clear();
        collective_metrics_.clear();
        active_timers_.clear();
    }

}  // namespace cuda::performance
