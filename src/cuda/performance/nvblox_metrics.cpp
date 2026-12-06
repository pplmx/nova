#include <cuda/utility/json_escape.h>
#include <cuda/performance/nvblox_metrics.h>

#include "cuda/device/error.h"

#include <cuda_runtime.h>

#include <cmath>
#include <sstream>
#include <iomanip>

namespace cuda::performance {

    NVBloxMetricsCollector::NVBloxMetricsCollector()
        : initialized_(true) {}

    NVBloxMetricsCollector::~NVBloxMetricsCollector() = default;

    NVBloxMetricsCollector::NVBloxMetricsCollector(NVBloxMetricsCollector&& other) noexcept
        : mutex_(),
          registered_metrics_(std::move(other.registered_metrics_)),
          metric_samples_(std::move(other.metric_samples_)),
          kernel_metrics_(std::move(other.kernel_metrics_)),
          initialized_(other.initialized_) {
        other.initialized_ = false;
    }

    NVBloxMetricsCollector& NVBloxMetricsCollector::operator=(NVBloxMetricsCollector&& other) noexcept {
        if (this != &other) {
            // scoped_lock, not two lock_guards: two lock_guards take the mutexes in the order written,
            // so one thread doing a = std::move(b) and another doing b = std::move(a) each hold the
            // one the other needs and neither can proceed. std::scoped_lock uses std::lock, which
            // orders the acquisitions internally. Measured before the change: a two-thread,
            // 200-round stress with a barrier per round hung until a watchdog fired.
            std::scoped_lock lock(mutex_, other.mutex_);
            registered_metrics_ = std::move(other.registered_metrics_);
            metric_samples_ = std::move(other.metric_samples_);
            kernel_metrics_ = std::move(other.kernel_metrics_);
            initialized_ = other.initialized_;
            other.initialized_ = false;
        }
        return *this;
    }

    void NVBloxMetricsCollector::register_metric(const std::string& name, MetricType type) {
        std::lock_guard<std::mutex> lock(mutex_);
        registered_metrics_[name] = type;
    }

    void NVBloxMetricsCollector::add_sample(const std::string& name, double value) {
        uint64_t timestamp = 0;
        // The two creates used to share a short-circuiting condition. When the second failed the body
        // was skipped, including the cudaEventDestroy(start) inside it, so the first event was never
        // released -- the code tolerated the failure but leaked the success that preceded it. The
        // same shape leaked both events when one of the CUDA_CHECKs in the body threw.
        //
        // A local guard releases whatever was created on every exit, including a throw.
        struct EventPair {
            cudaEvent_t start = nullptr;
            cudaEvent_t stop = nullptr;
            ~EventPair() noexcept {
                if (start != nullptr) {
                    cudaEventDestroy(start);
                }
                if (stop != nullptr) {
                    cudaEventDestroy(stop);
                }
            }
        } events;

        if (cudaEventCreate(&events.start) == cudaSuccess && cudaEventCreate(&events.stop) == cudaSuccess) {
            CUDA_CHECK(cudaEventRecord(events.start));
            CUDA_CHECK(cudaEventRecord(events.stop));
            CUDA_CHECK(cudaEventSynchronize(events.stop));
            float dummy_time_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&dummy_time_ms, events.start, events.stop));
            timestamp = static_cast<uint64_t>(dummy_time_ms * 1e6);
        }

        std::lock_guard<std::mutex> lock(mutex_);
        metric_samples_[name].push_back({value, timestamp});
    }

    void NVBloxMetricsCollector::record_kernel(const KernelMetrics& metrics) {
        std::lock_guard<std::mutex> lock(mutex_);
        kernel_metrics_.push_back(metrics);
    }

    std::vector<KernelMetrics> NVBloxMetricsCollector::get_kernel_metrics() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return kernel_metrics_;
    }

    std::vector<MetricSample> NVBloxMetricsCollector::get_metric_samples(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = metric_samples_.find(name);
        if (it != metric_samples_.end()) {
            return it->second;
        }
        return {};
    }

    std::string NVBloxMetricsCollector::to_json() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"metrics\": {\n";
        bool first_metric = true;
        for (const auto& [name, samples] : metric_samples_) {
            if (!first_metric) {
                oss << ",\n";
            }
            first_metric = false;
            oss << "    \"" << cuda::utility::escape_json_string(name) << "\": [";
            bool first_sample = true;
            for (const auto& sample : samples) {
                if (!first_sample) {
                    oss << ", ";
                }
                first_sample = false;
                oss << "{\"value\": " << std::fixed << std::setprecision(6) << sample.value << ", \"timestamp\": " << sample.timestamp_ns << "}";
            }
            oss << "]";
        }
        oss << "\n  },\n";
        oss << "  \"kernels\": [\n";
        bool first_kernel = true;
        for (const auto& km : kernel_metrics_) {
            if (!first_kernel) {
                oss << ",\n";
            }
            first_kernel = false;
            // Escaped like the CSV writer below already did: km.name comes from record_kernel(),
            // whose KernelMetrics::name is any string a profiler label carries. A quote in it ended
            // the JSON value early, so `gemm"quoted` produced
            //
            //     {"name": "gemm"quoted", "latency_ns": ...}
            //
            // and the document stopped parsing. This is the same omission that was fixed in
            // include/cuda/sparse/roofline.hpp's two writers and in kernel_stats.cpp.
            // The launch geometry is emitted too. KernelMetrics carries block_x/y/z and grid_x/y/z,
            // record_kernel() stores them, and neither exporter wrote them out: measured with
            // block 256x1x1 and grid 1024x1x1, both to_json() and to_csv() contained no field
            // beginning with "block" or "grid". That geometry is the input an occupancy analysis
            // needs -- sm_occupancy is reported next to it and cannot be checked without it -- so a
            // caller who recorded the launch configuration got a report that silently dropped it.
            oss << "    {\"name\": \"" << cuda::utility::escape_json_string(km.name) << "\", " << "\"latency_ns\": " << km.latency_ns << ", "
                << "\"throughput_gflops\": " << std::fixed << std::setprecision(2) << km.throughput_gflops << ", \"sm_occupancy\": " << km.sm_occupancy << ", "
                << "\"arithmetic_intensity\": " << km.arithmetic_intensity << ", " << "\"memory_bandwidth_gbs\": " << km.memory_bandwidth_gbs << ", "
                << "\"block_x\": " << km.block_x << ", \"block_y\": " << km.block_y << ", \"block_z\": " << km.block_z << ", " << "\"grid_x\": " << km.grid_x
                << ", \"grid_y\": " << km.grid_y << ", \"grid_z\": " << km.grid_z << ", " << "\"timestamp_ns\": " << km.timestamp_ns << "}";
        }
        oss << "\n  ]\n";
        oss << "}\n";
        return oss.str();
    }

    std::string NVBloxMetricsCollector::to_csv() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ostringstream oss;
        // The same fields to_json() emits for a kernel, in the same order, plus nothing extra: the
        // two exporters used to disagree (JSON dropped the launch geometry and timestamp_ns, CSV
        // dropped the geometry), so a reader had to know which format answered which question.
        oss << "kernel_name,latency_ns,throughput_gflops,sm_occupancy,arithmetic_intensity,memory_bandwidth_gbs,timestamp_ns,block_x,block_y,block_z,grid_x,grid_y,grid_z\n";
        for (const auto& km : kernel_metrics_) {
            oss << cuda::utility::csv_quote_field(km.name) << "," << km.latency_ns << "," << std::fixed << std::setprecision(2) << km.throughput_gflops << "," << km.sm_occupancy
                << "," << km.arithmetic_intensity << "," << km.memory_bandwidth_gbs << "," << km.timestamp_ns << "," << km.block_x << "," << km.block_y << "," << km.block_z << ","
                << km.grid_x << "," << km.grid_y << "," << km.grid_z << "\n";
        }
        return oss.str();
    }

    void NVBloxMetricsCollector::reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        // reset() restores the collector to a fresh state: clear the registered
        // metric registry as well, otherwise registered_metric_count() keeps
        // accumulating across reset() calls (the collector is a process-wide
        // singleton, so stale registrations leak across test suites and sessions).
        registered_metrics_.clear();
        metric_samples_.clear();
        kernel_metrics_.clear();
    }

    size_t NVBloxMetricsCollector::registered_metric_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return registered_metrics_.size();
    }

    size_t NVBloxMetricsCollector::total_kernel_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return kernel_metrics_.size();
    }

    NVBloxMetricsCollector& NVBloxMetricsCollector::instance() {
        static NVBloxMetricsCollector instance;
        return instance;
    }

    double calculate_arithmetic_intensity(uint64_t flops, size_t bytes_accessed) {
        if (bytes_accessed == 0) {
            return 0.0;
        }
        return static_cast<double>(flops) / static_cast<double>(bytes_accessed);
    }

    double calculate_throughput_gflops(uint64_t flops, uint64_t elapsed_ns) {
        if (elapsed_ns == 0) {
            return 0.0;
        }
        return (static_cast<double>(flops) / 1e9) / (static_cast<double>(elapsed_ns) / 1e9);
    }

    double calculate_memory_bandwidth_gbs(size_t bytes, uint64_t elapsed_ns) {
        if (elapsed_ns == 0) {
            return 0.0;
        }
        return (static_cast<double>(bytes) / 1e9) / (static_cast<double>(elapsed_ns) / 1e9);
    }

}  // namespace cuda::performance
