#include <cuda/performance/bandwidth/cache_analyzer.h>

#include <cuda_runtime.h>

#include <sstream>
#include <iomanip>

namespace cuda::performance::bandwidth {

    CacheAnalyzer::CacheAnalyzer() {
        available_ = check_cupti_availability();
        if (!available_) {
            error_message_ = "CUPTI not available for cache analysis";
        }
    }

    CacheMetrics CacheAnalyzer::analyze(int device_id) {
        CacheMetrics metrics;

        if (!available_) {
            metrics.error_message = error_message_;
            return metrics;
        }

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            metrics.error_message = "Failed to get device properties";
            return metrics;
        }

        // Cache hit rates require CUPTI; do not report fabricated literals as measurements.
        metrics.available = false;
        metrics.error_message = "cache hit rates require CUPTI, which this build does not use";

        return metrics;
    }

    CacheMetrics CacheAnalyzer::analyze_kernel(const std::string& kernel_name, int device_id) {
        CacheMetrics metrics;

        if (!available_) {
            metrics.error_message = error_message_;
            return metrics;
        }

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
            (void)cudaGetLastError();
            metrics.error_message = "Failed to get device properties";
            return metrics;
        }

        // Per-kernel hit rates require CUPTI; do not derive fabricated values from the name.
        (void)kernel_name;
        (void)device_id;
        metrics.available = false;
        metrics.error_message =
            "per-kernel cache hit rates require CUPTI, which this build "
            "does not use";

        return metrics;
    }

    bool CacheAnalyzer::is_available() const {
        return available_;
    }

    std::string CacheAnalyzer::get_error_message() const {
        return error_message_;
    }

    bool CacheAnalyzer::check_cupti_availability() {
        // This build does not link against or call CUPTI.
        return false;
    }

    BandwidthAnalysis::BandwidthAnalysis()
        : roofline_(std::make_unique<RooflineModel>()),
          tracker_(std::make_unique<BandwidthUtilizationTracker>()) {}

    BandwidthAnalysis::~BandwidthAnalysis() = default;

    void BandwidthAnalysis::set_roofline_peak_flops(double fp64, double fp32, double fp16) {
        // Update the model that produces the reported peaks.
        if (roofline_) {
            DevicePeaks peaks = roofline_->peaks();
            peaks.fp64_gflops = fp64;
            peaks.fp32_gflops = fp32;
            peaks.fp16_gflops = fp16;
            roofline_->set_peaks(peaks);
        }
    }

    void BandwidthAnalysis::set_roofline_peak_bandwidth(double hbm_gbs) {
        if (roofline_) {
            DevicePeaks peaks = roofline_->peaks();
            peaks.hbm_bandwidth_gbs = hbm_gbs;
            roofline_->set_peaks(peaks);
        }
        if (tracker_) {
            // Keep the tracker's peaks consistent with the model's.
            tracker_->set_peak_bandwidth(hbm_gbs, hbm_gbs, hbm_gbs);
        }
    }

    void BandwidthAnalysis::add_kernel_sample(const std::string& name, uint64_t flops, size_t bytes, uint64_t elapsed_ns) {
        if (roofline_) {
            roofline_->add_point(name, flops, bytes, elapsed_ns);
        }
    }

    void BandwidthAnalysis::add_bandwidth_sample(double bandwidth_gbs, size_t bytes, uint64_t elapsed_ns) {
        if (tracker_) {
            tracker_->add_sample(bandwidth_gbs, bytes, elapsed_ns);
        }
    }

    std::string BandwidthAnalysis::generate_roofline_json() const {
        if (!roofline_) {
            return "{}";
        }
        return roofline_->to_json();
    }

    std::string BandwidthAnalysis::generate_bandwidth_json() const {
        if (!tracker_) {
            return "{}";
        }
        return tracker_->to_json();
    }

    std::string BandwidthAnalysis::get_report() const {
        std::ostringstream oss;
        oss << "Bandwidth Analysis Report\n";
        oss << "=========================\n\n";

        oss << "Roofline Model:\n";
        if (roofline_) {
            const auto& peaks = roofline_->peaks();
            oss << "  Peak FP64: " << std::fixed << std::setprecision(1) << peaks.fp64_gflops << " GFLOPS\n";
            oss << "  Peak FP32: " << peaks.fp32_gflops << " GFLOPS\n";
            oss << "  Peak Bandwidth: " << peaks.hbm_bandwidth_gbs << " GB/s\n";
            oss << "  Ridge Point: " << std::fixed << std::setprecision(2) << roofline_->ridge_point() << " FLOP/Byte\n";
            oss << "  Points: " << roofline_->point_count() << "\n";

            auto memory_bound = roofline_->get_memory_bound_points();
            auto compute_bound = roofline_->get_compute_bound_points();
            oss << "  Memory-bound: " << memory_bound.size() << " kernels\n";
            oss << "  Compute-bound: " << compute_bound.size() << " kernels\n";
        }

        oss << "\nBandwidth Utilization:\n";
        if (tracker_) {
            oss << "  Average: " << std::fixed << std::setprecision(2) << tracker_->average_bandwidth_gbs() << " GB/s\n";
            oss << "  Peak: " << tracker_->peak_bandwidth_gbs() << " GB/s\n";
            oss << "  Utilization: " << tracker_->utilization_percent() << "%\n";
            oss << "  Samples: " << tracker_->sample_count() << "\n";

            if (tracker_->has_low_utilization_warning()) {
                oss << "  WARNING: Low utilization detected (" << tracker_->get_min_utilization() << "%)\n";
            }
        }

        return oss.str();
    }

}  // namespace cuda::performance::bandwidth
