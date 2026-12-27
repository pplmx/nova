#include <cuda/performance/dashboard/dashboard_exporter.h>
#include <cuda/utility/json_escape.h>
#include <algorithm>

#include <sstream>
#include <iomanip>
#include <ctime>

namespace cuda::performance::dashboard {

    DashboardExporter::DashboardExporter(const DashboardConfig& config)
        : config_(config) {}

    void DashboardExporter::set_config(const DashboardConfig& config) {
        config_ = config;
    }

    const DashboardConfig& DashboardExporter::get_config() const {
        return config_;
    }

    void DashboardExporter::add_roofline_data(const bandwidth::RooflineModel& model) {
        roofline_models_.push_back(model);
    }

    void DashboardExporter::add_fusion_data(const std::vector<fusion::FusionRecommendation>& recommendations) {
        fusion_recommendations_.insert(fusion_recommendations_.end(), recommendations.begin(), recommendations.end());
    }

    void DashboardExporter::add_bandwidth_data(const bandwidth::BandwidthUtilizationTracker& tracker) {
        bandwidth_trackers_.push_back(tracker);
    }

    void DashboardExporter::add_kernel_count(size_t count) {
        data_.kernels.kernel_count = count;
    }

    void DashboardExporter::clear() {
        roofline_models_.clear();
        fusion_recommendations_.clear();
        bandwidth_trackers_.clear();
        data_ = DashboardData {};
    }

    bool DashboardExporter::is_empty() const {
        return roofline_models_.empty() && fusion_recommendations_.empty() && bandwidth_trackers_.empty() && data_.kernels.kernel_count == 0;
    }

    void DashboardExporter::populate_header(DashboardData& data) const {
        // Populate report metadata and device name when available.
        data.header.version = "2.11";
        std::time_t now = std::time(nullptr);
        char buf[64];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
        data.header.timestamp = buf;

        // Leave gpu_name empty when no device is available.
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            cudaDeviceProp properties {};
            if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
                data.header.gpu_name = properties.name;
            }
        }
        // The query leaves an error pending on failure, which the next CUDA caller would inherit.
        (void)cudaGetLastError();
    }

    void DashboardExporter::populate_roofline(DashboardData& data) const {
        if (!config_.include_roofline) {
            return;
        }
        for (const auto& model : roofline_models_) {
            const auto& peaks = model.peaks();
            data.roofline.peak_fp64_gflops = std::max(data.roofline.peak_fp64_gflops, peaks.fp64_gflops);
            data.roofline.peak_fp32_gflops = std::max(data.roofline.peak_fp32_gflops, peaks.fp32_gflops);
            data.roofline.peak_bandwidth_gbs = std::max(data.roofline.peak_bandwidth_gbs, peaks.hbm_bandwidth_gbs);

            // Peaks and ridge describe the widest registered capability.
            data.roofline.ridge_point = std::max(data.roofline.ridge_point, model.ridge_point());

            data.roofline.point_count += model.point_count();
            data.roofline.memory_bound_count += model.get_memory_bound_points().size();
            data.roofline.compute_bound_count += model.get_compute_bound_points().size();
        }
    }

    void DashboardExporter::populate_fusion(DashboardData& data) const {
        if (!config_.include_fusion) {
            return;
        }
        data.fusion.opportunity_count = fusion_recommendations_.size();
        for (const auto& rec : fusion_recommendations_) {
            switch (rec.confidence()) {
                case fusion::ConfidenceLevel::HIGH:
                    data.fusion.high_confidence_count++;
                    break;
                case fusion::ConfidenceLevel::MEDIUM:
                    data.fusion.medium_confidence_count++;
                    break;
                case fusion::ConfidenceLevel::LOW:
                    data.fusion.low_confidence_count++;
                    break;
            }
            data.fusion.total_latency_saved_us += static_cast<double>(rec.latency_saved_us());
            data.fusion.best_speedup = std::max(data.fusion.best_speedup, rec.speedup_factor());
        }
    }

    void DashboardExporter::populate_bandwidth(DashboardData& data) const {
        if (!config_.include_bandwidth) {
            return;
        }
        double weighted_average = 0.0;
        double weighted_utilization = 0.0;
        for (const auto& tracker : bandwidth_trackers_) {
            const size_t samples = tracker.sample_count();
            data.bandwidth.peak_bandwidth_gbs = std::max(data.bandwidth.peak_bandwidth_gbs, tracker.peak_bandwidth_gbs());
            data.bandwidth.sample_count += samples;
            weighted_average += tracker.average_bandwidth_gbs() * static_cast<double>(samples);
            weighted_utilization += tracker.utilization_percent() * static_cast<double>(samples);
            data.bandwidth.has_low_utilization_warning |= tracker.has_low_utilization_warning();
        }
        if (data.bandwidth.sample_count > 0) {
            const double total_samples = static_cast<double>(data.bandwidth.sample_count);
            data.bandwidth.average_bandwidth_gbs = weighted_average / total_samples;
            data.bandwidth.utilization_percent = weighted_utilization / total_samples;
        }
    }

    void DashboardExporter::populate_kernels(DashboardData& data) const {
        if (!config_.include_kernel_metrics) {
            return;
        }
        // Preserve the recorded count; no per-kernel metrics are aggregated yet.
        data.kernels.kernel_count = std::max(data.kernels.kernel_count, data_.kernels.kernel_count);
    }

    DashboardData DashboardExporter::get_data() const {
        // Start from an empty snapshot so disabled sections stay zero; the stored
        // accumulators are copied into their section by populate_kernels().
        DashboardData d;
        populate_header(d);
        populate_roofline(d);
        populate_fusion(d);
        populate_bandwidth(d);
        populate_kernels(d);
        return d;
    }

    std::string DashboardExporter::to_json() const {
        const auto data = get_data();

        std::ostringstream oss;
        oss << std::fixed;
        oss << "{\n";
        oss << "  \"header\": {\n";
        oss << "    \"title\": \"" << cuda::utility::escape_json_string(data.header.title) << "\",\n";
        oss << "    \"version\": \"" << cuda::utility::escape_json_string(data.header.version) << "\",\n";
        oss << "    \"timestamp\": \"" << cuda::utility::escape_json_string(data.header.timestamp) << "\",\n";
        oss << "    \"gpu\": \"" << cuda::utility::escape_json_string(data.header.gpu_name) << "\"\n";
        oss << "  }";

        if (config_.include_roofline) {
            oss << ",\n";
            oss << "  \"roofline\": {\n";
            oss << "    \"peak_fp64_gflops\": " << std::fixed << std::setprecision(1) << data.roofline.peak_fp64_gflops << ",\n";
            oss << "    \"peak_fp32_gflops\": " << std::fixed << std::setprecision(1) << data.roofline.peak_fp32_gflops << ",\n";
            oss << "    \"peak_bandwidth_gbs\": " << data.roofline.peak_bandwidth_gbs << ",\n";
            oss << "    \"ridge_point\": " << std::setprecision(2) << data.roofline.ridge_point << ",\n";
            oss << "    \"points\": " << data.roofline.point_count << ",\n";
            oss << "    \"memory_bound\": " << data.roofline.memory_bound_count << ",\n";
            oss << "    \"compute_bound\": " << data.roofline.compute_bound_count << "\n";
            oss << "  }";
        }

        if (config_.include_fusion) {
            oss << ",\n";
            oss << "  \"fusion\": {\n";
            oss << "    \"opportunities\": " << data.fusion.opportunity_count << ",\n";
            oss << "    \"high_confidence\": " << data.fusion.high_confidence_count << ",\n";
            oss << "    \"medium_confidence\": " << data.fusion.medium_confidence_count << ",\n";
            oss << "    \"low_confidence\": " << data.fusion.low_confidence_count << ",\n";
            oss << "    \"total_latency_saved_us\": " << std::setprecision(0) << data.fusion.total_latency_saved_us << ",\n";
            oss << "    \"best_speedup\": " << std::setprecision(2) << data.fusion.best_speedup << "\n";
            oss << "  }";
        }

        if (config_.include_bandwidth) {
            oss << ",\n";
            oss << "  \"bandwidth\": {\n";
            oss << "    \"average_gbs\": " << std::setprecision(2) << data.bandwidth.average_bandwidth_gbs << ",\n";
            oss << "    \"peak_gbs\": " << data.bandwidth.peak_bandwidth_gbs << ",\n";
            oss << "    \"utilization_percent\": " << data.bandwidth.utilization_percent << ",\n";
            oss << "    \"samples\": " << data.bandwidth.sample_count << ",\n";
            oss << "    \"low_utilization_warning\": " << (data.bandwidth.has_low_utilization_warning ? "true" : "false") << "\n";
            oss << "  }";
        }

        if (config_.include_kernel_metrics) {
            oss << ",\n";
            oss << "  \"kernels\": {\n";
            oss << "    \"count\": " << data.kernels.kernel_count << "\n";
            oss << "  }";
        }

        oss << "\n}\n";
        return oss.str();
    }

    std::string DashboardExporter::to_csv() const {
        std::ostringstream oss;
        oss << std::fixed;
        oss << "section,metric,value\n";

        const auto data = get_data();

        if (config_.include_roofline) {
            oss << "roofline,peak_fp64_gflops," << std::fixed << std::setprecision(1) << data.roofline.peak_fp64_gflops << "\n";
            oss << "roofline,peak_fp32_gflops," << data.roofline.peak_fp32_gflops << "\n";
            oss << "roofline,peak_bandwidth_gbs," << data.roofline.peak_bandwidth_gbs << "\n";
            oss << "roofline,ridge_point," << std::setprecision(2) << data.roofline.ridge_point << "\n";
            oss << "roofline,points," << data.roofline.point_count << "\n";
        }

        if (config_.include_fusion) {
            oss << "fusion,opportunities," << data.fusion.opportunity_count << "\n";
            oss << "fusion,total_latency_saved_us," << std::setprecision(0) << data.fusion.total_latency_saved_us << "\n";
        }

        if (config_.include_bandwidth) {
            oss << "bandwidth,average_gbs," << std::setprecision(2) << data.bandwidth.average_bandwidth_gbs << "\n";
            oss << "bandwidth,utilization_percent," << data.bandwidth.utilization_percent << "\n";
        }

        if (config_.include_kernel_metrics) {
            oss << "kernels,count," << data.kernels.kernel_count << "\n";
        }

        return oss.str();
    }

    std::string DashboardExporter::serialize() const {
        return config_.output_format == "csv" ? to_csv() : to_json();
    }

    DashboardGenerator::DashboardGenerator() {}

    void DashboardGenerator::add_exporter(const DashboardExporter& exporter) {
        exporters_.push_back(exporter);
    }

    void DashboardGenerator::clear() {
        exporters_.clear();
    }

    std::string DashboardGenerator::generate_json() const {
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"dashboards\": [\n";

        for (size_t i = 0; i < exporters_.size(); ++i) {
            if (i > 0) {
                oss << ",\n";
            }
            oss << "    " << exporters_[i].to_json();
        }

        oss << "\n  ]\n";
        oss << "}\n";

        return oss.str();
    }

}  // namespace cuda::performance::dashboard
