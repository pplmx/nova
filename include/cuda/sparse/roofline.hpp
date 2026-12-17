/**
 * @file roofline.hpp
 * @brief Roofline performance model analysis
 * @defgroup roofline Roofline Analysis
 * @ingroup sparse
 *
 * Provides roofline performance model for analyzing sparse operation efficiency.
 * Compares achieved performance against device theoretical limits.
 *
 * Example usage:
 * @code
 * RooflineModel model;
 * model.analyze("SpMV", flops, bytes, elapsed_time);
 * std::cout << "Achieved: " << model.effective_gflops << " GF/s\n";
 * @endcode
 *
 * @note Helps identify compute vs memory bottlenecks
 */

#ifndef NOVA_CUDA_SPARSE_ROOFLINE_HPP
#define NOVA_CUDA_SPARSE_ROOFLINE_HPP

#include <cuda/utility/json_escape.h>
#include "sparse_matrix.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <sstream>
#include <vector>
#include <ctime>

namespace nova {
    namespace sparse {

        /**
         * @brief Numerical precision for roofline analysis
         * @enum Precision
         * @ingroup roofline
         */
        enum class Precision { FP64, FP32, FP16 };

        /**
         * @brief Performance bottleneck classification
         * @enum PerformanceBound
         * @ingroup roofline
         */
        enum class PerformanceBound {
            /** @brief Operation limited by compute throughput */
            COMPUTE_BOUND,

            /** @brief Operation limited by memory bandwidth */
            MEMORY_BOUND,

            /** @brief Balanced between compute and memory */
            BALANCED,

            /** @brief Unable to determine bound */
            UNKNOWN
        };

        /**
         * @brief Device peak performance parameters
         * @struct DevicePeaks
         * @ingroup roofline
         */
        struct DevicePeaks {
            /** @brief FP64 peak GFLOPS */
            double fp64_peak_gflops = 0.0;
            double fp32_peak_gflops = 0.0;
            double fp16_peak_gflops = 0.0;
            double memory_bandwidth_gbps = 0.0;
            int compute_capability_major = 0;
            int compute_capability_minor = 0;
            int multiprocessor_count = 0;
            int clock_rate_khz = 0;
        };

        inline DevicePeaks get_device_peaks(int device_id = 0) {
            DevicePeaks peaks;
            cudaDeviceProp device_prop;
            cudaGetDeviceProperties(&device_prop, device_id);

            int clock_rate_khz = 0;
            int memory_clock_khz = 0;
            if (cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, device_id) != cudaSuccess
                || cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device_id) != cudaSuccess) {
                return peaks;
            }

            peaks.compute_capability_major = device_prop.major;
            peaks.compute_capability_minor = device_prop.minor;
            peaks.multiprocessor_count = device_prop.multiProcessorCount;
            peaks.clock_rate_khz = clock_rate_khz;

            int cc = device_prop.major * 10 + device_prop.minor;

            size_t bandwidth_bps = static_cast<size_t>(2) * static_cast<size_t>(memory_clock_khz) * 1000 * static_cast<size_t>(device_prop.memoryBusWidth) / 8;

            // Decimal GB/s, the unit every other bandwidth figure in the tree uses. Dividing by
            // 1024^3 reported an A100-80GB at 1899 where bandwidth_tracker.cpp and
            // roofline_model.cpp both report its published 2039.
            peaks.memory_bandwidth_gbps = static_cast<double>(bandwidth_bps) / 1e9;

            double clock_ghz = static_cast<double>(clock_rate_khz) / 1e6;

            // nullptr below unless a case sets it; the switch used to declare an unused
            // ops_per_sm_per_clock that the cases then ignored, hard-coding the same
            // factor instead.
            //
            // The FP64 factor for sm_75..sm_90 was 16 cores * 2 FMA, half the real rate:
            // an A100 (sm_80, 108 SMs, 1.41 GHz) has 32 FP64 cores per SM, giving
            // 108 * 32 * 2 * 1.41 = 9.75 TFLOPS against the published 9.7. The formula
            // here reported 4.87 TFLOPS. The FP32 figure in the same case was already
            // correct (108 * 128 * 1.41 = 19.5 TFLOPS), which is why the error survived:
            // one line in a table is easy to check and the next one is not.
            switch (cc) {
                case 90:
                case 86:
                case 89:
                case 80:
                case 75:
                    peaks.fp64_peak_gflops = peaks.multiprocessor_count * clock_ghz * 32 * 2;
                    peaks.fp32_peak_gflops = peaks.multiprocessor_count * clock_ghz * 128;
                    peaks.fp16_peak_gflops = peaks.multiprocessor_count * clock_ghz * 512;
                    break;
                case 70:
                    peaks.fp64_peak_gflops = peaks.multiprocessor_count * clock_ghz * 8 * 2;
                    peaks.fp32_peak_gflops = peaks.multiprocessor_count * clock_ghz * 64;
                    peaks.fp16_peak_gflops = peaks.multiprocessor_count * clock_ghz * 256;
                    break;
                case 60:
                    peaks.fp64_peak_gflops = peaks.multiprocessor_count * clock_ghz * 8 * 2;
                    peaks.fp32_peak_gflops = peaks.multiprocessor_count * clock_ghz * 32;
                    peaks.fp16_peak_gflops = peaks.multiprocessor_count * clock_ghz * 64;
                    break;
                default:
                    peaks.fp64_peak_gflops = peaks.multiprocessor_count * clock_ghz * 8 * 2;
                    peaks.fp32_peak_gflops = peaks.multiprocessor_count * clock_ghz * 32;
                    peaks.fp16_peak_gflops = peaks.multiprocessor_count * clock_ghz * 64;
                    break;
            }

            return peaks;
        }

        struct RooflineMetrics {
            double arithmetic_intensity = 0.0;
            double achieved_gflops = 0.0;
            double peak_gflops = 0.0;
            double achieved_bandwidth_gbps = 0.0;
            double peak_bandwidth_gbps = 0.0;
            PerformanceBound bound = PerformanceBound::UNKNOWN;
            const char* kernel_name = nullptr;
        };

        template <typename T>
        inline double arithmetic_intensity(long long flops, size_t bytes_accessed) {
            if (bytes_accessed == 0) {
                return 0.0;
            }
            return static_cast<double>(flops) / static_cast<double>(bytes_accessed);
        }

        template <typename T>
        inline double spmv_arithmetic_intensity(int nnz, int n) {
            long long flops = 2LL * nnz;
            size_t bytes = static_cast<size_t>(nnz) * sizeof(T) + static_cast<size_t>(nnz) * sizeof(int) + static_cast<size_t>(n) * sizeof(T) * 2;
            return arithmetic_intensity<T>(flops, bytes);
        }

        class RooflineAnalyzer {
        public:
            RooflineAnalyzer()
                : peaks_(get_device_peaks()) {}

            explicit RooflineAnalyzer(int device_id)
                : peaks_(get_device_peaks(device_id)) {}

            double compute_peak_performance(Precision p) const {
                switch (p) {
                    case Precision::FP64:
                        return peaks_.fp64_peak_gflops;
                    case Precision::FP32:
                        return peaks_.fp32_peak_gflops;
                    case Precision::FP16:
                        return peaks_.fp16_peak_gflops;
                    default:
                        return peaks_.fp32_peak_gflops;
                }
            }

            double compute_arithmetic_intensity(long long flops, size_t bytes) const { return ::nova::sparse::arithmetic_intensity<double>(flops, bytes); }

            template <typename T>
            double compute_arithmetic_intensity_spmv(const SparseMatrixCSR<T>& A) const {
                return spmv_arithmetic_intensity<T>(A.nnz(), A.num_rows());
            }

            /// Half-width of the BALANCED band, as a fraction of the ratio at which the two
            /// ceilings are equal.
            ///
            /// 0.9/1.1 is the convention this repository already uses: classify() below and
            /// RooflineModel::classify_point() in cuda/performance/bandwidth/roofline_model.cpp
            /// both split there. classify_with_confidence() had invented its own 0.85/1.15, so the
            /// same analyzer answered the same question two ways: a ratio of 0.87 was MEMORY_BOUND
            /// from classify() and BALANCED from classify_with_confidence(), and 1.11 was
            /// COMPUTE_BOUND from one and BALANCED from the other. Nine of 200 sampled ratios
            /// disagreed. Both thresholds now live here, and the bound comes from one place.
            static constexpr double kBalancedBand = 0.1;

            /// Which side of the ridge a workload sits on, from its two ceilings.
            ///
            /// UNKNOWN when the peak is not a positive number: it cannot bound anything, and
            /// dividing by it made the classification depend on the sign of the input.
            static PerformanceBound classify_ceilings(double bandwidth_ceiling, double peak_gflops) {
                if (!(peak_gflops > 0.0) || !std::isfinite(bandwidth_ceiling)) {
                    return PerformanceBound::UNKNOWN;
                }
                if (bandwidth_ceiling < peak_gflops * (1.0 - kBalancedBand)) {
                    return PerformanceBound::MEMORY_BOUND;
                }
                if (bandwidth_ceiling > peak_gflops * (1.0 + kBalancedBand)) {
                    return PerformanceBound::COMPUTE_BOUND;
                }
                return PerformanceBound::BALANCED;
            }

            PerformanceBound classify(double arithmetic_intensity, double peak_gflops) const {
                return classify_ceilings(arithmetic_intensity * peaks_.memory_bandwidth_gbps, peak_gflops);
            }

            PerformanceBound classify(const RooflineMetrics& m) const { return classify(m.arithmetic_intensity, m.peak_gflops); }

            struct ClassificationConfidence {
                PerformanceBound bound;
                double confidence_percent;
                double bandwidth_ceiling;
                double compute_ceiling;
            };

            ClassificationConfidence classify_with_confidence(double ai, double peak_gflops) const {
                ClassificationConfidence result;
                double bandwidth_ceiling = ai * peaks_.memory_bandwidth_gbps;
                result.bandwidth_ceiling = bandwidth_ceiling;
                result.compute_ceiling = peak_gflops;
                result.bound = classify_ceilings(bandwidth_ceiling, peak_gflops);

                if (result.bound == PerformanceBound::UNKNOWN) {
                    result.confidence_percent = 0.0;
                    return result;
                }

                double ratio = bandwidth_ceiling / peak_gflops;

                // The three formulas below are unclamped and the ratio is unbounded, so confidence
                // left this struct as a number the field's own name contradicts. On this host's
                // A100 (2039 GB/s, 19492 GFLOPS fp32 as get_device_peaks() reports them) intensity
                // 40 gives ratio 4.18 and confidence 209.2%, and intensity 200 gives 1046.1%. The
                // compute-bound branch passes 100 as soon as the ratio passes 2, which here is
                // intensity 19.1 -- ordinary for a GEMM, not an edge case.
                //
                // Clamping is the right repair rather than rescaling: past a ratio of 1 the bound
                // is COMPUTE by an ever-wider margin, and "how much more compute-bound than the
                // threshold" is not information a percentage can carry. Confidence saturates.
                switch (result.bound) {
                    case PerformanceBound::MEMORY_BOUND:
                        result.confidence_percent = (1.0 - ratio) * 100.0;
                        break;
                    case PerformanceBound::COMPUTE_BOUND:
                        result.confidence_percent = (ratio - 1.0) * 50.0 + 50.0;
                        break;
                    case PerformanceBound::BALANCED:
                        result.confidence_percent = 100.0 - std::abs(ratio - 1.0) * 200.0;
                        break;
                    default:
                        result.confidence_percent = 0.0;
                        break;
                }

                // Saturation, written so a NaN from a non-finite ratio also lands in range: the
                // negated comparison is false for NaN, which falls into the first branch.
                if (!(result.confidence_percent > 0.0)) {
                    result.confidence_percent = 0.0;
                } else if (result.confidence_percent > 100.0) {
                    result.confidence_percent = 100.0;
                }

                return result;
            }

            static const char* bound_to_string(PerformanceBound b) {
                switch (b) {
                    case PerformanceBound::COMPUTE_BOUND:
                        return "COMPUTE_BOUND";
                    case PerformanceBound::MEMORY_BOUND:
                        return "MEMORY_BOUND";
                    case PerformanceBound::BALANCED:
                        return "BALANCED";
                    default:
                        return "UNKNOWN";
                }
            }

            std::string to_json(const RooflineMetrics& m, Precision p = Precision::FP32) const {
                std::ostringstream oss;
                oss << "{\n";
                oss << "  \"kernel_name\": \"" << cuda::utility::escape_json_string(m.kernel_name ? m.kernel_name : "unknown") << "\",\n";
                oss << "  \"arithmetic_intensity\": " << m.arithmetic_intensity << ",\n";
                oss << "  \"achieved_gflops\": " << m.achieved_gflops << ",\n";
                oss << "  \"peak_gflops\": " << m.peak_gflops << ",\n";
                oss << "  \"achieved_bandwidth_gbps\": " << m.achieved_bandwidth_gbps << ",\n";
                oss << "  \"peak_bandwidth_gbps\": " << m.peak_bandwidth_gbps << ",\n";
                oss << "  \"performance_bound\": \"" << bound_to_string(m.bound) << "\",\n";
                double efficiency = m.peak_gflops > 0 ? (m.achieved_gflops / m.peak_gflops * 100.0) : 0.0;
                oss << "  \"efficiency_percent\": " << efficiency << "\n";
                oss << "}";
                return oss.str();
            }

            std::string to_json_device_info(Precision p = Precision::FP32) const {
                std::ostringstream oss;
                oss << "{\n";
                oss << "  \"peak_gflops\": " << compute_peak_performance(p) << ",\n";
                oss << "  \"peak_bandwidth_gbps\": " << peaks_.memory_bandwidth_gbps << ",\n";
                oss << "  \"fp64_peak_gflops\": " << peaks_.fp64_peak_gflops << ",\n";
                oss << "  \"fp32_peak_gflops\": " << peaks_.fp32_peak_gflops << ",\n";
                oss << "  \"fp16_peak_gflops\": " << peaks_.fp16_peak_gflops << ",\n";
                oss << "  \"compute_capability\": \"" << peaks_.compute_capability_major << "." << peaks_.compute_capability_minor << "\"\n";
                oss << "}";
                return oss.str();
            }

            RooflineMetrics analyze_kernel(const char* name, long long flops, double measured_time_ms, size_t bytes, Precision p = Precision::FP32) {
                RooflineMetrics metrics;
                metrics.kernel_name = name;
                metrics.arithmetic_intensity = compute_arithmetic_intensity(flops, bytes);
                metrics.peak_gflops = compute_peak_performance(p);
                metrics.peak_bandwidth_gbps = peaks_.memory_bandwidth_gbps;

                if (measured_time_ms > 0) {
                    metrics.achieved_gflops = flops / (measured_time_ms * 1e6);
                    double bandwidth_bytes_per_ms = bytes / measured_time_ms;
                    metrics.achieved_bandwidth_gbps = bandwidth_bytes_per_ms * 1e-6;
                }

                metrics.bound = classify(metrics);

                return metrics;
            }

            const DevicePeaks& device_peaks() const { return peaks_; }

        private:
            DevicePeaks peaks_;
        };

        template <typename T>
        struct KernelMetrics {
            long long flops = 0;
            size_t bytes_read = 0;
            size_t bytes_written = 0;
            double time_ms = 0.0;
            T achieved_gflops = T {0};
            T achieved_bandwidth_gbps = T {0};
        };

        class ScopedTimer {
        public:
            ScopedTimer(cudaEvent_t* start, cudaEvent_t* stop)
                : start_event_(start),
                  stop_event_(stop) {
                cudaEventRecord(*start_event_);
            }

            float elapsed_ms() {
                cudaEventRecord(*stop_event_);
                cudaEventSynchronize(*stop_event_);
                float elapsed;
                cudaEventElapsedTime(&elapsed, *start_event_, *stop_event_);
                return elapsed;
            }

        private:
            cudaEvent_t* start_event_;
            cudaEvent_t* stop_event_;
        };

        inline double measure_bandwidth(int device_id, size_t size_bytes, int iterations = 10) {
            cudaSetDevice(device_id);

            char* d_src;
            char* d_dst;
            cudaMalloc(&d_src, size_bytes);
            cudaMalloc(&d_dst, size_bytes);

            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start);
            for (int i = 0; i < iterations; ++i) {
                cudaMemcpy(d_dst, d_src, size_bytes, cudaMemcpyDeviceToDevice);
            }
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);

            float elapsed_ms;
            cudaEventElapsedTime(&elapsed_ms, start, stop);

            cudaFree(d_src);
            cudaFree(d_dst);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            double bandwidth_gbps = (static_cast<double>(size_bytes) * iterations) / (elapsed_ms * 1e6);
            return bandwidth_gbps;
        }

        class RooflineAnalysis {
        public:
            void add_kernel(const RooflineMetrics& metrics) { kernels_.push_back(metrics); }

            void set_device_info(const DevicePeaks& peaks, Precision p, const char* device_name = "Unknown") {
                device_peaks_ = peaks;
                precision_ = p;
                device_name_ = device_name;
            }

            std::string to_json() const {
                std::ostringstream oss;
                oss << "{\n";
                oss << "  \"metadata\": {\n";
                oss << "    \"device_name\": \"" << cuda::utility::escape_json_string(device_name_) << "\",\n";
                oss << "    \"compute_capability\": \"" << device_peaks_.compute_capability_major << "." << device_peaks_.compute_capability_minor << "\",\n";
                oss << "    \"precision\": \"" << precision_to_string(precision_) << "\",\n";
                oss << "    \"timestamp\": \"" << get_timestamp() << "\"\n";
                oss << "  },\n";
                oss << "  \"device_peaks\": {\n";
                oss << "    \"peak_gflops\": " << get_peak_gflops() << ",\n";
                oss << "    \"peak_bandwidth_gbps\": " << device_peaks_.memory_bandwidth_gbps << ",\n";
                oss << "    \"fp64_peak_gflops\": " << device_peaks_.fp64_peak_gflops << ",\n";
                oss << "    \"fp32_peak_gflops\": " << device_peaks_.fp32_peak_gflops << ",\n";
                oss << "    \"fp16_peak_gflops\": " << device_peaks_.fp16_peak_gflops << "\n";
                oss << "  },\n";
                oss << "  \"kernels\": [\n";

                for (size_t i = 0; i < kernels_.size(); ++i) {
                    const auto& m = kernels_[i];
                    oss << "    {\n";
                    oss << "      \"name\": \"" << cuda::utility::escape_json_string(m.kernel_name ? m.kernel_name : "unknown") << "\",\n";
                    oss << "      \"arithmetic_intensity\": " << m.arithmetic_intensity << ",\n";
                    oss << "      \"achieved_gflops\": " << m.achieved_gflops << ",\n";
                    oss << "      \"peak_gflops\": " << m.peak_gflops << ",\n";
                    oss << "      \"achieved_bandwidth_gbps\": " << m.achieved_bandwidth_gbps << ",\n";
                    oss << "      \"peak_bandwidth_gbps\": " << m.peak_bandwidth_gbps << ",\n";
                    oss << "      \"performance_bound\": \"" << RooflineAnalyzer::bound_to_string(m.bound) << "\",\n";
                    double eff = m.peak_gflops > 0 ? (m.achieved_gflops / m.peak_gflops * 100.0) : 0.0;
                    oss << "      \"efficiency_percent\": " << eff << "\n";
                    oss << "    }";
                    if (i < kernels_.size() - 1) {
                        oss << ",";
                    }
                    oss << "\n";
                }

                oss << "  ]\n";
                oss << "}";
                return oss.str();
            }

        private:
            std::vector<RooflineMetrics> kernels_;
            DevicePeaks device_peaks_;
            Precision precision_ = Precision::FP32;
            std::string device_name_;

            double get_peak_gflops() const {
                switch (precision_) {
                    case Precision::FP64:
                        return device_peaks_.fp64_peak_gflops;
                    case Precision::FP32:
                        return device_peaks_.fp32_peak_gflops;
                    case Precision::FP16:
                        return device_peaks_.fp16_peak_gflops;
                    default:
                        return device_peaks_.fp32_peak_gflops;
                }
            }

            static const char* precision_to_string(Precision p) {
                switch (p) {
                    case Precision::FP64:
                        return "FP64";
                    case Precision::FP32:
                        return "FP32";
                    case Precision::FP16:
                        return "FP16";
                    default:
                        return "FP32";
                }
            }

            static std::string get_timestamp() {
                time_t now = time(nullptr);
                char buf[64];
                strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", gmtime(&now));
                return std::string(buf);
            }
        };

    }  // namespace sparse
}  // namespace nova

#endif
