#pragma once

#include <cuda/performance/nvblox_metrics.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cuda::performance {

    struct AggregatedMetric {
        std::string name;
        double min {0.0};
        double max {0.0};
        double mean {0.0};
        double stddev {0.0};
        size_t sample_count {0};
    };

    class ArithmeticIntensityAggregator {
    public:
        void add_sample(uint64_t flops, size_t bytes_accessed);

        [[nodiscard]] double get_average() const;
        [[nodiscard]] double get_peak() const;
        [[nodiscard]] AggregatedMetric get_summary() const;

        void reset();

    private:
        std::vector<double> samples_;
    };

    class FLOPsAggregator {
    public:
        void add_sample(uint64_t flops, uint64_t elapsed_ns);

        /**
         * @brief Peak throughput the efficiency is measured against
         *
         * This is the FP64 figure passed to set_device_peak_flops(). The other two peaks are
         * retained but not used by any query here: add_sample() is not told which precision a
         * sample came from, so there is nothing to select between them. Record all three, size
         * the samples against the matching peak yourself, or use an aggregator per precision.
         */
        [[nodiscard]] double get_theoretical_gflops() const;

        /// Mean of the samples added by add_sample(), in GFLOP/s.
        [[nodiscard]] double get_achieved_gflops() const;

        /// get_achieved_gflops() as a percentage of get_theoretical_gflops(); 0 if no peak set.
        [[nodiscard]] double get_efficiency_percent() const;

        [[nodiscard]] AggregatedMetric get_summary() const;

        void reset();

        /**
         * @brief Record the device's peak throughput at each precision
         *
         * @param fp64_gflops Peak FP64 GFLOP/s; this is what get_efficiency_percent() divides by
         * @param fp32_gflops Peak FP32 GFLOP/s, retained but unused by this class's queries
         * @param fp16_gflops Peak FP16 GFLOP/s, retained but unused by this class's queries
         */
        void set_device_peak_flops(double fp64_gflops, double fp32_gflops, double fp16_gflops);

    private:
        std::vector<double> achieved_samples_;
        double device_fp64_peak_ {0.0};
        double device_fp32_peak_ {0.0};
        double device_fp16_peak_ {0.0};
    };

    class BandwidthAggregator {
    public:
        enum class TransferType { HostToDevice, DeviceToHost, DeviceToDevice };

        void add_sample(size_t bytes, uint64_t elapsed_ns, TransferType type);

        [[nodiscard]] double get_h2d_bandwidth_gbs() const;
        [[nodiscard]] double get_d2h_bandwidth_gbs() const;
        [[nodiscard]] double get_d2d_bandwidth_gbs() const;
        [[nodiscard]] double get_total_bandwidth_gbs() const;

        [[nodiscard]] double get_h2d_utilization_percent() const;
        [[nodiscard]] double get_d2h_utilization_percent() const;
        [[nodiscard]] double get_d2d_utilization_percent() const;

        void set_peak_bandwidths(double h2d_gbs, double d2h_gbs, double d2d_gbs);
        [[nodiscard]] AggregatedMetric get_summary(TransferType type) const;

        void reset();

    private:
        std::vector<double> h2d_samples_;
        std::vector<double> d2h_samples_;
        std::vector<double> d2d_samples_;
        double peak_h2d_ {0.0};
        double peak_d2h_ {0.0};

        /// Default device-to-device peak, in decimal GB/s.
        ///
        /// This was written as `90.0 * 1024^3 / 1e9`, which is a bytes-to-GiB conversion
        /// applied to a plain GB/s literal: it evaluates to 96.64, not 90. The d2d utilization
        /// is a sample over this peak, so a transfer at exactly 90 GB/s against the intended
        /// default reported 93.13% instead of 100%.
        double peak_d2d_ {90.0};
    };

    class MetricAggregatorPipeline {
    public:
        void add_arithmetic_sample(uint64_t flops, size_t bytes);
        void add_flops_sample(uint64_t flops, uint64_t elapsed_ns);
        void add_bandwidth_sample(size_t bytes, uint64_t elapsed_ns, BandwidthAggregator::TransferType type);

        [[nodiscard]] std::vector<AggregatedMetric> get_all_summaries() const;

        void reset();
        void set_device_peak_specs(double fp64_gflops, double fp32_gflops, double fp16_gflops, double h2d_gbs, double d2h_gbs, double d2d_gbs);

    private:
        ArithmeticIntensityAggregator ai_agg_;
        FLOPsAggregator flops_agg_;
        BandwidthAggregator bw_agg_;
    };

    double compute_mean(const std::vector<double>& samples);
    double compute_stddev(const std::vector<double>& samples);

}  // namespace cuda::performance
