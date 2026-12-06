/**
 * @file roofline_confidence_test.cpp
 * @brief classify_with_confidence() must return a percentage
 *
 * RooflineAnalyzer::classify_with_confidence() fills a field named confidence_percent, but
 * none of its three branch formulas is bounded:
 *
 *     ratio < 0.85          (1 - ratio) * 100
 *     ratio > 1.15          (ratio - 1) * 50 + 50
 *     otherwise             100 - |ratio - 1| * 200
 *
 * while ratio = ai * bandwidth / peak_gflops is unbounded above. On the A100 this suite runs
 * on (1899 GB/s, 19492 GFLOPS fp32 as get_device_peaks() reports them) the compute-bound
 * branch passes 100 as soon as the ratio passes 2, which is an arithmetic intensity of 20.5;
 * intensity 40 reported 194.9% and intensity 200 reported 974.3%. Arithmetic intensities in
 * that range are ordinary for a GEMM, so this is the common path rather than an edge case.
 *
 * The intensities below are derived from the queried device's own peaks, so the cases land
 * on the same ratios on any part: 0.1 and 0.5 memory-bound, 1.0 and 1.05 balanced, 1.5, 3.99
 * and 80 compute-bound.
 */

#include <cuda/sparse/roofline.hpp>

#include <gtest/gtest.h>

namespace nova::sparse::test {

    namespace {

        /// Arithmetic intensity that puts `ratio` = bandwidth_ceiling / peak_gflops on this device.
        double ai_for_ratio(double ratio, double bandwidth_gbps, double peak_gflops) {
            return ratio * peak_gflops / bandwidth_gbps;
        }

    }  // namespace

    TEST(RooflineConfidenceTest, ConfidenceIsAPercentageOnEveryBranch) {
        const RooflineAnalyzer analyzer;
        const auto peaks = analyzer.device_peaks();
        if (!(peaks.memory_bandwidth_gbps > 0.0) || !(peaks.fp32_peak_gflops > 0.0)) {
            GTEST_SKIP() << "no usable CUDA device peaks to classify against";
        }

        struct Case {
            double ratio;
            PerformanceBound expected;
        };

        const Case cases[] = {
            {0.1, PerformanceBound::MEMORY_BOUND},
            {0.5, PerformanceBound::MEMORY_BOUND},
            {1.0, PerformanceBound::BALANCED},
            {1.05, PerformanceBound::BALANCED},
            {1.5, PerformanceBound::COMPUTE_BOUND},
            {3.99, PerformanceBound::COMPUTE_BOUND},
            {80.0, PerformanceBound::COMPUTE_BOUND},
        };

        for (const auto& c : cases) {
            const double ai = ai_for_ratio(c.ratio, peaks.memory_bandwidth_gbps, peaks.fp32_peak_gflops);
            const auto result = analyzer.classify_with_confidence(ai, peaks.fp32_peak_gflops);

            EXPECT_EQ(result.bound, c.expected) << "ratio " << c.ratio << " (ai " << ai << ") landed on the wrong bound";
            EXPECT_GE(result.confidence_percent, 0.0) << "negative confidence at ratio " << c.ratio;
            EXPECT_LE(result.confidence_percent, 100.0) << "confidence above 100 at ratio " << c.ratio << ", which is a percentage field (bandwidth " << peaks.memory_bandwidth_gbps
                                                        << " GB/s, peak " << peaks.fp32_peak_gflops << " GFLOPS)";
        }
    }

    // A non-positive peak cannot bound anything: the ratio comes out inf, NaN or negative, and
    // before the guard a zero peak reported COMPUTE_BOUND at 100% for every positive intensity
    // while a negative peak reported MEMORY_BOUND for all of them. Those are answers a caller
    // cannot tell from a real measurement.
    TEST(RooflineConfidenceTest, ADegeneratePeakReportsUnknownRatherThanAGuess) {
        const RooflineAnalyzer analyzer;
        if (!(analyzer.device_peaks().memory_bandwidth_gbps > 0.0)) {
            GTEST_SKIP() << "no CUDA device to read a bandwidth from";
        }

        for (double peak : {0.0, -1.0}) {
            for (double ai : {0.0, 1.0, 100.0}) {
                const auto result = analyzer.classify_with_confidence(ai, peak);
                EXPECT_EQ(result.bound, PerformanceBound::UNKNOWN) << "peak " << peak << " and ai " << ai << " must not be classified";
                EXPECT_TRUE(result.confidence_percent >= 0.0 && result.confidence_percent <= 100.0)
                    << "confidence out of range at peak " << peak << ", ai " << ai << ": " << result.confidence_percent;
            }
        }
    }

}  // namespace nova::sparse::test
