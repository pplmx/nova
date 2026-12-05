/**
 * @file roofline_escaping_test.cpp
 * @brief The sparse roofline exporters must escape the names callers hand them
 *
 * include/cuda/sparse/roofline.hpp has three writers, and two of them stream a caller-supplied
 * string straight between JSON quotes:
 *
 *   RooflineAnalyzer::to_json(metrics)    m.kernel_name   (from analyze_kernel(name, ...))
 *   RooflineAnalysis::to_json()           m.kernel_name   and device_name_ (from set_device_info)
 *
 * A quote in either one ends the JSON value early and the document stops being parseable. Both
 * names are plain const char* the caller decides, so this is reachable from any tool that labels
 * a kernel.
 */

#include <cuda/sparse/roofline.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <sstream>
#include <string>

namespace nova::sparse::test {

    namespace {

        /// Number of occurrences of `needle` in `haystack`.
        size_t count_of(const std::string& haystack, const std::string& needle) {
            size_t n = 0;
            for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + needle.size())) {
                ++n;
            }
            return n;
        }

    }  // namespace

    TEST(RooflineEscapingTest, AKernelNameWithAQuoteIsEscapedInThePerKernelJson) {
        RooflineMetrics metrics;
        metrics.kernel_name = "matmul\"quoted";
        metrics.arithmetic_intensity = 1.0;

        RooflineAnalyzer analyzer;
        const std::string json = analyzer.to_json(metrics);

        ASSERT_FALSE(json.empty());
        EXPECT_EQ(count_of(json, "\\\""), 1u) << "the name's quote must appear escaped exactly once:\n" << json;
        EXPECT_EQ(count_of(json, "matmul\"quoted"), 0u) << "an unescaped quote survives:\n" << json;
        EXPECT_NE(json.find("matmul\\\"quoted"), std::string::npos) << json;
    }

    TEST(RooflineEscapingTest, AKernelNameWithAQuoteIsEscapedInTheAnalysisJson) {
        RooflineMetrics metrics;
        metrics.kernel_name = "conv\"quoted";
        metrics.arithmetic_intensity = 2.0;

        RooflineAnalysis analysis;
        analysis.add_kernel(metrics);

        const std::string json = analysis.to_json();

        ASSERT_FALSE(json.empty());
        EXPECT_NE(json.find("conv\\\"quoted"), std::string::npos) << "the kernel name is not escaped:\n" << json;
        EXPECT_EQ(count_of(json, "conv\"quoted"), 0u) << "an unescaped quote survives:\n" << json;
    }

    TEST(RooflineEscapingTest, ADeviceNameWithAQuoteIsEscapedInTheAnalysisJson) {
        DevicePeaks peaks;
        RooflineAnalysis analysis;
        analysis.set_device_info(peaks, Precision::FP32, "A100\"80GB\"");

        const std::string json = analysis.to_json();

        ASSERT_FALSE(json.empty());
        EXPECT_EQ(count_of(json, "A100\\\"80GB\\\""), 1u) << "the device name is not escaped:\n" << json;
        EXPECT_EQ(count_of(json, "A100\"80GB\""), 0u) << "an unescaped quote survives:\n" << json;
    }

}  // namespace nova::sparse::test
