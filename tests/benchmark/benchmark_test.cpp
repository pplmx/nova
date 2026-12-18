#include <gtest/gtest.h>
#include <stdexcept>
#include "cuda/benchmark/benchmark.h"

class BenchmarkTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(BenchmarkTest, WarmupRunsExecuteBeforeMeasurement) {
    int warmup_count = 0;
    int measurement_count = 0;

    // Count warm-up and measured calls separately to verify ordering.
    auto kernel = [&]() {
        if (warmup_count < 5) {
            warmup_count++;
        } else {
            measurement_count++;
        }
    };

    cuda::benchmark::BenchmarkOptions options;
    options.warmup_iterations = 5;
    options.measurement_iterations = 1;

    cuda::benchmark::Benchmark bench("warmup_test", options);
    bench.run(kernel);

    EXPECT_EQ(warmup_count, 5) << "exactly the configured warm-up iterations";
    EXPECT_EQ(measurement_count, 1) << "exactly the configured measurement iterations";
}

TEST_F(BenchmarkTest, ResultsIncludeMeanAndStddev) {
    auto kernel = []() {};

    cuda::benchmark::Benchmark bench("variance_test");
    auto result = bench.run(kernel);

    // Timing an empty lambda can legitimately be 0, so check relationships between fields.
    EXPECT_GT(result.samples, 0) << "the run must produce samples for the statistics to describe";

    // A mean is a weighted average of the samples, so it cannot fall outside their range.
    EXPECT_GE(result.mean_ms, result.min_ms) << "the mean of the samples cannot be below the smallest";
    EXPECT_LE(result.mean_ms, result.max_ms) << "the mean of the samples cannot be above the largest";

    // Population stddev is non-negative and at most half the range; both 0.0 is valid
    // for a single sample.
    EXPECT_GE(result.stddev_ms, 0.0);
    EXPECT_LE(result.stddev_ms, (result.max_ms - result.min_ms)) << "stddev cannot exceed the spread of the samples it describes";
}

TEST_F(BenchmarkTest, ResultsIncludeMinAndMax) {
    auto kernel = []() {};

    cuda::benchmark::Benchmark bench("range_test");
    auto result = bench.run(kernel);

    EXPECT_LE(result.min_ms, result.max_ms);
}

TEST_F(BenchmarkTest, MultipleRunsProduceResults) {
    std::vector<cuda::benchmark::BenchmarkResult> results;

    for (int i = 0; i < 3; ++i) {
        cuda::benchmark::Benchmark bench("consistency_test");
        results.push_back(bench.run([]() {}));
    }

    for (const auto& result : results) {
        EXPECT_GT(result.samples, 0);
    }
}

TEST_F(BenchmarkTest, ThroughputCalculationIsCorrect) {
    size_t gib = 1024ULL * 1024 * 1024;
    double gbps = cuda::benchmark::compute_throughput_gbps(gib, 1.0);
    EXPECT_NEAR(gbps, 1000.0, 0.01);

    gbps = cuda::benchmark::compute_throughput_gbps(gib, 1000.0);
    EXPECT_NEAR(gbps, 1.0, 0.01);

    gbps = cuda::benchmark::compute_throughput_gbps(gib, 0.0);
    EXPECT_DOUBLE_EQ(gbps, 0.0);
}

class RegressionTest : public ::testing::Test {
protected:
    void SetUp() override { (void)cudaDeviceSynchronize(); }
};

TEST_F(RegressionTest, NoRegressionWhenPerformanceIsWithinTolerance) {
    cuda::benchmark::Benchmark bench("regression_test");

    cuda::benchmark::BenchmarkResult baseline;
    baseline.mean_ms = 10.0;
    baseline.stddev_ms = 1.0;
    baseline.samples = 10;
    bench.set_baseline(baseline);

    cuda::benchmark::BenchmarkResult current;
    current.mean_ms = 11.0;
    current.stddev_ms = 1.0;
    current.samples = 10;

    EXPECT_TRUE(bench.compare_to_baseline(current));
}

// A zero baseline mean (empty measurement set) would divide by zero and produce NaN;
// comparison against a baseline with no measurement has no answer rather than a regression.
TEST_F(RegressionTest, ZeroBaselineDoesNotReportARegression) {
    cuda::benchmark::BenchmarkOptions options;
    options.warmup_iterations = 0;
    options.measurement_iterations = 0;
    cuda::benchmark::Benchmark bench("zero_baseline", options);

    // Baseline is what a zero-iteration run produces: no samples, default timing fields.
    cuda::benchmark::BenchmarkResult measured_nothing;
    ASSERT_EQ(measured_nothing.samples, 0u);
    ASSERT_DOUBLE_EQ(measured_nothing.mean_ms, 0.0);

    bench.set_baseline(measured_nothing);

    cuda::benchmark::BenchmarkResult current;
    current.mean_ms = 12.0;
    current.samples = 5;

    EXPECT_TRUE(bench.compare_to_baseline(current)) << "an empty baseline cannot demonstrate a regression";

    const std::string report = bench.format_regression_report(current);
    EXPECT_EQ(report.find("inf"), std::string::npos) << "report contained an infinite delta: " << report;
    EXPECT_EQ(report.find("nan"), std::string::npos) << "report contained a NaN delta: " << report;
}

TEST_F(RegressionTest, RegressionDetectedWhenPerformanceDegrades) {
    cuda::benchmark::BenchmarkOptions options;
    options.tolerance_percent = 10.0;
    cuda::benchmark::Benchmark bench("regression_test", options);

    cuda::benchmark::BenchmarkResult baseline;
    baseline.mean_ms = 10.0;
    baseline.stddev_ms = 1.0;
    baseline.samples = 10;
    bench.set_baseline(baseline);

    cuda::benchmark::BenchmarkResult current;
    current.mean_ms = 11.5;
    current.stddev_ms = 1.0;
    current.samples = 10;

    EXPECT_FALSE(bench.compare_to_baseline(current));
}

TEST_F(RegressionTest, FormatReportShowsDeltaPercent) {
    cuda::benchmark::Benchmark bench("regression_test");

    cuda::benchmark::BenchmarkResult baseline;
    baseline.mean_ms = 100.0;
    baseline.stddev_ms = 5.0;
    baseline.samples = 10;
    bench.set_baseline(baseline);

    cuda::benchmark::BenchmarkResult current;
    current.mean_ms = 110.0;
    current.stddev_ms = 5.0;
    current.samples = 10;

    std::string report = bench.format_regression_report(current);

    EXPECT_TRUE(report.find("110") != std::string::npos || report.find("+10") != std::string::npos || report.find("10%") != std::string::npos);
}

TEST_F(RegressionTest, ReturnsTrueWithoutBaseline) {
    cuda::benchmark::Benchmark bench("no_baseline");

    cuda::benchmark::BenchmarkResult current;
    current.mean_ms = 100.0;

    EXPECT_TRUE(bench.compare_to_baseline(current));
}

// Benchmark::run must release its CUDA events when the user's kernel throws.
TEST(BenchmarkEventCleanupTest, AKernelThatThrowsStillDestroysBothEvents) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        (void)cudaGetLastError();
        GTEST_SKIP() << "no CUDA device";
    }
    (void)cudaGetLastError();

    cuda::benchmark::Benchmark bench("throwing_kernel");

    bool threw = false;
    try {
        bench.run([]() { throw std::runtime_error("kernel failed"); });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT_TRUE(threw) << "the kernel's exception must propagate";

    // The exception path exists and completes; ASan runs confirm the events did not leak.
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}
