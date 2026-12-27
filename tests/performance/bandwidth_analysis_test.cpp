#include <gtest/gtest.h>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda/performance/bandwidth/roofline_model.h>
#include <cuda/performance/bandwidth/cache_analyzer.h>

namespace cuda::performance::bandwidth::test {

    class RooflineModelTest : public ::testing::Test {
    protected:
        RooflineModel model;
    };

    TEST_F(RooflineModelTest, EmptyModel) {
        EXPECT_EQ(model.point_count(), 0u);
        EXPECT_EQ(model.ridge_point(), 0.0);
    }

    TEST_F(RooflineModelTest, AddPoint) {
        model.add_point("kernel1", 1024, 64, 1000);
        EXPECT_EQ(model.point_count(), 1u);
    }

    TEST_F(RooflineModelTest, ComputeArithmeticIntensity) {
        double ai = model.compute_arithmetic_intensity(1024, 64);
        EXPECT_DOUBLE_EQ(ai, 16.0);
    }

    TEST_F(RooflineModelTest, ComputePerformance) {
        double perf = model.compute_performance_gflops(1e9, 1e9);
        EXPECT_DOUBLE_EQ(perf, 1.0);
    }

    TEST_F(RooflineModelTest, RidgePoint) {
        auto peaks = model.peaks();
        EXPECT_GE(peaks.fp64_gflops, 0.0);
        EXPECT_GE(peaks.hbm_bandwidth_gbs, 0.0);
    }

    // Intensity 16 is above the ridge point (compute-bound); use 64/1024 = 0.0625 to get
    // memory-bound points.
    TEST_F(RooflineModelTest, MemoryBoundClassification) {
        // Intensity 64/1024 = 0.0625, comfortably below the ridge point.
        model.add_point("kernel1", 64, 1024, 1000);
        auto memory_bound = model.get_memory_bound_points();
        auto compute_bound = model.get_compute_bound_points();
        EXPECT_EQ(memory_bound.size(), 1u) << "a kernel with intensity below the ridge point is memory-bound";
        EXPECT_EQ(compute_bound.size(), 0u) << "and must not also be reported as compute-bound";
    }

    TEST_F(RooflineModelTest, ComputeBoundClassification) {
        model.add_point("kernel1", 1024000, 64, 1000);
        auto compute_bound = model.get_compute_bound_points();
        auto memory_bound = model.get_memory_bound_points();
        EXPECT_EQ(compute_bound.size(), 1u) << "a kernel far above the ridge point is compute-bound";
        EXPECT_EQ(memory_bound.size(), 0u);
    }

    TEST_F(RooflineModelTest, Clear) {
        model.add_point("kernel1", 1024, 64, 1000);
        model.clear();
        EXPECT_EQ(model.point_count(), 0u);
    }

    TEST_F(RooflineModelTest, ToJson) {
        model.add_point("kernel1", 1024, 64, 1000);
        std::string json = model.to_json();
        EXPECT_NE(json.find("kernel1"), std::string::npos);
        EXPECT_NE(json.find("arithmetic_intensity"), std::string::npos);
    }

    TEST_F(RooflineModelTest, ToCsv) {
        model.add_point("kernel1", 1024, 64, 1000);
        std::string csv = model.to_csv();
        EXPECT_NE(csv.find("kernel_name"), std::string::npos);
        EXPECT_NE(csv.find("kernel1"), std::string::npos);
    }

    // Exported kernel names must be JSON- and CSV-escaped: quotes break JSON and shift CSV columns.
    TEST_F(RooflineModelTest, AKernelNameWithAQuoteIsEscapedInJson) {
        model.add_point("matmul\"quoted", 1024, 64, 1000);

        const std::string json = model.to_json();

        EXPECT_NE(json.find("matmul\\\"quoted"), std::string::npos) << "the name is not escaped in the JSON:\n" << json;
        EXPECT_EQ(json.find("\"name\": \"matmul\"quoted\""), std::string::npos) << "an unescaped quote survives in the JSON:\n" << json;
    }

    TEST_F(RooflineModelTest, AKernelNameWithAQuoteIsEscapedInCsv) {
        model.add_point("matmul\"quoted", 1024, 64, 1000);

        const std::string csv = model.to_csv();

        // RFC 4180: a field carrying a double quote is wrapped in quotes AND every inner quote is
        // doubled. So the field reads  "matmul""quoted"  on the wire.
        EXPECT_NE(csv.find("\"matmul\"\"quoted\""), std::string::npos) << "the CSV field is not escaped by doubling:\n" << csv;
        EXPECT_EQ(csv.find("\"\"matmul"), std::string::npos) << "the field must not be double quoted:\n" << csv;
    }

    class DevicePeaksTest : public ::testing::Test {};

    TEST_F(DevicePeaksTest, QueryInvalidDeviceReportsZeroAndClearsError) {
        (void)cudaGetLastError();
        const auto peaks = DevicePeaks::query(9999);
        EXPECT_DOUBLE_EQ(peaks.fp64_gflops, 0.0);
        EXPECT_DOUBLE_EQ(peaks.fp32_gflops, 0.0);
        EXPECT_DOUBLE_EQ(peaks.hbm_bandwidth_gbs, 0.0);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(DevicePeaksTest, QueryDevice) {
        auto peaks = DevicePeaks::query(0);
        EXPECT_GE(peaks.fp64_gflops, 0.0);
        EXPECT_GE(peaks.fp32_gflops, 0.0);
        EXPECT_GE(peaks.hbm_bandwidth_gbs, 0.0);
    }

    class BandwidthUtilizationTest : public ::testing::Test {
    protected:
        BandwidthUtilizationTracker tracker;
    };

    TEST_F(BandwidthUtilizationTest, EmptyTracker) {
        EXPECT_EQ(tracker.sample_count(), 0u);
        EXPECT_EQ(tracker.average_bandwidth_gbs(), 0.0);
    }

    // Each utilization accessor must divide its own direction's mean by that link's peak.
    TEST_F(BandwidthUtilizationTest, DirectionalUtilizationsUseOnlyTheirOwnSamples) {
        tracker.set_peak_bandwidth(20.0, 20.0, 900.0);
        tracker.add_h2d_sample(10.0, 1000, 100);   // 50% of the 20 GB/s host link
        tracker.add_d2d_sample(450.0, 1000, 100);  // 50% of the 900 GB/s device link

        EXPECT_DOUBLE_EQ(tracker.h2d_utilization_percent(), 50.0);
        EXPECT_DOUBLE_EQ(tracker.d2d_utilization_percent(), 50.0);
        // No D2H sample was recorded, so there is nothing to report for that link.
        EXPECT_DOUBLE_EQ(tracker.d2h_utilization_percent(), 0.0);
    }

    // Utilization cannot exceed 100%.
    TEST_F(BandwidthUtilizationTest, UtilizationStaysAtOrBelowOneHundredPercentForAPlausibleSample) {
        tracker.set_peak_bandwidth(20.0, 900.0, 1555.0);
        tracker.add_h2d_sample(12.0, 1000, 100);    // 60% of 20
        tracker.add_d2d_sample(1200.0, 1000, 100);  // ~77% of 1555

        const double h2d = tracker.h2d_utilization_percent();
        const double d2d = tracker.d2d_utilization_percent();
        EXPECT_GE(h2d, 0.0);
        EXPECT_LE(h2d, 100.0) << "an interconnect cannot exceed its own peak";
        EXPECT_GE(d2d, 0.0);
        EXPECT_LE(d2d, 100.0) << "HBM cannot exceed its own peak";
    }

    TEST_F(BandwidthUtilizationTest, AddSample) {
        tracker.add_sample(500.0, 1e9, 1e9);
        EXPECT_EQ(tracker.sample_count(), 1u);
    }

    TEST_F(BandwidthUtilizationTest, AverageBandwidth) {
        tracker.add_sample(400.0, 1e9, 1e9);
        tracker.add_sample(600.0, 1e9, 1e9);
        EXPECT_DOUBLE_EQ(tracker.average_bandwidth_gbs(), 500.0);
    }

    TEST_F(BandwidthUtilizationTest, PeakBandwidth) {
        tracker.add_sample(400.0, 1e9, 1e9);
        tracker.add_sample(600.0, 1e9, 1e9);
        EXPECT_DOUBLE_EQ(tracker.peak_bandwidth_gbs(), 600.0);
    }

    TEST_F(BandwidthUtilizationTest, UtilizationPercent) {
        tracker.set_peak_bandwidth(20.0, 20.0, 1000.0);
        tracker.add_sample(500.0, 1e9, 1e9);
        double util = tracker.utilization_percent();
        EXPECT_GE(util, 0.0);
        EXPECT_LE(util, 100.0);
    }

    // utilization_percent() must guard a zero peak like the directional accessors.
    TEST_F(BandwidthUtilizationTest, UtilizationPercentIsFiniteWhenThePeakIsUnknown) {
        tracker.set_peak_bandwidth(20.0, 20.0, 0.0);
        tracker.add_sample(500.0, 1e9, 1e9);

        const double util = tracker.utilization_percent();
        EXPECT_TRUE(std::isfinite(util)) << "got " << util << " with a zero peak";
        EXPECT_DOUBLE_EQ(util, 0.0) << "an unknown peak cannot express a utilization";

        // The directional accessors already answer this way.
        tracker.set_peak_bandwidth(0.0, 0.0, 0.0);
        tracker.add_sample(500.0, 1e9, 1e9);
        EXPECT_DOUBLE_EQ(tracker.h2d_utilization_percent(), 0.0);
        EXPECT_DOUBLE_EQ(tracker.d2d_utilization_percent(), 0.0);
    }

    TEST_F(BandwidthUtilizationTest, LowUtilizationWarning) {
        tracker.set_peak_bandwidth(20.0, 20.0, 100.0);
        tracker.add_sample(30.0, 1e9, 1e9);
        EXPECT_TRUE(tracker.has_low_utilization_warning());
    }

    TEST_F(BandwidthUtilizationTest, MinimumUtilizationUsesEachSamplesOwnPeak) {
        tracker.set_peak_bandwidth(100.0, 100.0, 1000.0);
        tracker.add_h2d_sample(80.0, 1e9, 1e9);   // 80% of the host link
        tracker.add_d2d_sample(800.0, 1e9, 1e9);  // 80% of HBM
        EXPECT_NEAR(tracker.get_min_utilization(), 80.0, 1e-9);
        EXPECT_FALSE(tracker.has_low_utilization_warning());

        tracker.add_h2d_sample(20.0, 1e9, 1e9);  // 20% of the host link
        EXPECT_NEAR(tracker.get_min_utilization(), 20.0, 1e-9);
        EXPECT_TRUE(tracker.has_low_utilization_warning());
    }

    TEST_F(BandwidthUtilizationTest, EmptyTrackerDoesNotWarnAboutLowUtilization) {
        EXPECT_DOUBLE_EQ(tracker.get_min_utilization(), 0.0);
        EXPECT_FALSE(tracker.has_low_utilization_warning());
    }

    TEST_F(BandwidthUtilizationTest, ToJson) {
        tracker.add_sample(500.0, 1e9, 1e9);
        std::string json = tracker.to_json();
        EXPECT_NE(json.find("average_bandwidth_gbs"), std::string::npos);
        EXPECT_NE(json.find("utilization_percent"), std::string::npos);
    }

    TEST_F(BandwidthUtilizationTest, Reset) {
        tracker.add_sample(500.0, 1e9, 1e9);
        tracker.reset();
        EXPECT_EQ(tracker.sample_count(), 0u);
    }

    class CacheAnalyzerTest : public ::testing::Test {
    protected:
        CacheAnalyzer analyzer;
    };

    // Both availability entry points must agree.
    TEST_F(CacheAnalyzerTest, CheckAvailability) {
        EXPECT_EQ(analyzer.is_available(), CacheAnalyzer::check_cupti_availability()) << "the cached instance flag must match the static probe";

        const auto metrics = analyzer.analyze(0);
        EXPECT_EQ(metrics.available, analyzer.is_available()) << "analyze() must not claim counters the analyzer knows it cannot read";
    }

    // Both branches must have a requirement: numbers when available, explanation otherwise.
    TEST_F(CacheAnalyzerTest, Analyze) {
        auto metrics = analyzer.analyze(0);
        if (metrics.available) {
            EXPECT_GE(metrics.l1_hit_rate, 0.0);
            EXPECT_LE(metrics.l1_hit_rate, 1.0);
            EXPECT_GE(metrics.l2_hit_rate, 0.0);
            EXPECT_LE(metrics.l2_hit_rate, 1.0);
        } else {
            EXPECT_FALSE(metrics.error_message.empty()) << "an unavailable analysis must say why, not return silent zeroes";
            // Unavailable means no measurement was taken; a hit rate would be invented.
            EXPECT_DOUBLE_EQ(metrics.l1_hit_rate, 0.0) << "no counters were read, so no hit rate may be reported";
            EXPECT_DOUBLE_EQ(metrics.l2_hit_rate, 0.0);
        }
    }

    TEST_F(CacheAnalyzerTest, AnalyzeKernel) {
        auto metrics = analyzer.analyze_kernel("matmul_kernel", 0);
        if (metrics.available) {
            EXPECT_GE(metrics.l2_hit_rate, 0.0);
            EXPECT_LE(metrics.l2_hit_rate, 1.0);
        }
    }

    // Peak setters must propagate into the RooflineModel used by get_report/generate_roofline_json.
    TEST(BandwidthAnalysisTest, ConfiguredPeaksReachTheReport) {
        BandwidthAnalysis analysis;
        analysis.set_roofline_peak_flops(/*fp64=*/1000.0, /*fp32=*/2000.0, /*fp16=*/4000.0);
        analysis.set_roofline_peak_bandwidth(/*hbm_gbs=*/3500.0);

        const std::string report = analysis.get_report();
        EXPECT_NE(report.find("1000.0"), std::string::npos) << "fp64 peak missing from report";
        EXPECT_NE(report.find("2000.0"), std::string::npos) << "fp32 peak missing from report";
        EXPECT_NE(report.find("3500.0"), std::string::npos) << "bandwidth peak missing from report";
    }

    // DevicePeaks::query() FP64 peak must account for 32 FP64 cores/SM and 2 FLOP per FMA.
    TEST(BandwidthAnalysisTest, Fp64PeakMatchesTheDeviceItQueried) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
        int clock_rate_khz = 0;
        ASSERT_EQ(cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, 0), cudaSuccess);

        const auto peaks = DevicePeaks::query(0);

        // One FP64 FMA per core per clock is two floating-point operations. The per-SM core
        // count is 32 for every datacenter part from Volta through Hopper and 2 for the
        // consumer dies; this device is a datacenter A100, so use 32.
        const double expected = static_cast<double>(prop.multiProcessorCount) * 32.0 * 2.0 * static_cast<double>(clock_rate_khz) * 1e3 / 1e9;

        // Within 20%: the coefficient is an architectural constant, and the clock rate is a boost
        // figure, so exact equality is not the claim. Being 8x off is.
        EXPECT_NEAR(peaks.fp64_gflops, expected, 0.2 * expected) << "reported " << peaks.fp64_gflops << " GFLOPS, expected about " << expected << " for " << prop.name;

        // The FP32 rate is twice FP64 on every part this code supports.
        EXPECT_NEAR(peaks.fp32_gflops, peaks.fp64_gflops * 2.0, 1e-6 * peaks.fp32_gflops);
    }

    // Peaks must be in GFLOPS (not FLOP/s), so the ridge point is a realistic FLOP/Byte value.
    TEST(BandwidthAnalysisTest, AComputeHeavyKernelIsClassifiedAsComputeBound) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }

        RooflineModel model;

        // Two points with unmistakable arithmetic intensities: a classic memory-bound stream
        // (1 FLOP/Byte) and a compute-heavy GEMM-like kernel (64 FLOP/Byte).
        model.add_point("stream", /*flops=*/1000, /*bytes=*/1000, /*elapsed_ns=*/1000);
        model.add_point("gemm", /*flops=*/6400, /*bytes=*/100, /*elapsed_ns=*/1000);

        const auto memory_bound = model.get_memory_bound_points();
        const auto compute_bound = model.get_compute_bound_points();

        EXPECT_EQ(memory_bound.size() + compute_bound.size(), 2u) << "every point must land on one side of the ridge";
        EXPECT_EQ(compute_bound.size(), 1u) << "a 64 FLOP/Byte kernel must be compute-bound on any real device; ridge = " << model.ridge_point();
        ASSERT_EQ(compute_bound.size(), 1u);
        EXPECT_EQ(compute_bound.front().kernel_name, "gemm");

        // The ridge point is FLOP/Byte, so it has to be a number a kernel could reach: on
        // every GPU built it is between roughly 1 and 1000.
        EXPECT_GT(model.ridge_point(), 0.1) << "ridge point is not a plausible arithmetic intensity";
        EXPECT_LT(model.ridge_point(), 1e6) << "ridge point is orders of magnitude too large";
    }

    // get_*_bound_points partition all points at the ridge (ai < ridge is memory);
    // classify_point marks the 0.9-1.1 ridge band Unknown.
    TEST(BandwidthAnalysisTest, TheListsPartitionAndClassifyPointHasAnUnknownBand) {
        DevicePeaks peaks {};
        peaks.fp64_gflops = 1000.0;
        peaks.fp32_gflops = 2000.0;
        peaks.hbm_bandwidth_gbs = 100.0;  // ridge is 10 FLOP/Byte

        RooflineModel model;
        model.set_peaks(peaks);

        // Left of the ridge, exactly on it, and just right of it. The points go in before the
        // ridge is read: ridge_point() returns 0 for a model with no points, which is a separate
        // early return and would make every assertion below read a ridge of zero.
        model.add_point("below", 950, 100, 1000);   // ai 9.5
        model.add_point("at", 1000, 100, 1000);     // ai 10.0
        model.add_point("above", 1050, 100, 1000);  // ai 10.5

        ASSERT_DOUBLE_EQ(model.ridge_point(), 10.0) << "1000 GFLOPS over 100 GB/s";

        const auto memory = model.get_memory_bound_points();
        const auto compute = model.get_compute_bound_points();

        // A total, disjoint split: every point in exactly one list.
        EXPECT_EQ(memory.size() + compute.size(), model.point_count()) << "the two lists must cover every point";
        EXPECT_EQ(memory.size(), 1u) << "only ai 9.5 is below the ridge";
        EXPECT_EQ(compute.size(), 2u) << "ai 10.0 is on the ridge and ai 10.5 is above it";
        ASSERT_EQ(memory.size(), 1u);
        EXPECT_EQ(memory.front().kernel_name, "below");

        // And classify_point() declines to answer for all three, because all three are inside its
        // 0.9-to-1.1 band.
        for (double ai : {9.5, 10.0, 10.5}) {
            EXPECT_EQ(model.classify_point(ai), RooflineModel::BoundType::Unknown)
                << "ai " << ai << " is within 10% of ridge 10, which is the band classify_point() leaves Unknown";
        }

        // Outside the band the two schemes agree, which is the part a caller can rely on.
        EXPECT_EQ(model.classify_point(2.0), RooflineModel::BoundType::Memory);
        EXPECT_EQ(model.classify_point(50.0), RooflineModel::BoundType::Compute);

        // A point the lists call memory-bound can still be Unknown to classify_point(), and this is
        // the case that made the difference visible rather than theoretical.
        EXPECT_EQ(model.classify_point(9.5), RooflineModel::BoundType::Unknown) << "9.5 is in get_memory_bound_points() but not Memory here";
    }

    // HBM peak must include the DDR factor of two.
    TEST(BandwidthAnalysisTest, HbmPeakIncludesTheDoubleDataRateFactor) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }

        cudaDeviceProp prop {};
        ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
        int memory_clock_khz = 0;
        ASSERT_EQ(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, 0), cudaSuccess);

        // clock (GHz) * bytes per transfer * 2 transfers per clock, computed independently of
        // the code under test.
        const double expected = (memory_clock_khz / 1e6) * (prop.memoryBusWidth / 8.0) * 2.0;
        ASSERT_GT(expected, 0.0) << "the device must expose a clock and a bus width";

        const auto peaks = DevicePeaks::query(0);

        EXPECT_NEAR(peaks.hbm_bandwidth_gbs, expected, expected * 0.01) << "reported " << peaks.hbm_bandwidth_gbs << " GB/s against " << expected << " GB/s from the attributes of "
                                                                        << prop.name << "; half the expected value is a missing DDR factor";
    }

    // fp16_gflops must be twice fp32_gflops.
    TEST(BandwidthAnalysisTest, Fp16PeakIsNotJustTheFp32Peak) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
            GTEST_SKIP() << "no CUDA device";
        }

        const auto peaks = DevicePeaks::query(0);
        ASSERT_GT(peaks.fp32_gflops, 0.0);

        EXPECT_GT(peaks.fp16_gflops, peaks.fp32_gflops * 1.5)
            << "fp16 " << peaks.fp16_gflops << " GFLOPS equals fp32 " << peaks.fp32_gflops << " GFLOPS, so the fp16 field carries the fp32 number";
    }

}  // namespace cuda::performance::bandwidth::test
