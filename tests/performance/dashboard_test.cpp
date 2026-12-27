#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cuda/performance/dashboard/dashboard_exporter.h>
#include <cuda/performance/dashboard/flame_graph.h>

namespace cuda::performance::dashboard::test {

    class DashboardExporterTest : public ::testing::Test {
    protected:
        DashboardExporter exporter;
    };

    class FlameGraphGeneratorTest : public ::testing::Test {};

    TEST_F(DashboardExporterTest, DefaultConfig) {
        auto config = exporter.get_config();
        EXPECT_TRUE(config.include_roofline);
        EXPECT_TRUE(config.include_fusion);
        EXPECT_TRUE(config.include_bandwidth);
        EXPECT_EQ(config.output_format, "json");
    }

    // add_kernel_count() must feed get_data()/to_json(), not a separate DashboardData.
    TEST_F(DashboardExporterTest, KernelCountReachesTheExportedData) {
        exporter.add_kernel_count(12345);

        EXPECT_EQ(exporter.get_data().kernels.kernel_count, 12345u) << "the count must survive into get_data()";
        const std::string json = exporter.to_json();
        EXPECT_NE(json.find("12345"), std::string::npos) << "the count must appear in the JSON, got: " << json;
    }

    TEST_F(DashboardExporterTest, KernelCountDoesNotHideTheComputedSections) {
        // Starting get_data() from the stored accumulators must not stop the populate_* passes from
        // running: the roofline/bandwidth/fusion sections are computed from the registered models,
        // not stored in that struct.
        exporter.add_kernel_count(7);
        const auto data = exporter.get_data();

        EXPECT_EQ(data.kernels.kernel_count, 7u);
        EXPECT_FALSE(data.header.version.empty()) << "populate_header still has to run";
        EXPECT_FALSE(data.header.timestamp.empty());
    }

    // from_chrome_trace() is the inverse of to_chrome_trace() and must parse the trace.
    TEST_F(FlameGraphGeneratorTest, ChromeTraceRoundTripsThroughItsInverse) {
        FlameGraphGenerator source;
        ChromeTraceEvent e;
        e.name = "matmul_kernel";
        e.category = "gpu";
        e.ph = "X";
        e.ts = 1234;
        e.dur = 567;
        e.pid = 3;
        e.tid = 9;
        source.add_event(e);

        const std::string trace = source.to_chrome_trace();
        ASSERT_FALSE(trace.empty());

        const auto recovered = FlameGraphGenerator::from_chrome_trace(trace);
        EXPECT_EQ(recovered.event_count(), 1u) << "the inverse must recover the events it was given";

        // Values, not just the count: the duration is what build_flame_graph() sums.
        const auto node = recovered.build_flame_graph();
        EXPECT_EQ(node.value, 567u) << "the duration must survive the round trip";
    }

    // Writers must escape names the way the parser unescapes them, so quoted names round-trip.
    TEST_F(FlameGraphGeneratorTest, AKernelNameWithAQuoteSurvivesTheRoundTrip) {
        FlameGraphGenerator source;
        ChromeTraceEvent e;
        e.name = "matmul\"quoted";
        e.category = "gpu";
        e.ph = "X";
        e.ts = 1;
        e.dur = 42;
        source.add_event(e);

        const std::string trace = source.to_chrome_trace();
        ASSERT_FALSE(trace.empty());

        // The written document must escape the embedded quote rather than emit it raw.
        EXPECT_NE(trace.find("matmul\\\"quoted"), std::string::npos) << "the name is not escaped in the trace:\n" << trace;

        const auto recovered = FlameGraphGenerator::from_chrome_trace(trace);
        ASSERT_EQ(recovered.event_count(), 1u);

        // The tree is root -> category -> kernel name, so the event name is two levels down.
        const auto root = recovered.build_flame_graph();
        ASSERT_EQ(root.children.size(), 1u) << "one category";
        const auto& category_node = root.children.front();
        ASSERT_EQ(category_node.children.size(), 1u) << "one kernel under it";
        EXPECT_EQ(category_node.children.front().name, "matmul\"quoted") << "the name must come back unchanged";
    }

    // FlameGraphNode::to_json() has the same writer and the same gap.
    TEST_F(FlameGraphGeneratorTest, AFlameGraphNodeNameWithAQuoteIsEscapedInJson) {
        FlameGraphGenerator source;
        ChromeTraceEvent e;
        e.name = "conv\"quoted";
        e.category = "gpu";
        e.ph = "X";
        e.ts = 1;
        e.dur = 7;
        source.add_event(e);

        const std::string json = source.to_json();
        ASSERT_FALSE(json.empty());

        EXPECT_NE(json.find("conv\\\"quoted"), std::string::npos) << "the node name is not escaped in the flame-graph JSON:\n" << json;
    }

    TEST_F(FlameGraphGeneratorTest, ParserReadsJsonIntoEvents) {
        NVTraceParser parser;
        const std::string json = R"([
            {"name": "kernel_a", "cat": "gpu", "ph": "X", "ts": 10, "dur": 100, "pid": 1, "tid": 2},
            {"name": "kernel_b", "cat": "gpu", "ph": "X", "ts": 20, "dur": 200, "pid": 1, "tid": 2}
        ])";

        const auto events = parser.parse_json(json);
        ASSERT_EQ(events.size(), 2u) << "parse_json used to return an empty vector without reading its argument";
        EXPECT_EQ(events[0].name, "kernel_a");
        EXPECT_EQ(events[0].dur, 100u);
        EXPECT_EQ(events[1].name, "kernel_b");
        EXPECT_EQ(events[1].tid, 2);
    }

    TEST_F(FlameGraphGeneratorTest, ParserSupportsChromeTraceWrapperObjects) {
        NVTraceParser parser;
        const std::string json = R"({
            "displayTimeUnit": "ns",
            "traceEvents": [
                {"name": "kernel_a", "cat": "gpu", "ph": "X", "ts": 10, "dur": 100, "pid": 1, "tid": 2},
                {"name": "kernel_b", "cat": "gpu", "ph": "X", "ts": 20, "dur": 200, "pid": 1, "tid": 3}
            ]
        })";

        const auto events = parser.parse_json(json);
        ASSERT_EQ(events.size(), 2u);
        EXPECT_EQ(events[0].name, "kernel_a");
        EXPECT_EQ(events[0].dur, 100u);
        EXPECT_EQ(events[1].name, "kernel_b");
        EXPECT_EQ(events[1].tid, 3);
    }

    TEST_F(FlameGraphGeneratorTest, ParserDecodesJsonStringEscapes) {
        NVTraceParser parser;
        const std::string json = R"([{"name": "a\"b\\c\nA\u0042", "cat": "gpu", "ph": "X", "ts": 1, "dur": 2}])";

        const auto events = parser.parse_json(json);
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events[0].name, std::string("a\"b\\c\nAB"));
    }

    TEST_F(FlameGraphGeneratorTest, ParserReportsNothingForAMissingFile) {
        NVTraceParser parser;
        EXPECT_TRUE(parser.parse_file("/tmp/nova-no-such-trace-file.json").empty());
    }

    TEST_F(DashboardExporterTest, EmptyExporter) {
        EXPECT_TRUE(exporter.is_empty());
    }

    TEST_F(DashboardExporterTest, ToJson) {
        std::string json = exporter.to_json();
        EXPECT_NE(json.find("header"), std::string::npos);
        EXPECT_NE(json.find("roofline"), std::string::npos);
        EXPECT_NE(json.find("fusion"), std::string::npos);
        EXPECT_NE(json.find("bandwidth"), std::string::npos);
    }

    TEST_F(DashboardExporterTest, ToCsv) {
        std::string csv = exporter.to_csv();
        EXPECT_NE(csv.find("section"), std::string::npos);
        EXPECT_NE(csv.find("roofline"), std::string::npos);
    }

    TEST_F(DashboardExporterTest, Clear) {
        exporter.clear();
        EXPECT_TRUE(exporter.is_empty());
    }

    TEST_F(DashboardExporterTest, ConfigFlagsControlExportedSections) {
        DashboardConfig config;
        config.include_roofline = false;
        config.include_fusion = false;
        config.include_bandwidth = false;
        config.include_kernel_metrics = false;
        DashboardExporter filtered(config);

        bandwidth::RooflineModel model;
        model.add_point("kernel", 1024, 64, 1000);
        filtered.add_roofline_data(model);
        filtered.add_kernel_count(42);

        const auto data = filtered.get_data();
        EXPECT_EQ(data.roofline.point_count, 0u);
        EXPECT_EQ(data.kernels.kernel_count, 0u);

        const std::string json = filtered.to_json();
        EXPECT_NE(json.find("header"), std::string::npos);
        EXPECT_EQ(json.find("\"roofline\""), std::string::npos);
        EXPECT_EQ(json.find("\"fusion\""), std::string::npos);
        EXPECT_EQ(json.find("\"bandwidth\""), std::string::npos);
        EXPECT_EQ(json.find("\"kernels\""), std::string::npos);

        const std::string csv = filtered.to_csv();
        EXPECT_EQ(csv.find("roofline"), std::string::npos);
        EXPECT_EQ(csv.find("bandwidth"), std::string::npos);
    }

    TEST_F(DashboardExporterTest, SerializeHonorsTheConfiguredFormat) {
        DashboardConfig config;
        config.output_format = "csv";
        exporter.set_config(config);
        EXPECT_EQ(exporter.serialize(), exporter.to_csv());
        config.output_format = "json";
        exporter.set_config(config);
        EXPECT_EQ(exporter.serialize(), exporter.to_json());
    }

    TEST_F(DashboardExporterTest, AddFusionDataAccumulatesAndFormattingIsFixedWithoutRoofline) {
        const fusion::Operation first_a {"a", fusion::OpType::Conv, 200000, 1000, 100, 1, 1, 1, 128, 1, 1, 0.75f, false};
        const fusion::Operation first_b {"b", fusion::OpType::ElementWise, 100000, 100, 100, 1, 1, 1, 128, 1, 1, 0.75f, false};
        const fusion::Operation second_a {"c", fusion::OpType::Matmul, 400000, 2000, 100, 1, 1, 1, 128, 1, 1, 0.75f, false};
        const fusion::Operation second_b {"d", fusion::OpType::ElementWise, 100000, 100, 100, 1, 1, 1, 128, 1, 1, 0.75f, false};
        const fusion::FusionPattern pattern {"test_pattern", {fusion::OpType::Conv, fusion::OpType::ElementWise}, "test", 1.25};
        const fusion::FusionRecommendation first(fusion::FusionOpportunity(first_a, first_b, pattern, 0), fusion::ConfidenceLevel::HIGH, 0.9);
        const fusion::FusionRecommendation second(fusion::FusionOpportunity(second_a, second_b, pattern, 1), fusion::ConfidenceLevel::MEDIUM, 0.8);

        DashboardConfig config;
        config.include_roofline = false;
        DashboardExporter filtered(config);
        filtered.add_fusion_data({first});
        filtered.add_fusion_data({second});

        bandwidth::BandwidthUtilizationTracker tracker;
        tracker.set_peak_bandwidth(1000.0, 1000.0, 1000.0);
        tracker.add_d2d_sample(123.45, 1e9, 1e9);
        filtered.add_bandwidth_data(tracker);

        const auto data = filtered.get_data();
        EXPECT_EQ(data.fusion.opportunity_count, 2u);
        EXPECT_DOUBLE_EQ(data.fusion.total_latency_saved_us, static_cast<double>(first.latency_saved_us() + second.latency_saved_us()));
        EXPECT_DOUBLE_EQ(data.fusion.best_speedup, std::max(first.speedup_factor(), second.speedup_factor()));

        const long long expected_latency = std::llround(data.fusion.total_latency_saved_us);
        const std::string json = filtered.to_json();
        EXPECT_NE(json.find("\"total_latency_saved_us\": " + std::to_string(expected_latency)), std::string::npos) << json;
        EXPECT_NE(json.find("\"average_gbs\": 123.45"), std::string::npos) << json;
        const std::string csv = filtered.to_csv();
        EXPECT_NE(csv.find("fusion,total_latency_saved_us," + std::to_string(expected_latency)), std::string::npos) << csv;
        EXPECT_NE(csv.find("bandwidth,average_gbs,123.45"), std::string::npos) << csv;
    }

    TEST_F(DashboardExporterTest, BandwidthSectionsCombineTrackersBySampleCount) {
        bandwidth::BandwidthUtilizationTracker one;
        one.set_peak_bandwidth(20.0, 20.0, 1000.0);
        one.add_d2d_sample(100.0, 1e9, 1e9);

        bandwidth::BandwidthUtilizationTracker three;
        three.set_peak_bandwidth(20.0, 20.0, 1000.0);
        three.add_d2d_sample(300.0, 1e9, 1e9);
        three.add_d2d_sample(300.0, 1e9, 1e9);
        three.add_d2d_sample(300.0, 1e9, 1e9);

        exporter.add_bandwidth_data(one);
        exporter.add_bandwidth_data(three);
        const auto data = exporter.get_data();
        EXPECT_EQ(data.bandwidth.sample_count, 4u);
        EXPECT_NEAR(data.bandwidth.average_bandwidth_gbs, 250.0, 1e-9);
        EXPECT_NEAR(data.bandwidth.utilization_percent, 25.0, 1e-9);
        EXPECT_DOUBLE_EQ(data.bandwidth.peak_bandwidth_gbs, 300.0);
    }

    class FlameGraphTest : public ::testing::Test {
    protected:
        FlameGraphGenerator generator;
    };

    TEST_F(FlameGraphTest, EmptyGenerator) {
        EXPECT_EQ(generator.event_count(), 0u);
    }

    TEST_F(FlameGraphTest, AddEvent) {
        ChromeTraceEvent event;
        event.name = "kernel1";
        event.category = "performance";
        event.ph = "X";
        event.ts = 1000;
        event.dur = 100;
        event.pid = 1;
        event.tid = 1;

        generator.add_event(event);
        EXPECT_EQ(generator.event_count(), 1u);
    }

    TEST_F(FlameGraphTest, BuildFlameGraph) {
        ChromeTraceEvent event;
        event.name = "matmul";
        event.category = "algo";
        event.ph = "X";
        event.ts = 1000;
        event.dur = 100;
        event.pid = 1;
        event.tid = 1;

        generator.add_event(event);
        auto flame_graph = generator.build_flame_graph();

        EXPECT_EQ(flame_graph.name, "root");
        EXPECT_EQ(flame_graph.value, 100u);
        // `>= 0u` on a size_t is always true. One event was added, so the root has exactly one
        // child; zero children would mean the event was dropped on the way into the tree.
        EXPECT_EQ(flame_graph.children.size(), 1u) << "the single added event must appear as one child of the root";
    }

    TEST_F(FlameGraphTest, ToJson) {
        ChromeTraceEvent event;
        event.name = "kernel1";
        event.category = "test";
        event.ph = "X";
        event.ts = 1000;
        event.dur = 50;
        event.pid = 1;
        event.tid = 1;

        generator.add_event(event);
        std::string json = generator.to_json();
        EXPECT_NE(json.find("root"), std::string::npos);
    }

    TEST_F(FlameGraphTest, ToChromeTrace) {
        ChromeTraceEvent event;
        event.name = "kernel1";
        event.category = "test";
        event.ph = "X";
        event.ts = 1000;
        event.dur = 50;
        event.pid = 1;
        event.tid = 1;

        generator.add_event(event);
        std::string trace = generator.to_chrome_trace();
        EXPECT_NE(trace.find("kernel1"), std::string::npos);
    }

    TEST_F(FlameGraphTest, Clear) {
        ChromeTraceEvent event;
        event.name = "kernel1";
        event.category = "test";
        event.ph = "X";
        generator.add_event(event);

        generator.clear();
        EXPECT_EQ(generator.event_count(), 0u);
    }

    TEST_F(FlameGraphTest, FlameGraphNodeJson) {
        FlameGraphNode node;
        node.name = "test";
        node.value = 100;
        node.self_value = 50;

        std::string json = node.to_json();
        EXPECT_NE(json.find("test"), std::string::npos);
        EXPECT_NE(json.find("value"), std::string::npos);
    }

    TEST_F(FlameGraphTest, NVTraceParser) {
        NVTraceParser parser;
        auto domain = parser.get_nvtx_domain("performance.nvblox");
        EXPECT_EQ(domain, "nova.performance.nvblox");

        domain = parser.get_nvtx_domain("memory");
        EXPECT_EQ(domain, "nova.memory");
    }

    class DashboardGeneratorTest : public ::testing::Test {
    protected:
        DashboardGenerator generator;
    };

    TEST_F(DashboardGeneratorTest, EmptyGenerator) {
        std::string json = generator.generate_json();
        EXPECT_NE(json.find("dashboards"), std::string::npos);
    }

    TEST_F(DashboardGeneratorTest, AddExporter) {
        DashboardExporter exporter;
        generator.add_exporter(exporter);

        std::string json = generator.generate_json();
        EXPECT_NE(json.find("dashboards"), std::string::npos);
    }

    // populate_header() must fill title and gpu_name, not only version and timestamp.
    TEST_F(DashboardExporterTest, TheExportIdentifiesTheReportAndTheDevice) {
        exporter.add_kernel_count(1);
        const auto data = exporter.get_data();

        EXPECT_FALSE(data.header.gpu_name.empty()) << "the report names no device; to_json() writes \"gpu\": \"\"";
    }

    // to_json() must emit the FP32 roofline peak it accumulates.
    TEST_F(DashboardExporterTest, TheRooflineSectionCarriesBothPeaks) {
        bandwidth::RooflineModel model;
        bandwidth::DevicePeaks peaks;
        peaks.fp64_gflops = 1234.5;
        peaks.fp32_gflops = 2468.0;
        peaks.hbm_bandwidth_gbs = 1555.0;
        model.set_peaks(peaks);
        model.add_point("kernel1", 1024, 64, 1000);
        exporter.add_roofline_data(model);

        const std::string json = exporter.to_json();

        EXPECT_NE(json.find("\"peak_fp64_gflops\": 1234.5"), std::string::npos) << "the fp64 peak must be reported, got: " << json;
        EXPECT_NE(json.find("peak_fp32_gflops"), std::string::npos) << "populate_roofline() accumulates peak_fp32_gflops and nothing writes it out; the report has no fp32 ceiling";
        EXPECT_NE(json.find("2468.0"), std::string::npos) << "the fp32 peak value must appear in the report, got: " << json;
    }

    // populate_roofline() must take max() of ridge points over all registered models, not the
    // last model's value.
    TEST_F(DashboardExporterTest, TheRidgePointIsTheMaxOverRegisteredModels) {
        DashboardExporter exporter;

        bandwidth::DevicePeaks high {};
        high.fp64_gflops = 9000.0;
        high.fp32_gflops = 18000.0;
        high.hbm_bandwidth_gbs = 300.0;
        bandwidth::RooflineModel high_model;
        high_model.set_peaks(high);
        high_model.add_point("kb", 1000, 1000, 1000);
        exporter.add_roofline_data(high_model);

        bandwidth::DevicePeaks low {};
        low.fp64_gflops = 1000.0;
        low.fp32_gflops = 2000.0;
        low.hbm_bandwidth_gbs = 200.0;
        bandwidth::RooflineModel low_model;
        low_model.set_peaks(low);
        low_model.add_point("ka", 1000, 1000, 1000);
        exporter.add_roofline_data(low_model);

        ASSERT_DOUBLE_EQ(high_model.ridge_point(), 30.0) << "9000 GFLOPS over 300 GB/s";
        ASSERT_DOUBLE_EQ(low_model.ridge_point(), 5.0) << "1000 GFLOPS over 200 GB/s";

        const auto data = exporter.get_data();
        EXPECT_DOUBLE_EQ(data.roofline.ridge_point, 30.0) << "reported " << data.roofline.ridge_point
                                                          << "; 5.0 is the last-added model's ridge and means the field is assigned rather than aggregated";
        EXPECT_DOUBLE_EQ(data.roofline.peak_fp64_gflops, 9000.0) << "the peaks beside it are maxima, so the ridge has to be read the same way";
    }

}  // namespace cuda::performance::dashboard::test
