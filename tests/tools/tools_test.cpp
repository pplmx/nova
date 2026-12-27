#include <gtest/gtest.h>

#include <stdexcept>

#include "cuda_alloc_injection.h"

#include "test_temp_paths.h"
#include <fstream>
#include <numeric>
#include <cuda_runtime.h>
#include <cuda/tools/bank_conflict_analyzer.h>
#include <cuda/tools/timeline_visualizer.h>

namespace cuda::tools::test {

    class ToolsTest : public ::testing::Test {
    protected:
        void SetUp() override {}
        void TearDown() override {
            TimelineVisualizer::instance().clear();
            BandwidthAnalyzer::instance().clear();
        }
    };

    TEST_F(ToolsTest, SharedMemoryAnalyzerConstruction) {
        SharedMemoryAnalyzer& analyzer = SharedMemoryAnalyzer::instance();

        BankConflictConfig config;
        config.block_size = 256;
        config.check_padding = true;
        analyzer.set_config(config);

        auto retrieved = analyzer.get_config();
        EXPECT_EQ(retrieved.block_size, 256);
        EXPECT_TRUE(retrieved.check_padding);
    }

    TEST_F(ToolsTest, SharedMemoryAnalyzerPaddingHints) {
        SharedMemoryAnalyzer& analyzer = SharedMemoryAnalyzer::instance();

        analyzer.enable_padding_hints(true);
        EXPECT_TRUE(analyzer.is_padding_hints_enabled());

        analyzer.enable_padding_hints(false);
        EXPECT_FALSE(analyzer.is_padding_hints_enabled());
    }

    TEST_F(ToolsTest, SharedMemoryAnalyzerSuggestPadding) {
        SharedMemoryAnalyzer& analyzer = SharedMemoryAnalyzer::instance();
        const bool previous_hints = analyzer.is_padding_hints_enabled();
        analyzer.enable_padding_hints(true);

        int padding = analyzer.suggest_padding(4, 1024);
        EXPECT_GT(padding, 0);
        const int padding_elements = padding / 4;
        EXPECT_EQ(std::gcd(1024 + padding_elements, 32), 1) << "the padded row stride must not revisit the same shared-memory bank";

        EXPECT_NO_THROW((void)analyzer.suggest_padding(4, std::numeric_limits<int>::max() / 2));
        analyzer.enable_padding_hints(previous_hints);
    }

    TEST_F(ToolsTest, BankConflictDetection) {
        int conflicts = detect_bank_conflicts(nullptr, 64, 32);
        // A stride of 32 over 64 elements visits indices 0 and 32; for each i the scan
        // examines j in (i, i+stride).
        EXPECT_GE(conflicts, 0);
        EXPECT_LE(conflicts, 64) << "a conflict count cannot exceed the number of elements examined";
        // Stride == num_elements visits exactly one group; stride 1 has no inner loop at all.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 64, 1), 0) << "consecutive elements land in distinct banks";
    }

    // A non-positive stride would loop forever or walk backwards; reject it as a caller error.
    TEST_F(ToolsTest, BankConflictDetectionRejectsANonPositiveStride) {
        for (int bad_stride : {0, -1, -32}) {
            EXPECT_THROW(detect_bank_conflicts(nullptr, 64, bad_stride), std::invalid_argument) << "stride " << bad_stride << " would loop forever or read backwards";
        }

        // A degenerate element count is not an error: there is simply nothing to examine.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 0, 32), 0);
        EXPECT_EQ(detect_bank_conflicts(nullptr, -5, 32), 0);
    }

    TEST_F(ToolsTest, BankConflictDetectionFindsStrideConflicts) {
        // Stride 1: 32 lanes visit 32 distinct banks.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 32, 1), 0);
        // Stride 32: all 32 lanes hit bank 0, so 31 extra transactions.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 32, 32), 31);
        // Stride 2: 32 lanes hit 16 banks, 2 lanes per bank -> 16 extra transactions.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 32, 2), 16);
        // Two warps of stride 32 each contribute 31 conflicts.
        EXPECT_EQ(detect_bank_conflicts(nullptr, 64, 32), 62);
    }

    TEST_F(ToolsTest, BankConflictAnalysis) {
        BankConflictConfig config;
        config.block_size = 256;
        config.num_threads = 64;

        auto result = analyze_bank_conflicts(nullptr, 4096, config);
        EXPECT_EQ(result.potential_conflicts, 32);
        EXPECT_GE(result.suggested_padding, 0);
        EXPECT_FALSE(result.analysis.empty());
    }

    TEST_F(ToolsTest, TimelineVisualizerConstruction) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        EXPECT_EQ(visualizer.get_event_count(), 0);
    }

    // begin_event() allocates two events; a failure on the second create or on record must
    // release the first.
    TEST_F(ToolsTest, AFailedSecondEventCreateInBeginEventLeavesNothingBehind) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.enable();

        cuda_test::reset_event_count();

        // Let the first event through, fail the second.
        cuda_test::fail_event_after(1);
        EXPECT_THROW(visualizer.begin_event("probe"), std::exception);
        cuda_test::stop_failing_events();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "the event created before the failure must be destroyed";
    }

    // end_event() must destroy both CUDA events while still recording the completed pair.
    TEST_F(ToolsTest, ACompletedEventPairReleasesBothCudaEvents) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        visualizer.enable();

        cuda_test::reset_event_count();
        visualizer.begin_event("probe");
        visualizer.end_event("probe");

        EXPECT_EQ(visualizer.get_event_count(), 1) << "the pair must still be recorded";
        EXPECT_EQ(cuda_test::live_event_count(), 0) << "begin_event() creates two events; end_event() has to destroy them";
    }

    // clear() must also release handles associated with completed event pairs, not only
    // in-flight ones.
    TEST_F(ToolsTest, ClearReleasesNothingHeldByAFinishedEvent) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        visualizer.enable();

        cuda_test::reset_event_count();
        visualizer.begin_event("probe");
        visualizer.end_event("probe");
        visualizer.clear();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "clear() cannot release what end_event() already dropped";
    }

    TEST_F(ToolsTest, ClearKeepsFailedDestroyHandlesForRetryWithoutDoubleDestroy) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        visualizer.enable();

        cuda_test::reset_event_count();
        visualizer.begin_event("probe");

        cuda_test::fail_event_destroy_after(1);
        EXPECT_THROW(visualizer.clear(), std::exception);
        cuda_test::stop_failing_event_destroys();

        // The first handle was destroyed and removed; the second is still owned and must be released.
        EXPECT_NO_THROW(visualizer.clear());
        EXPECT_EQ(cuda_test::live_event_count(), 0) << "no event may be destroyed twice or leaked";
    }

    TEST_F(ToolsTest, TimelineTraceTimestampsAreNonNegativeAndStable) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        visualizer.enable();

        visualizer.record_kernel("kernel1", 1.0f);
        std::this_thread::sleep_for(std::chrono::milliseconds {2});
        const auto first = visualizer.get_trace_events();
        ASSERT_EQ(first.size(), 1u);
        EXPECT_GE(first.front().ts, 0);

        std::this_thread::sleep_for(std::chrono::milliseconds {2});
        const auto second = visualizer.get_trace_events();
        ASSERT_EQ(second.size(), 1u);
        EXPECT_EQ(second.front().ts, first.front().ts) << "exporting must not shift recorded timestamps";
    }

    TEST_F(ToolsTest, TimelineBeginEndTimestampIsNonNegative) {
        auto& visualizer = TimelineVisualizer::instance();
        visualizer.clear();
        visualizer.enable();

        visualizer.begin_event("probe");
        visualizer.end_event("probe");
        const auto traces = visualizer.get_trace_events();
        ASSERT_EQ(traces.size(), 1u);
        EXPECT_GE(traces.front().ts, 0);
    }

    TEST_F(ToolsTest, TimelineVisualizerRecordKernel) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.record_kernel("test_kernel", 1.5f);
        EXPECT_EQ(visualizer.get_event_count(), 1);
    }

    TEST_F(ToolsTest, TimelineVisualizerRecordMemoryOp) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.record_memory_op("memcpy", 1024, 0.5f);
        EXPECT_EQ(visualizer.get_event_count(), 1);
    }

    TEST_F(ToolsTest, TimelineVisualizerExport) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.record_kernel("kernel1", 1.0f);
        visualizer.record_memory_op("memcpy", 1024, 0.5f);

        // Both exports must create non-empty files containing the recorded event names.
        const std::string trace_path = nova::test::temp_path("nova_tools_trace_", ".json");
        const std::string json_path = nova::test::temp_path("nova_tools_timeline_", ".json");

        visualizer.export_chrome_trace(trace_path);
        visualizer.export_json(json_path);

        for (const std::string& path : {trace_path, json_path}) {
            std::ifstream file(path);
            ASSERT_TRUE(file.good()) << "the export did not create " << path;
            const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            EXPECT_FALSE(contents.empty()) << path << " is empty";
            EXPECT_NE(contents.find("kernel1"), std::string::npos) << path << " does not mention the recorded kernel";
            file.close();
            std::remove(path.c_str());
        }
    }

    TEST_F(ToolsTest, TimelineVisualizerEnable) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.enable();
        visualizer.record_kernel("kernel1", 1.0f);
        EXPECT_EQ(visualizer.get_event_count(), 1);
    }

    // Exported event names must be JSON-escaped (quotes, backslashes, newlines).
    TEST_F(ToolsTest, TimelineExportEscapesTheEventName) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.record_kernel("quote\"inside\\and\nnewline", 1.0f);

        const std::string trace_path = nova::test::temp_path("nova_tools_escape_trace_", ".json");
        const std::string json_path = nova::test::temp_path("nova_tools_escape_json_", ".json");
        visualizer.export_chrome_trace(trace_path);
        visualizer.export_json(json_path);

        for (const std::string& path : {trace_path, json_path}) {
            std::ifstream file(path);
            ASSERT_TRUE(file.good()) << "the export did not create " << path;
            const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            file.close();
            std::remove(path.c_str());

            ASSERT_FALSE(contents.empty()) << path << " is empty";
            EXPECT_NE(contents.find("quote\\\"inside"), std::string::npos) << "the embedded quote is not escaped in " << path << ":\n" << contents;
            EXPECT_NE(contents.find("\\\\and"), std::string::npos) << "the backslash is not escaped in " << path << ":\n" << contents;
            EXPECT_NE(contents.find("\\nnewline"), std::string::npos) << "the newline is not escaped in " << path << ":\n" << contents;
            EXPECT_EQ(contents.find("quote\"inside"), std::string::npos) << "a raw quote survives in " << path << ", so the file is not valid JSON:\n" << contents;
        }
    }

    TEST_F(ToolsTest, BandwidthAnalyzerConstruction) {
        BandwidthAnalyzer& analyzer = BandwidthAnalyzer::instance();
        analyzer.clear();

        auto stats = analyzer.get_stats();
        EXPECT_TRUE(stats.empty());
    }

    TEST_F(ToolsTest, BandwidthAnalyzerRecordOperation) {
        BandwidthAnalyzer& analyzer = BandwidthAnalyzer::instance();
        analyzer.clear();

        analyzer.record_operation("H2D", 1024 * 1024, 1.0f);
        analyzer.record_operation("D2H", 512 * 1024, 0.5f);

        auto stats = analyzer.get_stats();
        EXPECT_EQ(stats.size(), 2);
    }

    // Utilization divides recorded bytes/second by the decimal GB/s device peak. The peak is
    // read from device attributes here, independently of the analyzer.
    TEST_F(ToolsTest, BandwidthAnalyzerUtilizationStaysWithinOneHundredPercentAtPeak) {
        BandwidthAnalyzer& analyzer = BandwidthAnalyzer::instance();
        analyzer.clear();

        cudaDeviceProp prop {};
        int memory_clock_khz = 0;
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            GTEST_SKIP() << "no CUDA device to read a peak from";
        }
        if (cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, 0) != cudaSuccess || memory_clock_khz == 0 || prop.memoryBusWidth == 0) {
            GTEST_SKIP() << "no CUDA device to read a peak from";
        }

        // clock (GHz) * bytes per transfer * 2 transfers per clock, the hardware's published peak.
        const double hardware_peak_gbs = (memory_clock_khz / 1e6) * (prop.memoryBusWidth / 8.0) * 2.0;
        ASSERT_GT(hardware_peak_gbs, 0.0);

        // One second of transfer at exactly the hardware's peak.
        const size_t bytes = static_cast<size_t>(hardware_peak_gbs * 1e9);
        analyzer.record_operation("at-peak", bytes, 1000.0f);

        const float utilization = analyzer.get_utilization_percentage(0);
        EXPECT_GT(utilization, 0.0f) << "a recorded operation must produce a non-zero utilization";
        EXPECT_LE(utilization, 100.5f) << "a transfer at the hardware peak reported " << utilization << "%; a denominator below the real peak produces more than 100 here";
    }

    TEST_F(ToolsTest, BandwidthAnalyzerReport) {
        BandwidthAnalyzer& analyzer = BandwidthAnalyzer::instance();
        analyzer.clear();

        // 4096 bytes in 2 ms is 2.048 MB/s, i.e. 0.002048 GB/s.
        analyzer.record_operation("test_op", 4096, 2.0f);

        const auto stats = analyzer.get_stats();
        ASSERT_FALSE(stats.empty()) << "the recorded operation produced no statistics";
        ASSERT_EQ(stats.front().name, "test_op");
        EXPECT_EQ(stats.front().total_bytes, 4096u);
        EXPECT_FLOAT_EQ(stats.front().total_duration_ms, 2.0f);

        // bytes / (ms * 1e6) = GB/s
        const float expected_gbps = 4096.0f / (2.0f * 1e6f);
        EXPECT_NEAR(stats.front().bandwidth_gbps, expected_gbps, 1e-6f) << "bandwidth must be bytes over seconds in GB/s";

        analyzer.export_report("/tmp/bandwidth_report.md");
    }

    TEST_F(ToolsTest, TraceEventsGeneration) {
        TimelineVisualizer& visualizer = TimelineVisualizer::instance();
        visualizer.clear();

        visualizer.record_kernel("kernel1", 1.0f);
        visualizer.record_kernel("kernel2", 2.0f);

        auto traces = visualizer.get_trace_events();
        EXPECT_EQ(traces.size(), 2);
    }

    // suggest_padding() must honor the enable_padding_hints() switch.
    TEST_F(ToolsTest, DisablingPaddingHintsStopsSuggestPaddingFromSuggesting) {
        SharedMemoryAnalyzer& analyzer = SharedMemoryAnalyzer::instance();

        analyzer.enable_padding_hints(true);
        const int with_hints = analyzer.suggest_padding(4, 1024);
        EXPECT_GT(with_hints, 0) << "a layout that conflicts should get a non-zero suggestion";

        analyzer.enable_padding_hints(false);
        EXPECT_EQ(analyzer.suggest_padding(4, 1024), 0) << "hints are disabled, so no padding should be suggested";

        // Restore, since this is a singleton and other cases use it.
        analyzer.enable_padding_hints(true);
    }

}  // namespace cuda::tools::test
