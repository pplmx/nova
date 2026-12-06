#include <gtest/gtest.h>
#include <algorithm>
#include <stdexcept>

#include "cuda_alloc_injection.h"

#include <cuda/performance/nvblox_metrics.h>
#include <cuda/performance/kernel_profiler.h>
#include <cuda/performance/metric_aggregators.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

namespace cuda::performance::test {

    class NVBloxMetricsTest : public ::testing::Test {
    protected:
        void SetUp() override { NVBloxMetricsCollector::instance().reset(); }

        void TearDown() override { NVBloxMetricsCollector::instance().reset(); }
    };

    TEST_F(NVBloxMetricsTest, KernelMetricsConstruction) {
        KernelMetrics km;
        EXPECT_EQ(km.name, "");
        EXPECT_EQ(km.latency_ns, 0u);
        EXPECT_EQ(km.throughput_gflops, 0.0);
        EXPECT_EQ(km.sm_occupancy, 0.0f);
        EXPECT_EQ(km.arithmetic_intensity, 0.0);
        EXPECT_EQ(km.memory_bandwidth_gbs, 0.0);
    }

    TEST_F(NVBloxMetricsTest, KernelMetricsWithValues) {
        KernelMetrics km;
        km.name = "test_kernel";
        km.latency_ns = 1000;
        km.throughput_gflops = 100.5;
        km.sm_occupancy = 0.75f;
        km.arithmetic_intensity = 32.0;
        km.memory_bandwidth_gbs = 500.0;

        EXPECT_EQ(km.name, "test_kernel");
        EXPECT_EQ(km.latency_ns, 1000u);
        EXPECT_DOUBLE_EQ(km.throughput_gflops, 100.5);
        EXPECT_FLOAT_EQ(km.sm_occupancy, 0.75f);
        EXPECT_DOUBLE_EQ(km.arithmetic_intensity, 32.0);
        EXPECT_DOUBLE_EQ(km.memory_bandwidth_gbs, 500.0);
    }

    TEST_F(NVBloxMetricsTest, RegisterMetric) {
        auto& collector = NVBloxMetricsCollector::instance();

        collector.register_metric("latency", MetricType::Latency);
        collector.register_metric("throughput", MetricType::Throughput);

        EXPECT_EQ(collector.registered_metric_count(), 2u);
    }

    TEST_F(NVBloxMetricsTest, AddSample) {
        auto& collector = NVBloxMetricsCollector::instance();

        collector.register_metric("test_metric", MetricType::Latency);
        collector.add_sample("test_metric", 1.5);
        collector.add_sample("test_metric", 2.5);

        auto samples = collector.get_metric_samples("test_metric");
        EXPECT_EQ(samples.size(), 2u);
        EXPECT_DOUBLE_EQ(samples[0].value, 1.5);
        EXPECT_DOUBLE_EQ(samples[1].value, 2.5);
    }

    // add_sample() takes two events through a short-circuiting condition:
    //
    //     if (cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess) { ... }
    //
    // When the second create fails the body is skipped, including the cudaEventDestroy(start) inside
    // it -- so the first event is never destroyed. The awkward condition is what makes this easy to
    // miss: the code reads as if it tolerates a failed create, and it does tolerate the failure, but
    // it leaks the success that preceded it.
    TEST_F(NVBloxMetricsTest, AFailedSecondEventCreateDoesNotLeakTheFirst) {
        auto& collector = NVBloxMetricsCollector::instance();
        collector.register_metric("probe", MetricType::Latency);

        cuda_test::reset_event_count();

        // Let the first event through, fail the second.
        cuda_test::fail_event_after(1);
        collector.add_sample("probe", 1.0);
        cuda_test::stop_failing_events();

        EXPECT_EQ(cuda_test::live_event_count(), 0) << "the event created before the failure must be destroyed";
    }

    TEST_F(NVBloxMetricsTest, RecordKernel) {
        auto& collector = NVBloxMetricsCollector::instance();

        KernelMetrics km;
        km.name = "kernel1";
        km.latency_ns = 100;
        collector.record_kernel(km);

        km.name = "kernel2";
        km.latency_ns = 200;
        collector.record_kernel(km);

        auto metrics = collector.get_kernel_metrics();
        EXPECT_EQ(metrics.size(), 2u);
        EXPECT_EQ(metrics[0].name, "kernel1");
        EXPECT_EQ(metrics[1].name, "kernel2");
    }

    TEST_F(NVBloxMetricsTest, ConcurrentMetricCollection) {
        auto& collector = NVBloxMetricsCollector::instance();

        std::vector<std::thread> threads;
        constexpr int num_threads = 4;
        constexpr int samples_per_thread = 100;

        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&collector, t]() {
                for (int i = 0; i < samples_per_thread; ++i) {
                    collector.add_sample("metric_" + std::to_string(t), static_cast<double>(i));
                }
            });
        }

        for (auto& thread : threads) {
            thread.join();
        }

        EXPECT_EQ(collector.total_kernel_count(), 0u);
        // There is no useful assertion on registered_metric_count() here. The previous line said
        // `EXPECT_GE(..., 0u)`, which is always true for a size_t, and the obvious tightening --
        // requiring it to be non-zero -- is also wrong: add_sample() records samples, not metrics,
        // so the count is legitimately 0 after this case. Asserting either would be noise, so the
        // line is removed rather than made to look meaningful. What this case actually checks is
        // that four threads hammering add_sample() concurrently leave total_kernel_count() at zero,
        // which the line above does.
    }

    // The move assignment took its two mutexes with two separate lock_guards, in the order written.
    // Two threads moving into each other therefore lock in opposite orders and deadlock:
    //
    //     a = std::move(b);   // holds a.mutex_, waits for b.mutex_
    //     b = std::move(a);   // holds b.mutex_, waits for a.mutex_
    //
    // Measured with a two-thread, 200-round loop and a barrier per round: the run hung until a
    // watchdog fired. Now a std::scoped_lock, which orders the two acquisitions internally.
    //
    // A deadlock would hang the suite rather than fail it, so the body runs on a worker thread the
    // case can wait on with a deadline. That way a regression is a failed assertion with a message,
    // not a stuck test binary.
    TEST_F(NVBloxMetricsTest, TwoCollectorsCanMoveAssignIntoEachOther) {
        std::atomic<bool> finished {false};

        std::thread worker([&finished] {
            for (int round = 0; round < 200; ++round) {
                NVBloxMetricsCollector a;
                NVBloxMetricsCollector b;
                std::atomic<int> ready {0};
                std::atomic<bool> go {false};

                std::thread t1([&] {
                    ready.fetch_add(1);
                    while (!go.load(std::memory_order_acquire)) {}
                    a = std::move(b);
                });
                std::thread t2([&] {
                    ready.fetch_add(1);
                    while (!go.load(std::memory_order_acquire)) {}
                    b = std::move(a);
                });
                while (ready.load() < 2) {}
                go.store(true, std::memory_order_release);

                t1.join();
                t2.join();
            }
            finished.store(true, std::memory_order_release);
        });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds {20};
        while (!finished.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds {10});
        }

        if (finished.load(std::memory_order_acquire)) {
            worker.join();
            SUCCEED() << "200 rounds of opposing move assignments completed";
        } else {
            // The worker is wedged in the deadlock; detaching lets the case report instead of hanging.
            worker.detach();
            FAIL() << "opposing move assignments deadlocked within 20s";
        }
    }

    TEST_F(NVBloxMetricsTest, ToJson) {
        auto& collector = NVBloxMetricsCollector::instance();

        collector.add_sample("latency", 1.0);
        collector.add_sample("latency", 2.0);

        KernelMetrics km;
        km.name = "test_kernel";
        km.latency_ns = 100;
        km.throughput_gflops = 50.0;
        collector.record_kernel(km);

        std::string json = collector.to_json();
        EXPECT_NE(json.find("test_kernel"), std::string::npos);
        EXPECT_NE(json.find("latency"), std::string::npos);
    }

    TEST_F(NVBloxMetricsTest, ToCsv) {
        auto& collector = NVBloxMetricsCollector::instance();

        KernelMetrics km;
        km.name = "kernel1";
        km.latency_ns = 100;
        km.throughput_gflops = 50.0;
        collector.record_kernel(km);

        std::string csv = collector.to_csv();
        EXPECT_NE(csv.find("kernel_name"), std::string::npos);
        EXPECT_NE(csv.find("kernel1"), std::string::npos);
    }

    // Same defect as the roofline exporter next door: the CSV writer wraps the caller-supplied
    // kernel name in double quotes -- correct, since the field may hold a comma -- but passes the
    // name through unchanged, so a name holding a quote closes the field early and shifts every
    // later column by one. RFC 4180 escapes such a quote by doubling it.
    //
    // The case above uses "kernel1", which holds neither hazard.
    // The metric name becomes a JSON KEY in to_json(), not a value:
    //
    //     oss << "    \"" << name << "\": [";
    //
    // and it arrives from add_sample(name, value), where the caller decides it. A quote in the
    // name breaks the key, and with it the whole document -- the surrounding object can no longer
    // be parsed even though every value inside it is well formed.
    //
    // The earlier sweeps for this defect looked at strings written between quotes as VALUES, which
    // is why a key escaped nothing and nothing noticed.
    TEST_F(NVBloxMetricsTest, AMetricNameWithAQuoteIsEscapedInJson) {
        auto& collector = NVBloxMetricsCollector::instance();
        collector.add_sample("metric\"quoted", 1.5);

        const std::string json = collector.to_json();

        ASSERT_FALSE(json.empty());
        EXPECT_NE(json.find("metric\\\"quoted"), std::string::npos) << "the metric name key is not escaped:\n" << json;
        EXPECT_EQ(json.find("\"metric\"quoted\""), std::string::npos) << "an unescaped quote survives in the key:\n" << json;
    }

    TEST_F(NVBloxMetricsTest, AKernelNameWithAQuoteIsEscapedInCsv) {
        auto& collector = NVBloxMetricsCollector::instance();

        KernelMetrics km;
        km.name = "matmul\"quoted";
        km.latency_ns = 100;
        collector.record_kernel(km);

        const std::string csv = collector.to_csv();

        EXPECT_NE(csv.find("\"matmul\"\"quoted\""), std::string::npos) << "the CSV field is not escaped by doubling:\n" << csv;
    }

    // The sweep above covered the metric name as a JSON KEY and the kernel name in CSV, and missed
    // the kernel name as a JSON VALUE -- the third of the three places a caller-supplied string
    // reaches an exporter. Measured before the fix, with km.name = "gemm\"quoted":
    //
    //     {"name": "gemm"quoted", "latency_ns": 1000, ...}
    //
    // which ends the value at the embedded quote and leaves the document unparseable. The name
    // arrives from record_kernel(), whose KernelMetrics::name is whatever a profiler label says.
    TEST_F(NVBloxMetricsTest, AKernelNameWithAQuoteIsEscapedInJson) {
        auto& collector = NVBloxMetricsCollector::instance();

        KernelMetrics km;
        km.name = "gemm\"quoted";
        km.latency_ns = 1000;
        collector.record_kernel(km);

        const std::string json = collector.to_json();

        ASSERT_FALSE(json.empty());
        EXPECT_NE(json.find("\"name\": \"gemm\\\"quoted\""), std::string::npos) << "the kernel name value is not escaped:\n" << json;
        EXPECT_EQ(json.find("\"gemm\"quoted\""), std::string::npos) << "an unescaped quote survives in the value:\n" << json;
    }

    // KernelMetrics carries six launch-geometry fields and neither exporter wrote them out:
    // measured with block 256x1x1 and grid 1024x1x1, to_json() and to_csv() both contained no
    // field beginning with "block" or "grid". The values survive record_kernel() -- it stores the
    // whole struct -- so the omission was in the writers, and a caller who recorded a launch
    // configuration got a report that silently dropped it. That geometry is what sm_occupancy
    // beside it is interpreted against.
    //
    // The two exporters also disagreed in the other direction: CSV emitted timestamp_ns and JSON
    // did not. Both now emit every field of KernelMetrics, so this pins the set rather than one
    // format.
    TEST_F(NVBloxMetricsTest, BothExportersCarryEveryKernelField) {
        auto& collector = NVBloxMetricsCollector::instance();

        KernelMetrics km;
        km.name = "saxpy";
        km.latency_ns = 1234;
        km.timestamp_ns = 987654321;
        km.block_x = 256;
        km.block_y = 2;
        km.block_z = 1;
        km.grid_x = 1024;
        km.grid_y = 8;
        km.grid_z = 1;
        collector.record_kernel(km);

        const std::string json = collector.to_json();
        ASSERT_FALSE(json.empty());

        // Each geometry value appears with its own key, so a writer that emitted the field without
        // the recorded value (or the value under another key) does not pass.
        const std::pair<const char*, uint32_t> expected[] = {
            {"block_x", 256},
            {"block_y", 2},
            {"block_z", 1},
            {"grid_x", 1024},
            {"grid_y", 8},
            {"grid_z", 1},
        };

        for (const auto& [key, value] : expected) {
            const std::string pair = std::string("\"") + key + "\": " + std::to_string(value);
            EXPECT_NE(json.find(pair), std::string::npos) << "to_json() does not carry " << key << ":\n" << json;
        }
        EXPECT_NE(json.find("\"timestamp_ns\": 987654321"), std::string::npos) << "to_json() drops the sample's timestamp:\n" << json;

        const std::string csv = collector.to_csv();
        const std::string header = csv.substr(0, csv.find('\n'));
        for (const auto& [key, value] : expected) {
            (void)value;
            EXPECT_NE(header.find(key), std::string::npos) << "to_csv() has no " << key << " column:\n" << header;
        }
        EXPECT_NE(header.find("timestamp_ns"), std::string::npos) << "to_csv() has no timestamp_ns column:\n" << header;

        // And the row must line up with the header it just grew.
        const auto fields = [](const std::string& line) { return static_cast<size_t>(std::count(line.begin(), line.end(), ',')) + 1; };
        ASSERT_GT(csv.size(), header.size() + 1);
        EXPECT_EQ(fields(csv.substr(header.size() + 1)), fields(header)) << "a data row does not match the header's column count:\n" << csv;
    }

    TEST_F(NVBloxMetricsTest, Reset) {
        auto& collector = NVBloxMetricsCollector::instance();

        collector.add_sample("test", 1.0);
        KernelMetrics km;
        km.name = "test";
        collector.record_kernel(km);

        EXPECT_EQ(collector.total_kernel_count(), 1u);

        collector.reset();

        EXPECT_EQ(collector.total_kernel_count(), 0u);
        EXPECT_TRUE(collector.get_metric_samples("test").empty());
    }

    TEST_F(NVBloxMetricsTest, CalculateArithmeticIntensity) {
        EXPECT_DOUBLE_EQ(calculate_arithmetic_intensity(1024, 64), 16.0);
        EXPECT_DOUBLE_EQ(calculate_arithmetic_intensity(512, 128), 4.0);
        EXPECT_DOUBLE_EQ(calculate_arithmetic_intensity(1024, 0), 0.0);
    }

    TEST_F(NVBloxMetricsTest, CalculateThroughput) {
        double gflops = calculate_throughput_gflops(1e9, 1e9);
        EXPECT_DOUBLE_EQ(gflops, 1.0);
    }

    TEST_F(NVBloxMetricsTest, CalculateMemoryBandwidth) {
        double gbs = calculate_memory_bandwidth_gbs(1e9, 1e9);
        EXPECT_DOUBLE_EQ(gbs, 1.0);
    }

    class KernelProfilerTest : public ::testing::Test {
    protected:
        void SetUp() override {
            KernelProfiler::instance().reset();
            KernelProfiler::instance().enable();
        }

        void TearDown() override { KernelProfiler::instance().reset(); }
    };

    TEST_F(KernelProfilerTest, EnableDisable) {
        auto& profiler = KernelProfiler::instance();

        EXPECT_TRUE(profiler.is_enabled());

        profiler.disable();
        EXPECT_FALSE(profiler.is_enabled());

        profiler.enable();
        EXPECT_TRUE(profiler.is_enabled());
    }

    // Regression: KernelProfiler::estimate_occupancy() computed
    //
    //     blocks_needed = ceil(threads_per_block / maxThreadsPerBlock)   // always 1
    //     active_blocks = min(max_blocks_per_sm, blocks_needed)          // always 1
    //
    // so the caller's max_blocks_per_sm argument had no effect at all, and the answer was the
    // occupancy of exactly one block per SM. Measured on this device (2048 threads per SM):
    // estimate_occupancy(1024, 1) and estimate_occupancy(1024, 64) both returned 0.5, where
    // two 1024-thread blocks fit and the answer is 1.0.
    //
    // The case is written against the device's own limits so it holds on any GPU, and the
    // discriminating assertion is that the SAME block size gives DIFFERENT answers for
    // different max_blocks_per_sm -- which the old implementation could never produce.
    TEST_F(KernelProfilerTest, OccupancyRespondsToTheBlocksPerSmArgument) {
        auto& profiler = KernelProfiler::instance();

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            GTEST_SKIP() << "no device to query";
        }
        const int block_size = std::min(prop.maxThreadsPerBlock, 256);
        const int blocks_that_fit = prop.maxThreadsPerMultiProcessor / block_size;
        if (blocks_that_fit < 2) {
            GTEST_SKIP() << "device holds fewer than two blocks of this size; the argument cannot be distinguished";
        }

        const float one_block = profiler.estimate_occupancy(block_size, 1);
        const float many_blocks = profiler.estimate_occupancy(block_size, blocks_that_fit);

        EXPECT_GT(one_block, 0.0f);
        EXPECT_LT(one_block, many_blocks) << "asking for more resident blocks must raise occupancy; it was ignored before";
        EXPECT_FLOAT_EQ(many_blocks, 1.0f) << "a block size that tiles the SM exactly reaches full occupancy";

        // Occupancy is a ratio and cannot exceed it.
        EXPECT_LE(profiler.estimate_occupancy(block_size, blocks_that_fit * 8), 1.0f) << "more blocks than fit cannot exceed 100%";

        // A block larger than the device allows cannot be launched; reporting a clamped
        // occupancy for it would describe a kernel that never runs.
        EXPECT_FLOAT_EQ(profiler.estimate_occupancy(prop.maxThreadsPerBlock * 2, 1), 0.0f);
        EXPECT_FLOAT_EQ(profiler.estimate_occupancy(0, 1), 0.0f);
        EXPECT_FLOAT_EQ(profiler.estimate_occupancy(block_size, 0), 0.0f);
    }

    TEST_F(KernelProfilerTest, OccupancyCalculator) {
        float occ = OccupancyCalculator::calculate_theoretical_occupancy(256, 32, 0, 0);
        EXPECT_GE(occ, 0.0f);
        EXPECT_LE(occ, 1.0f);
    }

    TEST_F(KernelProfilerTest, RecommendedBlockSize) {
        int block_size = OccupancyCalculator::recommended_block_size(32, 0, 0);
        EXPECT_GT(block_size, 0);
        EXPECT_LE(block_size, 1024);
    }

    class MetricAggregatorTest : public ::testing::Test {
    protected:
        void SetUp() override {
            ai_agg_.reset();
            flops_agg_.reset();
            bw_agg_.reset();
        }

        ArithmeticIntensityAggregator ai_agg_;
        FLOPsAggregator flops_agg_;
        BandwidthAggregator bw_agg_;
    };

    // Both accessors guard the empty case, and nothing exercises it. The guard in get_peak() is the
    // load-bearing one: without it the body is
    //
    //     return *std::max_element(samples_.begin(), samples_.end());
    //
    // which dereferences end() on an empty vector -- undefined behaviour, not merely a wrong number.
    // get_average() would divide by zero through compute_mean() and return NaN.
    //
    // Measured by mutation: removing either guard left every aggregator and metric case green, because
    // the existing cases only ever hold samples.
    TEST_F(MetricAggregatorTest, AnEmptyAggregatorReportsZeroRatherThanReadingPastTheEnd) {
        EXPECT_EQ(ai_agg_.get_average(), 0.0) << "an aggregator with no samples must report 0, not NaN";
        EXPECT_EQ(ai_agg_.get_peak(), 0.0) << "get_peak() dereferences max_element()'s result; on an empty vector that is end()";

        // The same after a reset, which is how every batch starts.
        ai_agg_.add_sample(1024, 64);
        ai_agg_.reset();
        EXPECT_EQ(ai_agg_.get_average(), 0.0);
        EXPECT_EQ(ai_agg_.get_peak(), 0.0);
    }

    TEST_F(MetricAggregatorTest, ArithmeticIntensity) {
        ai_agg_.add_sample(1024, 64);
        ai_agg_.add_sample(2048, 128);

        EXPECT_DOUBLE_EQ(ai_agg_.get_average(), 16.0);
        EXPECT_DOUBLE_EQ(ai_agg_.get_peak(), 16.0);
    }

    TEST_F(MetricAggregatorTest, ArithmeticIntensitySummary) {
        ai_agg_.add_sample(1024, 64);
        ai_agg_.add_sample(2048, 128);
        ai_agg_.add_sample(512, 32);

        auto summary = ai_agg_.get_summary();
        EXPECT_EQ(summary.name, "arithmetic_intensity");
        EXPECT_EQ(summary.sample_count, 3u);
        EXPECT_DOUBLE_EQ(summary.mean, 16.0);
    }

    TEST_F(MetricAggregatorTest, FLOPsAggregator) {
        flops_agg_.add_sample(1e9, 1e9);
        flops_agg_.add_sample(2e9, 1e9);

        EXPECT_DOUBLE_EQ(flops_agg_.get_achieved_gflops(), 1.5);
    }

    TEST_F(MetricAggregatorTest, FLOPsAggregatorEfficiency) {
        flops_agg_.set_device_peak_flops(1000.0, 2000.0, 4000.0);
        flops_agg_.add_sample(500e6, 1e9);

        double efficiency = flops_agg_.get_efficiency_percent();
        EXPECT_GT(efficiency, 0.0);
        EXPECT_LT(efficiency, 100.0);
    }

    // set_device_peak_flops() takes three peaks -- fp64, fp32, fp16 -- and only the fp64 one is
    // ever read: get_theoretical_gflops() returns it unconditionally and get_efficiency_percent()
    // divides by it unconditionally, so device_fp32_peak_ and device_fp16_peak_ are written and
    // never used. A kernel measured in fp16 is then reported as a fraction of the fp64 peak.
    //
    // The case above cannot see this: it asserts only that the efficiency is between 0 and 100,
    // which holds for any positive denominator.
    //
    // The aggregator has no precision selector, so the honest reading is that it reports the fp64
    // figure -- which is what get_theoretical_gflops() should say rather than implying it picks
    // one. This case pins that the value returned is the fp64 peak and NOT one of the others, so a
    // future change that starts consulting them is a deliberate one.
    TEST_F(MetricAggregatorTest, TheTheoreticalPeakIsTheFp64OneAndEfficiencyUsesIt) {
        flops_agg_.set_device_peak_flops(100.0, 200.0, 400.0);
        flops_agg_.add_sample(100e9, 1e9);  // achieved 100 GFLOP/s

        EXPECT_DOUBLE_EQ(flops_agg_.get_theoretical_gflops(), 100.0) << "the accessor reports the fp64 peak";
        EXPECT_DOUBLE_EQ(flops_agg_.get_efficiency_percent(), 100.0) << "100 achieved over the fp64 peak of 100 is 100%, not 50% or 25%";
    }

    TEST_F(MetricAggregatorTest, BandwidthAggregator) {
        bw_agg_.set_peak_bandwidths(20.0, 20.0, 900.0);
        bw_agg_.add_sample(1e9, 1e9, BandwidthAggregator::TransferType::HostToDevice);
        bw_agg_.add_sample(2e9, 1e9, BandwidthAggregator::TransferType::DeviceToHost);
        bw_agg_.add_sample(450e9, 1e9, BandwidthAggregator::TransferType::DeviceToDevice);

        EXPECT_DOUBLE_EQ(bw_agg_.get_h2d_bandwidth_gbs(), 1.0);
        EXPECT_DOUBLE_EQ(bw_agg_.get_d2h_bandwidth_gbs(), 2.0);
        EXPECT_NEAR(bw_agg_.get_d2d_bandwidth_gbs(), 450.0, 1.0);
    }

    TEST_F(MetricAggregatorTest, BandwidthUtilization) {
        bw_agg_.set_peak_bandwidths(20.0, 20.0, 900.0);
        bw_agg_.add_sample(10e9, 1e9, BandwidthAggregator::TransferType::HostToDevice);

        EXPECT_DOUBLE_EQ(bw_agg_.get_h2d_utilization_percent(), 50.0);
    }

    // The d2d peak default was written as `90.0 * 1024^3 / 1e9`, which applies a bytes-to-GiB
    // conversion to a plain GB/s literal and evaluates to 96.64 rather than 90. A transfer at
    // exactly 90 GB/s -- the rate the default names -- then reported 93.13% instead of 100.
    //
    // Every existing case calls set_peak_bandwidths() first, so none of them touched the
    // default. This one does not, which is the point.
    TEST_F(MetricAggregatorTest, TheDefaultD2dPeakIsTheNumberItSays) {
        BandwidthAggregator aggregator;

        // 90 GB of transfer in one second is 90 GB/s.
        aggregator.add_sample(90e9, 1e9, BandwidthAggregator::TransferType::DeviceToDevice);

        EXPECT_DOUBLE_EQ(aggregator.get_d2d_utilization_percent(), 100.0)
            << "a transfer at the default peak's own rate must be 100% of it; 93.13% is what a 1024^3 divisor on a GB/s literal produces";
    }

    TEST_F(MetricAggregatorTest, BandwidthSummary) {
        bw_agg_.add_sample(1e9, 1e9, BandwidthAggregator::TransferType::HostToDevice);

        auto summary = bw_agg_.get_summary(BandwidthAggregator::TransferType::HostToDevice);
        EXPECT_EQ(summary.name, "h2d_bandwidth_gbs");
        EXPECT_EQ(summary.sample_count, 1u);
    }

    TEST_F(MetricAggregatorTest, ComputeMean) {
        std::vector<double> samples = {1.0, 2.0, 3.0, 4.0, 5.0};
        EXPECT_DOUBLE_EQ(compute_mean(samples), 3.0);
    }

    TEST_F(MetricAggregatorTest, ComputeStdDev) {
        std::vector<double> samples = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};
        double stddev = compute_stddev(samples);
        EXPECT_NEAR(stddev, 2.138, 0.01);
    }

    TEST_F(MetricAggregatorTest, PipelineAggregation) {
        MetricAggregatorPipeline pipeline;
        pipeline.set_device_peak_specs(1000.0, 2000.0, 4000.0, 20.0, 20.0, 900.0);

        pipeline.add_arithmetic_sample(1024, 64);
        pipeline.add_flops_sample(1e9, 1e9);
        pipeline.add_bandwidth_sample(1e9, 1e9, BandwidthAggregator::TransferType::DeviceToDevice);

        auto summaries = pipeline.get_all_summaries();
        EXPECT_EQ(summaries.size(), 5u);
    }

    TEST_F(MetricAggregatorTest, PipelineReset) {
        MetricAggregatorPipeline pipeline;

        pipeline.add_arithmetic_sample(1024, 64);
        pipeline.add_flops_sample(1e9, 1e9);

        pipeline.reset();

        auto summaries = pipeline.get_all_summaries();
        for (const auto& s : summaries) {
            EXPECT_EQ(s.sample_count, 0u);
        }
    }

}  // namespace cuda::performance::test
