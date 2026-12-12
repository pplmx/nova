// Property tests derived from defects this tree has fixed.
//
// Each property below is tied to a commit that fixed the corresponding defect, and is
// written so that the pre-fix implementation fails it. The manifest beside this file
// (fix_manifest.tsv) records that mapping; main() refuses to pass when a row names a
// property that is not registered here.
//
// These are properties rather than one-case regression tests: the generator varies the
// inputs, so a future change that only handles the recorded example still fails.

#include "property_test.hpp"

#include <cuda/algo/kernel_launcher.h>
#include <cuda/checkpoint/checkpoint_manager.h>
#include <cuda/error/cublas_error.hpp>
#include <cuda/error/cuda_error.hpp>
#include <cuda/error/degrade.hpp>
#include <cuda/error/timeout.hpp>
#include <cuda/error/timeout_context.hpp>
#include <cuda/graph/csr_graph.h>
#include <cuda/inference/beam_search.h>
#include <cuda/inference/speculative_decoding.h>
#include <cuda/memory/buffer-inl.h>
#include <cuda/memory/buffer.h>
#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/memory_error/memory_error_handler.h>
#include <cuda/memory_opt/memory_optimizer.h>
#include <cuda/multinode/multi_node_context.h>
#include <cuda/nccl/nccl_types.h>
#include <cuda/numeric/numeric.h>
#include <cuda/observability/kernel_stats.h>
#include <cuda/observability/timeline.h>
#include <cuda/performance/bandwidth/cache_analyzer.h>
#include <cuda/performance/bandwidth/roofline_model.h>
#include <cuda/performance/fusion/fusion_profitability.h>
#include <cuda/performance/nvblox_metrics.h>
#include <cuda/performance/profiler.h>
#include <cuda/pipeline/stage_balance.h>
#include <cuda/quantize/benchmark.hpp>
#include <cuda/tools/bank_conflict_analyzer.h>
#include <cuda/tools/timeline_visualizer.h>
#include <parallel/sort.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

    using nova::property::CheckProperty;
    using nova::property::RandomGenerator;
    using nova::property::TestResult;

    // 915a3d6: analyze_bank_conflicts() returned elements_per_bank rounded down to a
    // multiple of stride, which answered the same for the conflict-free stride 1 and the
    // worst-case stride 32. The contract is now the conflict degree gcd(stride, 32).
    bool BankConflictDegreeIsGcd(RandomGenerator& gen) {
        cuda::tools::BankConflictConfig config;
        config.block_size = static_cast<int>(gen.Uniform<int>(1, 1024));
        config.num_threads = (gen.Uniform<int>(0, 3) == 0) ? static_cast<int>(gen.Uniform<int>(0, 256)) : 0;
        config.check_padding = true;
        const size_t data_size = gen.Uniform<size_t>(0, 16384);

        const cuda::tools::BankConflictResult result = cuda::tools::analyze_bank_conflicts(nullptr, data_size, config);

        const int stride = config.num_threads > 0 ? config.num_threads : config.block_size;
        const int elements_per_bank = static_cast<int>(data_size / 4) / 32;
        const int expected = (stride > 1 && elements_per_bank > 0) ? std::gcd(stride, 32) : 0;
        if (result.potential_conflicts != expected) {
            return false;
        }

        // The reported degree is either "analysis did not run" or a divisor of the 32
        // banks; a value outside that set cannot describe any access pattern.
        if (result.potential_conflicts != 0 && 32 % result.potential_conflicts != 0) {
            return false;
        }

        // The suggested padding is a multiple of the 4-byte bank width, and never more
        // than the 16-stride search bound the implementation documents.
        if (result.suggested_padding < 4 || result.suggested_padding > 64 || result.suggested_padding % 4 != 0) {
            return false;
        }

        // The rendered report must not disagree with the struct it reports.
        return result.analysis.find(std::to_string(result.potential_conflicts)) != std::string::npos;
    }

    // 8ac7ef0: compute_average_kl_divergence() divided by history_.size(), but
    // compute_total_kl_divergence() skips entries whose probability underflows to zero.
    // The average must divide by the entries that actually contributed.
    bool KlAverageDividesByContributingEntries(RandomGenerator& gen) {
        cuda::inference::LogProbTracker tracker;
        const int count = gen.Uniform<int>(0, 12);

        size_t contributing = 0;
        double expected_total = 0.0;
        for (int i = 0; i < count; ++i) {
            // exp(-1e30) underflows to 0 in float, which is the case the numerator skips.
            const bool p_underflows = gen.Uniform<int>(0, 3) == 0;
            const bool q_underflows = gen.Uniform<int>(0, 3) == 0;
            const float log_p = p_underflows ? -1.0e30f : static_cast<float>(gen.UniformFloat<double>(-3.0, -0.01));
            const float log_q = (p_underflows || q_underflows) ? -1.0e30f : static_cast<float>(gen.UniformFloat<double>(-3.0, -0.01));
            tracker.record(i, log_p, log_q, true);

            const float p = std::exp(log_p);
            const float q = std::exp(log_q);
            if (p > 0.0f && q > 0.0f) {
                ++contributing;
                expected_total += static_cast<double>(p) * std::log(static_cast<double>(p) / q);
            }
        }

        const float total = tracker.compute_total_kl_divergence();
        const float average = tracker.compute_average_kl_divergence();
        if (!std::isfinite(total) || !std::isfinite(average)) {
            return false;
        }

        const double tolerance = 1e-4 * std::max(1.0, std::abs(expected_total));
        if (std::abs(static_cast<double>(total) - expected_total) > tolerance) {
            return false;
        }
        if (contributing == 0) {
            return average == 0.0f;
        }
        const double expected_average = expected_total / static_cast<double>(contributing);
        return std::abs(static_cast<double>(average) - expected_average) <= tolerance;
    }

    // 9ae219a: CSRGraph cast its int dimensions straight to size_t, so -1 vertices
    // allocated zero ints and -1 edges asked for 2^64-1. Negative dimensions must be
    // refused as arguments; zero stays a legal empty graph.
    bool CsrGraphRejectsNegativeDimensions(RandomGenerator& gen) {
        const int vertices = (gen.Uniform<int>(0, 1) == 0) ? -static_cast<int>(gen.Uniform<int>(1, 1000)) : static_cast<int>(gen.Uniform<int>(0, 1000));
        const int edges = (gen.Uniform<int>(0, 1) == 0) ? -static_cast<int>(gen.Uniform<int>(1, 1000)) : static_cast<int>(gen.Uniform<int>(0, 1000));

        if (vertices < 0 || edges < 0) {
            try {
                cuda::graph::CSRGraph graph(vertices, edges);
                (void)graph;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                // A bad_alloc or bad_array_new_length names the allocation, not the argument.
                return false;
            }
            return false;
        }

        cuda::graph::CSRGraph graph(vertices, edges);
        return graph.vertices() == vertices && graph.edges() == edges;
    }

    // 505e79f9e5: record_copy() divided by time_ms without a guard, so one zero-duration
    // sample left the accumulated average infinite forever. A non-positive duration must
    // contribute nothing.
    bool BandwidthTrackerIgnoresNonPositiveDurations(RandomGenerator& gen) {
        cuda::performance::MemoryBandwidthTracker tracker;
        const int count = gen.Uniform<int>(1, 20);

        double expected_sum = 0.0;
        for (int i = 0; i < count; ++i) {
            const size_t bytes = gen.Uniform<size_t>(0, 1 << 20);
            const bool non_positive = gen.Uniform<int>(0, 2) == 0;
            const float time_ms = non_positive ? static_cast<float>(gen.UniformFloat<double>(-2.0, 0.0)) : static_cast<float>(gen.UniformFloat<double>(0.001, 4.0));
            tracker.record_copy(bytes, time_ms);
            if (time_ms > 0.0f) {
                expected_sum += (static_cast<double>(bytes) / 1e9) / (static_cast<double>(time_ms) / 1e3);
            }
        }

        const float average = tracker.get_average_bandwidth();
        if (!std::isfinite(average)) {
            return false;
        }
        const double expected = expected_sum / static_cast<double>(count);
        return std::abs(static_cast<double>(average) - expected) <= 1e-4 * std::max(1.0, expected);
    }

    // 11c65c2f13 and 63857d689d: the global utilization accessor divided by a zero peak
    // and returned infinity, and each per-direction accessor divided the mean of ALL
    // directions by its own peak. Both are checked over random samples and peaks.
    bool RooflineUtilizationUsesItsOwnPeakAndStaysFinite(RandomGenerator& gen) {
        cuda::performance::bandwidth::BandwidthUtilizationTracker tracker;
        const double h2d_peak = gen.Uniform<int>(0, 1) ? 0.0 : gen.UniformFloat<double>(0.0, 100.0);
        const double d2h_peak = gen.Uniform<int>(0, 1) ? 0.0 : gen.UniformFloat<double>(0.0, 100.0);
        const double d2d_peak = gen.Uniform<int>(0, 1) ? 0.0 : gen.UniformFloat<double>(0.0, 2000.0);
        tracker.set_peak_bandwidth(h2d_peak, d2h_peak, d2d_peak);

        const int samples = gen.Uniform<int>(0, 8);
        double h2d_sum = 0.0;
        double d2h_sum = 0.0;
        double d2d_sum = 0.0;
        size_t h2d_count = 0;
        size_t d2h_count = 0;
        size_t d2d_count = 0;
        double all_sum = 0.0;
        for (int i = 0; i < samples; ++i) {
            const double bandwidth = gen.UniformFloat<double>(0.0, 2000.0);
            switch (gen.Uniform<int>(0, 2)) {
                case 0:
                    tracker.add_h2d_sample(bandwidth, 1024, 1000);
                    h2d_sum += bandwidth;
                    ++h2d_count;
                    break;
                case 1:
                    tracker.add_d2h_sample(bandwidth, 1024, 1000);
                    d2h_sum += bandwidth;
                    ++d2h_count;
                    break;
                default:
                    tracker.add_d2d_sample(bandwidth, 1024, 1000);
                    d2d_sum += bandwidth;
                    ++d2d_count;
                    break;
            }
            all_sum += bandwidth;
        }

        const auto close = [](double actual, double expected) { return std::abs(actual - expected) <= 1e-6 * std::max(1.0, std::abs(expected)); };
        const auto direction = [&](double sum, size_t count, double peak) { return (count == 0 || peak <= 0.0) ? 0.0 : (sum / static_cast<double>(count)) / peak * 100.0; };
        const double all_mean = samples == 0 ? 0.0 : all_sum / static_cast<double>(samples);
        const double global_expected = (samples == 0 || d2d_peak <= 0.0) ? 0.0 : all_mean / d2d_peak * 100.0;

        return std::isfinite(tracker.utilization_percent()) && std::isfinite(tracker.h2d_utilization_percent()) && std::isfinite(tracker.d2h_utilization_percent())
               && std::isfinite(tracker.d2d_utilization_percent()) && close(tracker.utilization_percent(), global_expected)
               && close(tracker.h2d_utilization_percent(), direction(h2d_sum, h2d_count, h2d_peak))
               && close(tracker.d2h_utilization_percent(), direction(d2h_sum, d2h_count, d2h_peak))
               && close(tracker.d2d_utilization_percent(), direction(d2d_sum, d2d_count, d2d_peak));
    }

    // 6e27cb7fad: bitonicSort left the padded tail uninitialised when the pad grid was
    // sized from the pad count, and the bitonic network then sorted that garbage into the
    // result. The property picks sizes that need padding and compares against std::sort.
    bool BitonicSortMatchesStdSort(RandomGenerator& gen) {
        const size_t size = gen.Uniform<size_t>(513, 1500);
        std::vector<int> input(size);
        for (int& value : input) {
            value = gen.Uniform<int>(-1000, 1000);
        }

        cuda::memory::Buffer<int> device_input(size);
        cuda::memory::Buffer<int> device_output(size);
        device_input.copy_from(input.data(), size);
        cuda::parallel::bitonicSort(device_input, device_output, size);

        std::vector<int> actual(size);
        device_output.copy_to(actual.data(), size);
        std::sort(input.begin(), input.end());
        return actual == input;
    }

    // 4d71c81dfd: oddEvenSort divided its grid by the block size twice, so inputs above
    // one block only had their first 512 elements compared. Sizes above that bound are
    // checked against std::sort.
    bool OddEvenSortMatchesStdSort(RandomGenerator& gen) {
        const size_t size = gen.Uniform<size_t>(513, 1200);
        std::vector<int> input(size);
        for (int& value : input) {
            value = gen.Uniform<int>(-1000, 1000);
        }

        cuda::memory::Buffer<int> device_input(size);
        cuda::memory::Buffer<int> device_output(size);
        device_input.copy_from(input.data(), size);
        cuda::parallel::oddEvenSort(device_input, device_output, size);

        std::vector<int> actual(size);
        device_output.copy_to(actual.data(), size);
        std::sort(input.begin(), input.end());
        return actual == input;
    }

    // Not from a fix commit: found while optimizing the sort path on 2026-12-12.
    // bitonicSort padded a floating-point array with T{} (zero) instead of an element
    // that sorts after every input. For an all-positive input the zeros sort to the
    // front and are copied into the result: 1000 values in [1, 37] produced 888 wrong
    // entries. The property picks sizes on both sides of the 1024-element single-block
    // boundary and strictly positive values.
    bool BitonicFloatPaddingSortsAfterInput(RandomGenerator& gen) {
        const size_t size = gen.Uniform<size_t>(2, 1100);
        std::vector<float> input(size);
        for (float& value : input) {
            value = std::abs(static_cast<float>(gen.UniformFloat<double>(-37.0, 37.0))) + 0.5f;
        }

        cuda::memory::Buffer<float> device_input(size);
        cuda::memory::Buffer<float> device_output(size);
        device_input.copy_from(input.data(), size);
        cuda::parallel::bitonicSort(device_input, device_output, size);

        std::vector<float> actual(size);
        device_output.copy_to(actual.data(), size);
        std::sort(input.begin(), input.end());
        return actual == input;
    }

    // Not from a fix commit: found by the Z3 model of the block counter and reproduced
    // against this class on 2026-12-12. Two defects shared one root cause, the release
    // path:
    //
    //   - free() erased sequence_blocks_[id] only through merge_prefix_blocks(), which
    //     it called only when prefix caching was enabled, so a second free corrupted
    //     the counters (allocated=-2, free=6 on a 4-block pool).
    //   - a forked block was freed while the source still listed it, so freeing the
    //     source double-freed it.
    //   - merge_prefix_blocks() cleared shared_by when a used reference reached 1,
    //     losing the last fork's ownership of a block after the source had been freed.
    //     The seed sweep below found it; the first two were found by the Z3 model.
    //
    // The property drives random allocate/free/fork/merge/evict sequences and checks
    // the accounting identities after every operation: allocated + free == total,
    // free-count accessor agreement, allocated == distinct in-use blocks, every listed
    // block in use, and ref_count == the number of sequences listing the block.
    bool KvCacheAccountingInvariantsHold(RandomGenerator& gen) {
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_heads = 1;
        config.head_dim = 1;
        config.block_size_tokens = 16;
        config.num_blocks = 8;
        config.num_layers = 1;
        config.enable_prefix_caching = true;
        config.enable_sink_separation = false;
        config.enable_dynamic_block_sizing = false;
        config.available_block_sizes = {16};
        cuda::memory::KVCacheAllocator allocator(config);

        const auto invariants_hold = [&allocator]() -> bool {
            const cuda::memory::KVCacheStats stats = allocator.get_stats();
            if (stats.allocated_blocks < 0 || stats.free_blocks < 0 || stats.allocated_blocks + stats.free_blocks != stats.total_blocks) {
                return false;
            }
            if (allocator.get_num_free_blocks() != stats.free_blocks) {
                return false;
            }

            std::map<int, int> holder_count;
            std::map<int, const cuda::memory::KVCacheBlock*> holder_block;
            for (const int64_t sequence : allocator.get_sequence_ids()) {
                for (const cuda::memory::KVCacheBlock* block : allocator.get_blocks(sequence)) {
                    if (block == nullptr || !block->in_use) {
                        return false;
                    }
                    ++holder_count[block->block_id];
                    holder_block[block->block_id] = block;
                }
            }

            if (static_cast<int>(holder_count.size()) != stats.allocated_blocks) {
                return false;
            }
            for (const auto& [block_id, count] : holder_count) {
                if (holder_block[block_id]->ref_count != count) {
                    return false;
                }
            }
            return true;
        };

        for (int step = 0; step < 60; ++step) {
            const int op = gen.Uniform<int>(0, 9);
            if (op < 4) {
                allocator.allocate(gen.Uniform<int64_t>(1, 4), gen.Uniform<int>(1, 32));
            } else if (op < 7) {
                // Deliberately allowed to free a sequence twice or one that was evicted:
                // both must be no-ops rather than counter changes.
                allocator.free(gen.Uniform<int64_t>(1, 6));
            } else if (op == 7) {
                allocator.fork_prefix_blocks(gen.Uniform<int64_t>(1, 4), 100 + step, gen.Uniform<int>(0, 2));
            } else if (op == 8) {
                if (step > 0) {
                    // Merge a fork from an earlier step, or a live source: both are
                    // valid uses of the entry point and both must leave the block
                    // counters consistent.
                    const int64_t target = (gen.Uniform<int>(0, 1) == 0) ? 100 + gen.Uniform<int>(0, step) : gen.Uniform<int64_t>(1, 4);
                    allocator.merge_prefix_blocks(target);
                }
            } else {
                allocator.evict(1);
            }

            if (!invariants_hold()) {
                return false;
            }
        }

        for (const int64_t sequence : allocator.get_sequence_ids()) {
            allocator.free(sequence);
        }
        return invariants_hold() && allocator.get_stats().allocated_blocks == 0;
    }

    // A caller-supplied name with one of the seven named JSON hazards, plus the text a correct
    // JSON writer must produce for it. Keeping the expected escape beside the raw byte means the
    // assertion below reads the contract rather than re-implementing the escaper.
    struct JsonHazardName {
        std::string raw;
        std::string escaped;
    };

    JsonHazardName MakeJsonHazardName(RandomGenerator& gen) {
        static const char* const raw_hazards[] = {"\"", "\\", "\n", "\r", "\t", "\b", "\f"};
        static const char* const escaped_hazards[] = {"\\\"", "\\\\", "\\n", "\\r", "\\t", "\\b", "\\f"};
        const int pick = gen.Uniform<int>(0, 6);
        const std::string prefix = "kernel_" + std::to_string(gen.Uniform<int>(0, 9999));
        const std::string suffix = "_tail";
        return {prefix + raw_hazards[pick] + suffix, prefix + escaped_hazards[pick] + suffix};
    }

    std::string TempPath(const char* name) {
        const char* dir = std::getenv("TMPDIR");
        return std::string(dir != nullptr ? dir : "/tmp") + "/" + name;
    }

    bool ReadTextFile(const std::string& path, std::string* content) {
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            return false;
        }
        std::ostringstream buffer;
        buffer << input.rdbuf();
        *content = buffer.str();
        return true;
    }

    size_t CountSubstring(const std::string& text, const std::string& needle) {
        size_t count = 0;
        for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + 1)) {
            ++count;
        }
        return count;
    }

    bool ContainsQuotedJsonValue(const std::string& document, const std::string& key, const std::string& escaped_value) {
        return document.find("\"" + key + "\": \"" + escaped_value + "\"") != std::string::npos;
    }

    // Whether every string value in @p document is parseable JSON. This walks the text instead of
    // re-implementing the writer's table: an unescaped quote changes the string state, a raw C0
    // control character is invalid inside a string, and a backslash must begin one of JSON's
    // escapes. A writer that emitted both the raw and the escaped form would still fail here.
    bool JsonStringContentsAreWellFormed(const std::string& document) {
        bool in_string = false;
        for (size_t i = 0; i < document.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(document[i]);
            if (!in_string) {
                if (c == '"') {
                    in_string = true;
                }
                continue;
            }
            if (c == '"') {
                in_string = false;
                continue;
            }
            if (c == '\\') {
                if (++i >= document.size()) {
                    return false;
                }
                const char escape = document[i];
                if (escape == 'u') {
                    if (i + 4 >= document.size()) {
                        return false;
                    }
                    for (size_t digit = 1; digit <= 4; ++digit) {
                        if (!std::isxdigit(static_cast<unsigned char>(document[i + digit]))) {
                            return false;
                        }
                    }
                    i += 4;
                } else if (std::string("\"\\/bfnrt").find(escape) == std::string::npos) {
                    return false;
                }
                continue;
            }
            if (c < 0x20) {
                return false;
            }
        }
        return !in_string;
    }

    // 5669671a6b: three JSON writers emitted caller-supplied names unescaped. Two are reachable
    // from a host-only build: Profiler::export_json() (kernel name, collective name and op_type)
    // and BenchmarkResult::save_json() (benchmark name). The third, sparse/roofline.hpp, queries
    // the device in its constructor and is not exercised here.
    bool ProfilerAndBenchmarkJsonEscapeCallerNames(RandomGenerator& gen) {
        const JsonHazardName hazard = MakeJsonHazardName(gen);
        const JsonHazardName op_hazard = MakeJsonHazardName(gen);

        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.reset();
        profiler.record_kernel(hazard.raw.c_str(), static_cast<float>(gen.UniformFloat<double>(0.001, 10.0)));
        profiler.record_collective(hazard.raw.c_str(), op_hazard.raw.c_str(), static_cast<float>(gen.UniformFloat<double>(0.001, 10.0)), gen.Uniform<int>(1, 8));

        const std::string profiler_path = TempPath("nova_property_profiler.json");
        profiler.export_json(profiler_path);
        std::string profiler_document;
        const bool profiler_read = ReadTextFile(profiler_path, &profiler_document);
        profiler.reset();
        if (!profiler_read) {
            return false;
        }
        // Both a kernel record and a collective record carry a "name"; both must be escaped, so the
        // escaped spelling has to appear twice, not merely once.
        if (CountSubstring(profiler_document, "\"name\": \"" + hazard.escaped + "\"") < 2) {
            return false;
        }
        if (!ContainsQuotedJsonValue(profiler_document, "op_type", op_hazard.escaped)) {
            return false;
        }
        if (!JsonStringContentsAreWellFormed(profiler_document)) {
            return false;
        }

        nova::quantize::benchmark::BenchmarkResult result;
        result.name = hazard.raw;
        result.throughput_gbps = static_cast<float>(gen.UniformFloat<double>(0.0, 100.0));
        result.latency_us = static_cast<float>(gen.UniformFloat<double>(0.0, 100.0));
        std::ostringstream benchmark_json;
        result.save_json(benchmark_json);
        const std::string benchmark_document = benchmark_json.str();
        return ContainsQuotedJsonValue(benchmark_document, "name", hazard.escaped) && JsonStringContentsAreWellFormed(benchmark_document);
    }

    // 86bcd72d75: NVBloxMetricsCollector::to_json() streamed the kernel name between quotes
    // unescaped, so a name with a quote produced a document no JSON reader can parse.
    bool NvBloxJsonEscapesKernelName(RandomGenerator& gen) {
        const JsonHazardName hazard = MakeJsonHazardName(gen);
        cuda::performance::KernelMetrics metrics;
        metrics.name = hazard.raw;
        metrics.latency_ns = gen.Uniform<uint64_t>(0, 1000000);
        metrics.throughput_gflops = gen.UniformFloat<double>(0.0, 1000.0);
        metrics.sm_occupancy = gen.UniformFloat<float>(0.0f, 1.0f);

        cuda::performance::NVBloxMetricsCollector collector;
        collector.record_kernel(metrics);
        const std::string document = collector.to_json();
        return ContainsQuotedJsonValue(document, "name", hazard.escaped) && JsonStringContentsAreWellFormed(document);
    }

    // 8e0d035f8d: the same collector's CSV writer wrapped the kernel name in quotes but did not
    // double a literal quote inside it (RFC 4180), which closed the field early and shifted every
    // later column by one. The name is the first CSV field, so it must be wrapped, with any quote
    // doubled, and followed by the column separator.
    bool NvBloxCsvQuotesKernelName(RandomGenerator& gen) {
        static const char* const raw_hazards[] = {"\"", ",", "\n"};
        const int pick = gen.Uniform<int>(0, 2);
        const std::string name = "kernel_" + std::to_string(gen.Uniform<int>(0, 9999)) + raw_hazards[pick] + "_tail";

        std::string expected_field = "\"";
        for (const char c : name) {
            if (c == '"') {
                expected_field += '"';
            }
            expected_field += c;
        }
        expected_field += '"';

        cuda::performance::KernelMetrics metrics;
        metrics.name = name;
        metrics.latency_ns = gen.Uniform<uint64_t>(0, 1000000);
        cuda::performance::NVBloxMetricsCollector collector;
        collector.record_kernel(metrics);
        const std::string csv = collector.to_csv();
        return csv.find(expected_field + ",") != std::string::npos;
    }

    // b22c35cfc0: FusionRecommendation::to_json() streamed the caller-supplied pattern name,
    // description and suggestion between quotes unescaped.
    bool FusionJsonEscapesCallerStrings(RandomGenerator& gen) {
        const JsonHazardName pattern_hazard = MakeJsonHazardName(gen);
        const JsonHazardName description_hazard = MakeJsonHazardName(gen);
        const JsonHazardName suggestion_hazard = MakeJsonHazardName(gen);

        cuda::performance::fusion::Operation first {};
        first.name = "first_" + std::to_string(gen.Uniform<int>(0, 9999));
        first.type = cuda::performance::fusion::OpType::Matmul;
        first.latency_ns = gen.Uniform<uint64_t>(1, 10000);
        first.flops = gen.Uniform<size_t>(1, 100000);
        first.bytes_accessed = gen.Uniform<size_t>(1, 100000);
        first.occupancy = gen.UniformFloat<float>(0.0f, 1.0f);

        cuda::performance::fusion::Operation second {};
        second.name = "second_" + std::to_string(gen.Uniform<int>(0, 9999));
        second.type = cuda::performance::fusion::OpType::Activation;
        second.latency_ns = gen.Uniform<uint64_t>(1, 10000);
        second.flops = gen.Uniform<size_t>(1, 100000);
        second.bytes_accessed = gen.Uniform<size_t>(1, 100000);
        second.occupancy = gen.UniformFloat<float>(0.0f, 1.0f);

        cuda::performance::fusion::FusionPattern pattern;
        pattern.name = pattern_hazard.raw;
        pattern.description = description_hazard.raw;
        pattern.ops = {first.type, second.type};
        pattern.estimated_speedup = gen.UniformFloat<double>(1.1, 4.0);

        const cuda::performance::fusion::FusionOpportunity opportunity(first, second, pattern, gen.Uniform<size_t>(0, 16));
        cuda::performance::fusion::FusionRecommendation recommendation(opportunity, cuda::performance::fusion::ConfidenceLevel::HIGH);
        recommendation.set_suggestion(suggestion_hazard.raw);

        const std::string document = recommendation.to_json();
        return ContainsQuotedJsonValue(document, "pattern", pattern_hazard.escaped) && ContainsQuotedJsonValue(document, "description", description_hazard.escaped)
               && ContainsQuotedJsonValue(document, "suggestion", suggestion_hazard.escaped) && JsonStringContentsAreWellFormed(document);
    }

    // 4db72c856c: TimelineVisualizer's chrome-trace and JSON exporters wrote event names
    // unescaped. The event name is caller-supplied, so a quote, backslash or newline in it made
    // the emitted document unparseable. Both exporters duplicated the mistake.
    bool TimelineExportersEscapeEventNames(RandomGenerator& gen) {
        const JsonHazardName hazard = MakeJsonHazardName(gen);
        cuda::tools::TimelineVisualizer& timeline = cuda::tools::TimelineVisualizer::instance();
        timeline.clear();
        timeline.enable();
        timeline.record_kernel(hazard.raw, static_cast<float>(gen.UniformFloat<double>(0.001, 5.0)));

        const std::string chrome_path = TempPath("nova_property_chrome_trace.json");
        const std::string summary_path = TempPath("nova_property_timeline.json");
        timeline.export_chrome_trace(chrome_path);
        timeline.export_json(summary_path);
        std::string chrome_document;
        std::string summary_document;
        const bool files_read = ReadTextFile(chrome_path, &chrome_document) && ReadTextFile(summary_path, &summary_document);
        timeline.clear();
        if (!files_read) {
            return false;
        }
        return ContainsQuotedJsonValue(chrome_document, "name", hazard.escaped) && JsonStringContentsAreWellFormed(chrome_document)
               && ContainsQuotedJsonValue(summary_document, "name", hazard.escaped) && JsonStringContentsAreWellFormed(summary_document);
    }

    // 10dc8c9be4: parse_op_type() tested Pooling's "max" keyword before Reduction's, so every name
    // holding both a reduction keyword and "max" classified as Pooling, and "softmax" was only
    // classified correctly because its test happened to run first. The distinguishing keyword must
    // decide, and softmax must be recognised as its own family.
    bool ParseOpTypeUsesDistinguishingKeywords(RandomGenerator& gen) {
        using cuda::performance::fusion::OpType;
        struct OpNameCase {
            const char* name;
            OpType expected;
        };
        static const OpNameCase cases[] = {
            {"reduce_max", OpType::Reduction},
            {"max_reduce", OpType::Reduction},
            {"sum_max", OpType::Reduction},
            {"max_sum", OpType::Reduction},
            {"reduce", OpType::Reduction},
            {"sum", OpType::Reduction},
            {"max_pool", OpType::Pooling},
            {"pool_max", OpType::Pooling},
            {"avg_max", OpType::Pooling},
            {"max", OpType::Pooling},
            {"pool", OpType::Pooling},
            {"avg", OpType::Pooling},
            {"softmax", OpType::Softmax},
        };
        const OpNameCase& chosen = cases[gen.Uniform<int>(0, static_cast<int>(sizeof(cases) / sizeof(cases[0])) - 1)];
        std::string name = std::string(chosen.name) + "_" + std::to_string(gen.Uniform<int>(0, 9999));
        if (gen.Uniform<int>(0, 1) == 0) {
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        }
        return cuda::performance::fusion::parse_op_type(name) == chosen.expected;
    }

    // 90624e7cd6: precision_level_name() answered "unknown" both for the enum's own sentinel and
    // for a value outside the enum, so a diagnostic could not tell a loop bound bug from corrupt
    // input. The sentinel must name itself, the three real levels must keep their names, and a
    // genuinely out-of-range value must stay unknown.
    bool PrecisionSentinelIsNamedDistinctly(RandomGenerator& gen) {
        const std::string high = nova::error::precision_level_name(nova::error::precision_level::high);
        const std::string medium = nova::error::precision_level_name(nova::error::precision_level::medium);
        const std::string low = nova::error::precision_level_name(nova::error::precision_level::low);
        const std::string sentinel = nova::error::precision_level_name(nova::error::precision_level::count);
        const std::string out_of_range = nova::error::precision_level_name(static_cast<nova::error::precision_level>(gen.Uniform<int>(4, 1000)));
        if (high != "FP64" || medium != "FP32" || low != "FP16") {
            return false;
        }
        if (sentinel != "count") {
            return false;
        }
        if (out_of_range != "unknown") {
            return false;
        }
        return sentinel != out_of_range && sentinel != high && sentinel != medium && sentinel != low;
    }

    // 7366e40651: nccl_type_size() labelled the nine dtypes with names that did not match their
    // numeric values, so five widths were wrong; the null-comms fallback then copied too few or
    // too many bytes. A dtype this function does not know must be refused, not guessed.
    bool NcclTypeSizeCopiesEachWidth(RandomGenerator& gen) {
        struct WidthCase {
            int dtype;
            size_t width;
        };
        static const WidthCase widths[] = {
            {ncclInt8, 1},
            {ncclUint8, 1},
            {ncclInt32, 4},
            {ncclUint32, 4},
            {ncclInt64, 8},
            {ncclUint64, 8},
            {ncclFloat16, 2},
            {ncclFloat32, 4},
            {ncclFloat64, 8},
            {ncclBfloat16, 2},
        };
        const WidthCase& chosen = widths[gen.Uniform<int>(0, static_cast<int>(sizeof(widths) / sizeof(widths[0])) - 1)];
        const size_t count = gen.Uniform<size_t>(1, 64);
        const size_t capacity = count * 8;
        std::vector<unsigned char> send(capacity);
        for (unsigned char& byte : send) {
            byte = static_cast<unsigned char>(gen.Uniform<int>(0, 255));
        }
        std::vector<unsigned char> recv(capacity, 0xa5);

        cuda::multinode::HierarchicalAllReduce reduce(nullptr, nullptr, nullptr, nullptr);
        reduce.all_reduce(send.data(), recv.data(), count, chosen.dtype, 0);

        const size_t written = count * chosen.width;
        if (!std::equal(send.begin(), send.begin() + static_cast<std::ptrdiff_t>(written), recv.begin())) {
            return false;
        }
        for (size_t i = written; i < capacity; ++i) {
            if (recv[i] != 0xa5) {
                return false;
            }
        }

        try {
            reduce.all_reduce(send.data(), recv.data(), 1, 1000, 0);
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    }

    // 729129b029: get_stats() returned a default-constructed KernelStats for a name the collector
    // never saw, leaking the min_time_us = DBL_MAX sentinel beside max_time_us = 0 and invocations
    // = 0. Nothing was measured for that name, so nothing is minimal either.
    bool KernelStatsSentinelNeverReachesCallers(RandomGenerator& gen) {
        cuda::observability::KernelStatsCollector collector;
        const std::string measured = "kernel_" + std::to_string(gen.Uniform<int>(0, 9999));
        const int launches = gen.Uniform<int>(1, 5);
        size_t total_blocks = 0;
        size_t last_threads = 0;
        for (int i = 0; i < launches; ++i) {
            const size_t blocks = gen.Uniform<size_t>(1, 256);
            last_threads = gen.Uniform<size_t>(32, 1024);
            total_blocks += blocks;
            collector.record_launch(measured.c_str(), blocks, last_threads);
        }

        const cuda::observability::KernelStats known = collector.get_stats(measured.c_str());
        // record_launch() only records geometry: it is not a timing, so nothing is minimal or
        // maximal and invocations stays zero until record_kernel() sees the name.
        if (known.invocations != 0 || known.blocks_launched != total_blocks || known.threads_per_block != last_threads) {
            return false;
        }
        if (known.min_time_us != 0.0 || known.max_time_us != 0.0 || known.total_time_us != 0.0 || known.avg_time_us != 0.0) {
            return false;
        }

        const std::string unknown = "never_launched_" + std::to_string(gen.Uniform<int>(0, 9999));
        const cuda::observability::KernelStats missing = collector.get_stats(unknown.c_str());
        return missing.invocations == 0 && missing.total_time_us == 0.0 && missing.min_time_us == 0.0 && missing.max_time_us == 0.0 && missing.avg_time_us == 0.0
               && missing.min_time_us <= missing.max_time_us;
    }

    // aafb284791: three checkpoint schedule setters accepted values that silently destroyed the
    // history. A retention count of zero or below deletes every checkpoint; a checkpoint interval
    // of zero or below makes every training step a checkpoint, the opposite of an interval. All
    // three must refuse a non-positive value instead of storing it.
    bool CheckpointSettersRejectNonPositiveValues(RandomGenerator& gen) {
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        const auto rejects = [](const auto& action) {
            try {
                action();
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };

        const int non_positive = -gen.Uniform<int>(0, 1000);
        if (!rejects([&] { manager.set_checkpoint_interval(non_positive); })) {
            return false;
        }
        if (!rejects([&] { manager.set_max_checkpoints_to_keep(non_positive); })) {
            return false;
        }
        if (!rejects([&] { manager.set_full_checkpoint_interval(non_positive); })) {
            return false;
        }

        const int positive = gen.Uniform<int>(1, 1000);
        try {
            manager.set_checkpoint_interval(positive);
            manager.set_max_checkpoints_to_keep(positive);
            manager.set_full_checkpoint_interval(positive);
        } catch (...) {
            return false;
        }
        return true;
    }

    // f41524dde5: the health monitor's thresholds, its check interval and the tensor-parallel
    // degree each accepted a value that disabled or inverted the feature they configure. The
    // threshold pair must keep warning strictly below critical and both inside [0, 1]; the
    // interval and the degree must be positive.
    bool MemorySettingsRejectFeatureDisablingValues(RandomGenerator& gen) {
        nova::memory::DeviceHealthMonitor& monitor = nova::memory::DeviceHealthMonitor::instance();
        const auto rejects = [](const auto& action) {
            try {
                action();
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };

        const float warning = gen.UniformFloat<float>(-0.5f, 1.2f);
        const float critical = gen.UniformFloat<float>(-0.5f, 1.2f);
        const bool thresholds_valid = warning >= 0.0f && critical <= 1.0f && warning < critical;
        const auto set_thresholds = [&] { monitor.set_memory_threshold(warning, critical); };
        if (thresholds_valid) {
            if (rejects(set_thresholds)) {
                return false;
            }
        } else if (!rejects(set_thresholds)) {
            return false;
        }

        if (!rejects([&] { monitor.set_check_interval(std::chrono::milliseconds(-gen.Uniform<int>(0, 5000))); })) {
            return false;
        }
        try {
            monitor.set_check_interval(std::chrono::milliseconds(gen.Uniform<int>(1, 5000)));
        } catch (...) {
            return false;
        }

        nova::memory::MemoryErrorHandler& handler = nova::memory::MemoryErrorHandler::instance();
        if (!rejects([&] { handler.set_current_tp_degree(-gen.Uniform<int>(0, 1000)); })) {
            return false;
        }
        const int positive_degree = gen.Uniform<int>(1, 64);
        try {
            handler.set_current_tp_degree(positive_degree);
        } catch (...) {
            return false;
        }
        return handler.get_recommended_tp_degree() >= 1;
    }

    // eab4189a821b: add_gradient() marked the accumulator as holding data only inside the
    // step-changed branch, so the very first microbatch -- the ordinary step-0 call on a fresh
    // accumulator -- left has_gradients_ false. is_ready_to_apply() then said "nothing to apply"
    // and get_accumulated_gradient() did not write the values it had just summed.
    bool GradientAccumulatorMarksFirstMicrobatch(RandomGenerator& gen) {
        const int max_steps = 1;
        cuda::memory_opt::GradientAccumulator accumulator(max_steps);
        const size_t size = gen.Uniform<size_t>(1, 32);
        std::vector<float> gradient(size);
        for (float& value : gradient) {
            value = static_cast<float>(gen.UniformFloat<double>(-8.0, 8.0));
        }

        accumulator.add_gradient(0, gradient.data(), size);
        if (accumulator.current_step() != 0 || accumulator.max_steps() != max_steps) {
            return false;
        }
        if (!accumulator.is_ready_to_apply()) {
            return false;
        }

        const float sentinel = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> accumulated(size, sentinel);
        accumulator.get_accumulated_gradient(accumulated.data());
        return accumulated == gradient;
    }

    // 7cf4cfe4c7ae: PoolTuningConfig::max_pool_size defaulted to `2 * 1024 * 1024 * 1024`,
    // which is 2^31 and overflows signed int to -2147483648. The intended 2 GiB cap became a
    // near-2^64 size_t, so the tuner's documented cap was effectively unbounded.
    bool DefaultPoolCapIsFiniteAndEnforced(RandomGenerator& gen) {
        cuda::memory_opt::AdaptiveMemoryPoolTuner& tuner = cuda::memory_opt::AdaptiveMemoryPoolTuner::instance();
        tuner.reset_stats();
        const cuda::memory_opt::PoolTuningConfig config;
        constexpr uint64_t kIntendedCap = 2ULL * 1024 * 1024 * 1024;
        if (config.max_pool_size != kIntendedCap || config.max_pool_size < config.initial_pool_size || config.max_pool_size > (8ULL * 1024 * 1024 * 1024)) {
            tuner.reset_stats();
            return false;
        }

        tuner.set_config(config);
        const size_t allocation = gen.Uniform<size_t>(32ULL * 1024 * 1024, 64ULL * 1024 * 1024);
        const int samples = gen.Uniform<int>(1, 8);
        for (int i = 0; i < samples; ++i) {
            tuner.record_allocation(allocation + static_cast<size_t>(i));
        }
        const size_t suggested = tuner.suggest_pool_size();
        tuner.reset_stats();
        tuner.set_config(cuda::memory_opt::PoolTuningConfig {});

        // Under enough pressure the adaptive formula asks for more than the cap; the cap is
        // what the caller configured and therefore the most the tuner may suggest.
        return suggested >= config.initial_pool_size && suggested <= kIntendedCap;
    }

    // df1913838a4a: MemoryOptimizationManager::get_stats() guarded the compression ratio on
    // total_original_bytes_ but divided by total_compressed_bytes_, so recording originals
    // before anything was compressed produced +inf. The two enable_* flags were stored but
    // reported nowhere, so a caller could not tell "compression off" from "nothing recorded".
    bool MemoryOptimizationStatsGuardCompression(RandomGenerator& gen) {
        cuda::memory_opt::MemoryOptimizationManager& manager = cuda::memory_opt::MemoryOptimizationManager::instance();
        const bool compression = gen.Uniform<int>(0, 1) != 0;
        const bool defragmentation = gen.Uniform<int>(0, 1) != 0;
        manager.reset_stats();
        manager.enable_checkpoint_compression(compression);
        manager.enable_defragmentation(defragmentation);

        const size_t original = gen.Uniform<size_t>(1, 1U << 20);
        manager.record_checkpoint_size(original, 0);
        cuda::memory_opt::MemoryOptimizationStats stats = manager.get_stats();
        // Nothing was compressed, so the only honest ratio is 1.0, not a division by zero.
        if (!std::isfinite(stats.compression_ratio) || stats.compression_ratio != 1.0f) {
            return false;
        }
        if (stats.original_bytes != original || stats.compressed_bytes != 0) {
            return false;
        }
        if (stats.compression_enabled != compression || stats.defragmentation_enabled != defragmentation) {
            return false;
        }

        const size_t compressed = gen.Uniform<size_t>(1, original);
        manager.record_checkpoint_size(original, compressed);
        stats = manager.get_stats();
        const float expected = static_cast<float>(2 * original) / static_cast<float>(compressed);
        const bool quotient_ok = std::isfinite(stats.compression_ratio) && std::abs(stats.compression_ratio - expected) <= 1e-5f * std::max(1.0f, expected);

        manager.enable_checkpoint_compression(true);
        manager.enable_defragmentation(true);
        manager.reset_stats();
        return quotient_ok;
    }

    // 05a2a05601d6: NVBloxMetricsCollector::reset() cleared samples and kernel metrics but left
    // the registered-metric registry populated, so registered_metric_count() kept reporting
    // process-lifetime totals instead of the state a fresh collector would have.
    bool NvBloxResetClearsRegisteredMetrics(RandomGenerator& gen) {
        cuda::performance::NVBloxMetricsCollector collector;
        const int count = gen.Uniform<int>(1, 5);
        for (int i = 0; i < count; ++i) {
            collector.register_metric("metric_" + std::to_string(i) + "_" + std::to_string(gen.Uniform<int>(0, 9999)), cuda::performance::MetricType::Latency);
        }
        if (collector.registered_metric_count() != static_cast<size_t>(count)) {
            return false;
        }

        cuda::performance::KernelMetrics metrics;
        metrics.name = "kernel_" + std::to_string(gen.Uniform<int>(0, 9999));
        metrics.latency_ns = gen.Uniform<uint64_t>(0, 1000000);
        collector.record_kernel(metrics);

        collector.reset();
        return collector.registered_metric_count() == 0 && collector.total_kernel_count() == 0 && collector.get_kernel_metrics().empty();
    }

    // 499a39ad0a6: scoped_timeout started two operations -- once through its timeout_context
    // member and again in its constructor body -- while its destructor ended only the member's,
    // leaking one tracked operation in the process-wide singleton on every scope exit.
    bool ScopedTimeoutRegistersExactlyOneOperation(RandomGenerator& gen) {
        nova::error::timeout_manager& manager = nova::error::timeout_manager::instance();
        manager.reset();
        nova::error::timeout_config config;
        config.watchdog_enabled = false;
        config.default_timeout = std::chrono::milliseconds(gen.Uniform<int>(100, 10000));
        manager.set_config(config);

        const size_t baseline = manager.active_count();
        bool registered_once = false;
        {
            nova::error::scoped_timeout timer("property_scope", std::chrono::milliseconds(gen.Uniform<int>(50, 5000)));
            registered_once = timer.context().is_tracked() && manager.active_count() == baseline + 1;
        }
        const bool released = manager.active_count() == baseline;
        manager.reset();
        return registered_once && released;
    }

    // ae74dad2da26: the watchdog held mutex_ while invoking the timeout callback, so a callback
    // that asked the manager about the operation it was handed (is_cancelled, get_remaining)
    // deadlocked. The same pass also re-reported an expired operation on every tick instead of
    // notifying once. The reentrant phase runs only after the single-notification phase passes,
    // because a reentrant probe hangs against the pre-fix code.
    bool ExpiredOperationIsNotifiedOnceAndCallbackMayReenter(RandomGenerator& gen) {
        nova::error::timeout_manager& manager = nova::error::timeout_manager::instance();
        const auto wait_for_callback = [](const std::atomic<size_t>& counter) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (counter.load() == 0 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };

        manager.reset();
        nova::error::timeout_config config;
        config.watchdog_enabled = true;
        config.watchdog_interval = std::chrono::milliseconds(1);
        config.default_timeout = std::chrono::milliseconds(5);
        manager.set_config(config);

        std::atomic<size_t> notifications {0};
        manager.set_callback([&notifications](nova::error::operation_id, std::error_code) { notifications.fetch_add(1); });
        const nova::error::operation_id first = manager.start_operation("property_notify_once", std::chrono::milliseconds(gen.Uniform<int>(2, 6)));
        wait_for_callback(notifications);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const size_t repeated = notifications.load();
        manager.end_operation(first);
        manager.reset();
        // An expired operation that is never ended must be reported exactly once, not once per tick.
        if (repeated != 1) {
            return false;
        }

        manager.set_config(config);
        std::atomic<size_t> reentrant {0};
        manager.set_callback([&manager, &reentrant](nova::error::operation_id fired, std::error_code) {
            // The natural callback asks about the operation it was told about; this must not
            // deadlock on the manager's own mutex.
            (void)manager.is_cancelled(fired);
            (void)manager.get_remaining(fired);
            reentrant.fetch_add(1);
        });
        const nova::error::operation_id second = manager.start_operation("property_reentrant", std::chrono::milliseconds(gen.Uniform<int>(2, 6)));
        wait_for_callback(reentrant);
        const size_t reentrant_calls = reentrant.load();
        manager.end_operation(second);
        manager.reset();
        return reentrant_calls == 1;
    }

    // 353c1ecf6e11: the Chrome-trace exporter wrote its metadata key as " exporter" with a
    // leading space, so a consumer looking up "exporter" found nothing, and it advertised pid 0
    // for every event because nothing seeded the process id. The metadata assertion carries the
    // reverse mutation; the pid assertion pins the second half of the same commit.
    bool TraceExportMetadataAndPid(RandomGenerator& gen) {
        cuda::observability::TimelineExporter& exporter = cuda::observability::TimelineExporter::instance();
        exporter.clear();
        const int expected_pid = cuda::observability::detail::current_process_id();
        if (expected_pid <= 0) {
            return false;
        }

        const std::string name = "event_" + std::to_string(gen.Uniform<int>(0, 9999));
        exporter.record_event(name.c_str(), "property", static_cast<int64_t>(gen.Uniform<uint64_t>(0, 1000000)));
        const std::string path = TempPath("nova_property_trace_export.json");
        const bool exported = exporter.export_to_file(path);
        std::string document;
        const bool read = exported && ReadTextFile(path, &document);
        exporter.clear();
        if (!read) {
            return false;
        }

        if (document.find("\"exporter\": \"Nova Timeline Exporter\"") == std::string::npos) {
            return false;
        }
        if (document.find("\" exporter\"") != std::string::npos) {
            return false;
        }
        if (document.find("\"pid\": " + std::to_string(expected_pid)) == std::string::npos) {
            return false;
        }
        return document.find("\"name\": \"" + name + "\"") != std::string::npos;
    }

    // 4ec9177aee7e: all four calc_grid_* helpers returned a zero-block grid for zero-size input,
    // which CUDA rejects as "invalid configuration argument"; a caller with an empty batch or a
    // graph with no vertices wanted a launch that does nothing. The clamp must still compute the
    // ordinary ceildiv for non-zero sizes, not return 1 everywhere.
    bool CalcGridClampsZeroSizedInput(RandomGenerator& gen) {
        const auto expected_blocks = [](size_t n, unsigned int block) { return static_cast<unsigned int>(n == 0 ? 1 : (n + block - 1) / block); };
        const dim3 block1d {static_cast<unsigned int>(gen.Uniform<int>(1, 1024)), 1, 1};
        const dim3 block2d {static_cast<unsigned int>(gen.Uniform<int>(1, 64)), static_cast<unsigned int>(gen.Uniform<int>(1, 64)), 1};
        const dim3 block3d {
            static_cast<unsigned int>(gen.Uniform<int>(1, 16)), static_cast<unsigned int>(gen.Uniform<int>(1, 16)), static_cast<unsigned int>(gen.Uniform<int>(1, 16))};

        const size_t zero = 0;
        const size_t nonzero1 = gen.Uniform<size_t>(1, 100000);
        const size_t nonzero2 = gen.Uniform<size_t>(1, 100000);
        const size_t nonzero3 = gen.Uniform<size_t>(1, 100000);

        const dim3 one_dimensional = cuda::detail::calc_grid_1d(zero, block1d);
        if (one_dimensional.x != 1 || one_dimensional.y != 1 || one_dimensional.z != 1) {
            return false;
        }
        const dim3 one_dimensional_sized = cuda::detail::calc_grid_1d(nonzero1, block1d);
        if (one_dimensional_sized.x != expected_blocks(nonzero1, block1d.x) || one_dimensional_sized.y != 1 || one_dimensional_sized.z != 1) {
            return false;
        }

        const dim3 two_dimensional = cuda::detail::calc_grid_2d(zero, zero, block2d);
        if (two_dimensional.x != 1 || two_dimensional.y != 1 || two_dimensional.z != 1) {
            return false;
        }
        const dim3 two_dimensional_sized = cuda::detail::calc_grid_2d(nonzero1, nonzero2, block2d);
        if (two_dimensional_sized.x != expected_blocks(nonzero1, block2d.x) || two_dimensional_sized.y != expected_blocks(nonzero2, block2d.y) || two_dimensional_sized.z != 1) {
            return false;
        }

        const dim3 three_dimensional = cuda::detail::calc_grid_3d(zero, zero, zero, block3d);
        if (three_dimensional.x != 1 || three_dimensional.y != 1 || three_dimensional.z != 1) {
            return false;
        }
        const dim3 three_dimensional_sized = cuda::detail::calc_grid_3d(nonzero1, nonzero2, nonzero3, block3d);
        return three_dimensional_sized.x == expected_blocks(nonzero1, block3d.x) && three_dimensional_sized.y == expected_blocks(nonzero2, block3d.y)
               && three_dimensional_sized.z == expected_blocks(nonzero3, block3d.z);
    }

    // 8ae64c772f23: StageBalanceValidator treated unprofiled gaps as zero-cost stages, so two
    // equal profiled times around a gap reported a mean divided by the gap slots and a bogus
    // variance; fastest_stage() then returned a gap index that held no profile at all. Negative
    // indices and non-finite times were also accepted: the first wrote before the vector, the
    // second made variance NaN and is_balanced() confidently false.
    bool StageBalanceCountsOnlyProfiledStages(RandomGenerator& gen) {
        cuda::pipeline::StageBalanceValidator validator;
        const int first_stage = gen.Uniform<int>(0, 2);
        const int second_stage = first_stage + gen.Uniform<int>(1, 4);
        const float first_time = static_cast<float>(gen.UniformFloat<double>(1.0, 20.0));
        float second_time = static_cast<float>(gen.UniformFloat<double>(1.0, 20.0));
        if (second_time == first_time) {
            second_time = first_time + 0.5f;
        }

        validator.profile_stage(first_stage, first_time);
        validator.profile_stage(second_stage, second_time);
        const double mean = (static_cast<double>(first_time) + second_time) / 2.0;
        const double variance = std::abs(static_cast<double>(first_time) - second_time) / (static_cast<double>(first_time) + second_time) * 100.0;
        const auto close = [](double actual, double expected) { return std::abs(actual - expected) <= 1e-4 * std::max(1.0, std::abs(expected)); };
        if (!close(validator.average_time_ms(), mean) || !close(validator.variance_percent(), variance)) {
            return false;
        }
        if (validator.is_balanced() != (variance < cuda::pipeline::StageBalanceValidator::BALANCE_THRESHOLD_PERCENT)) {
            return false;
        }
        const int slowest = first_time > second_time ? first_stage : second_stage;
        const int fastest = first_time < second_time ? first_stage : second_stage;
        if (validator.slowest_stage() != slowest || validator.fastest_stage() != fastest) {
            return false;
        }

        // The value checks are last: against the pre-fix code the statistics above already fail,
        // and the negative index would then write before the vector instead of throwing.
        const int invalid_stage = -gen.Uniform<int>(1, 10);
        try {
            validator.profile_stage(invalid_stage, 1.0f);
            return false;
        } catch (const std::invalid_argument&) {}
        const float nan_time = std::numeric_limits<float>::quiet_NaN();
        try {
            validator.profile_stage(0, nan_time);
            return false;
        } catch (const std::invalid_argument&) {}
        try {
            validator.profile_stage(0, -1.0f);
            return false;
        } catch (const std::invalid_argument&) {}
        return close(validator.average_time_ms(), mean);
    }

    // 7a525022ebe2: both recovery-hint tables were keyed on numeric literals that had drifted
    // from the enums, so hints were attached to the wrong error or unreachable: cudaErrorNotReady
    // is 600 but its hint sat on case 500, 201 is cudaErrorDeviceUninitialized but carried
    // InvalidContext advice, shared-object failure is 302 not 303, and cuBLAS statuses 11/13/14
    // carried the wrong hints while two status names were missing entirely.
    bool ErrorRecoveryHintsMatchTheirEnumerators(RandomGenerator& gen) {
        const nova::error::cuda_error_category cuda_category;
        if (std::string(cuda_category.recovery_hint(static_cast<int>(cudaErrorNotReady))).find("not yet complete") == std::string::npos) {
            return false;
        }
        const std::string uninitialized(cuda_category.recovery_hint(static_cast<int>(cudaErrorDeviceUninitialized)));
        if (uninitialized.find("initialized") == std::string::npos || uninitialized.find("Invalid device context") != std::string::npos) {
            return false;
        }
        if (std::string(cuda_category.recovery_hint(static_cast<int>(cudaErrorSharedObjectSymbolNotFound))).find("Shared library") == std::string::npos) {
            return false;
        }
        // 3 is not a CUDA error enumerator; the old table answered it with cudaInit advice.
        if (std::string(cuda_category.recovery_hint(3)).find("Consult CUDA documentation") == std::string::npos) {
            return false;
        }

        struct CudaHintCase {
            cudaError_t code;
            const char* needle;
        };
        static const CudaHintCase known_cases[] = {
            {cudaErrorMemoryAllocation, "batch size"},
            {cudaErrorInvalidDevice, "device ID"},
            {cudaErrorNoDevice, "No CUDA device"},
            {cudaErrorFileNotFound, "file paths"},
            {cudaErrorIllegalAddress, "indices"},
        };
        const CudaHintCase& chosen = known_cases[gen.Uniform<int>(0, static_cast<int>(sizeof(known_cases) / sizeof(known_cases[0])) - 1)];
        if (std::string(cuda_category.recovery_hint(static_cast<int>(chosen.code))).find(chosen.needle) == std::string::npos) {
            return false;
        }

        if (std::string(nova::error::cublas_status_name(CUBLAS_STATUS_MAPPING_ERROR)) != "CUBLAS_STATUS_MAPPING_ERROR") {
            return false;
        }
        if (std::string(nova::error::cublas_status_name(CUBLAS_STATUS_EXECUTION_FAILED)) != "CUBLAS_STATUS_EXECUTION_FAILED") {
            return false;
        }
        const nova::error::cublas_error_category cublas_category;
        if (std::string(cublas_category.recovery_hint(static_cast<int>(CUBLAS_STATUS_MAPPING_ERROR))).find("device-allocated") == std::string::npos) {
            return false;
        }
        return std::string(cublas_category.recovery_hint(static_cast<int>(CUBLAS_STATUS_EXECUTION_FAILED))).find("Kernel execution failed") != std::string::npos;
    }

    // 232d0ebe99a3: neither sampler validated the inputs it reads unconditionally. temperature
    // divides the logits, so 0 made every probability NaN; vocab_size was used to size vectors
    // and to read logits[0] before any check, so 0 aborted and a negative size surfaced as a
    // container error. The invalid-temperature probe runs before the invalid-vocabulary probe:
    // removal of the guard is detected by the missing exception, not by a crash.
    bool SamplerInputValidation(RandomGenerator& gen) {
        const int vocabulary = gen.Uniform<int>(1, 32);
        std::vector<float> logits(vocabulary);
        for (float& value : logits) {
            value = static_cast<float>(gen.UniformFloat<double>(-4.0, 4.0));
        }

        const int k = gen.Uniform<int>(1, vocabulary);
        cuda::inference::TopKSampler top_k(k);
        const std::vector<std::pair<int, float>> pairs =
            top_k.sample(logits.data(), vocabulary, static_cast<float>(gen.UniformFloat<double>(0.05, 2.0)), gen.Uniform<uint64_t>(0, 1000000));
        if (pairs.size() != static_cast<size_t>(std::min(k, vocabulary))) {
            return false;
        }
        double total = 0.0;
        float previous = std::numeric_limits<float>::infinity();
        for (const auto& [token, probability] : pairs) {
            // Probabilities that differ by less than the implementation's 1e-6 tie window may be
            // shuffled among themselves, so the order is non-increasing only within that window.
            if (token < 0 || token >= vocabulary || !std::isfinite(probability) || probability < 0.0f || probability > 1.0f || probability > previous + 1e-5f) {
                return false;
            }
            previous = probability;
            total += probability;
        }
        // Truncating to the k most likely tokens leaves a mass below one unless k covers the
        // whole vocabulary; the probabilities themselves are still the softmax over all of it.
        if (k == vocabulary ? std::abs(total - 1.0) > 1e-3 : (total <= 0.0 || total > 1.0 + 1e-3)) {
            return false;
        }

        cuda::inference::TopPSampler top_p(static_cast<float>(gen.UniformFloat<double>(0.2, 1.0)));
        const int sampled = top_p.sample(logits.data(), vocabulary, static_cast<float>(gen.UniformFloat<double>(0.05, 2.0)), gen.Uniform<uint64_t>(0, 1000000));
        if (sampled < 0 || sampled >= vocabulary) {
            return false;
        }

        const float invalid_temperature = gen.Uniform<int>(0, 1) == 0 ? 0.0f : -static_cast<float>(gen.UniformFloat<double>(0.05, 3.0));
        try {
            (void)top_k.sample(logits.data(), vocabulary, invalid_temperature, 1);
            return false;
        } catch (const std::invalid_argument&) {}
        try {
            (void)top_p.sample(logits.data(), vocabulary, invalid_temperature, 1);
            return false;
        } catch (const std::invalid_argument&) {}

        const int invalid_vocabulary = gen.Uniform<int>(0, 1) == 0 ? 0 : -gen.Uniform<int>(1, 16);
        try {
            (void)top_k.sample(logits.data(), invalid_vocabulary, 1.0f, 1);
            return false;
        } catch (const std::invalid_argument&) {}
        return true;
    }

    // c377b9034e51: BandwidthAnalysis stored the configured roofline peaks in four members that
    // nothing read. Every reported number came from RooflineModel::peaks() (queried at
    // construction) or from BandwidthUtilizationTracker (whose peaks stayed at their defaults),
    // so configuring a device had no effect on either half of the report.
    bool BandwidthPeaksReachReportedNumbers(RandomGenerator& gen) {
        cuda::performance::bandwidth::BandwidthAnalysis analysis;
        const double fp64 = gen.UniformFloat<double>(100.0, 5000.0);
        const double fp32 = gen.UniformFloat<double>(1000.0, 50000.0);
        const double fp16 = gen.UniformFloat<double>(2000.0, 100000.0);
        const double hbm = gen.UniformFloat<double>(100.0, 5000.0);
        const double sample = hbm * gen.UniformFloat<double>(0.0, 1.0);

        analysis.set_roofline_peak_flops(fp64, fp32, fp16);
        analysis.set_roofline_peak_bandwidth(hbm);
        analysis.add_bandwidth_sample(sample, 1024, 1000);
        const std::string report = analysis.get_report();

        const auto number_after = [&report](const std::string& key, double* value) {
            const size_t position = report.find(key);
            if (position == std::string::npos) {
                return false;
            }
            try {
                *value = std::stod(report.substr(position + key.size()));
            } catch (...) {
                return false;
            }
            return true;
        };
        const auto close = [](double actual, double expected, double tolerance) { return std::abs(actual - expected) <= tolerance; };

        double reported_fp64 = 0.0;
        double reported_fp32 = 0.0;
        double reported_bandwidth = 0.0;
        double reported_utilization = 0.0;
        if (!number_after("Peak FP64: ", &reported_fp64) || !number_after("Peak FP32: ", &reported_fp32) || !number_after("Peak Bandwidth: ", &reported_bandwidth)
            || !number_after("Utilization: ", &reported_utilization)) {
            return false;
        }
        // The report formats peaks to one decimal and utilization to two.
        if (!close(reported_fp64, fp64, 0.06) || !close(reported_fp32, fp32, 0.06) || !close(reported_bandwidth, hbm, 0.06)) {
            return false;
        }
        // A D2D sample is measured against the configured HBM peak, so the configured bandwidth
        // must also reach the tracker, not only the roofline model.
        const double expected_utilization = (sample / hbm) * 100.0;
        return close(reported_utilization, expected_utilization, 0.02);
    }

    float SquareFunction(float x) {
        return x * x;
    }

    // 07bb1e6bbd86: both integrators computed h = (b - a) / n, so n == 0 produced inf and every
    // field came back NaN. linear_interpolation sized its coefficients as (n - 1) * 2, which
    // underflows for n == 0 and asked the allocator for roughly 32 exabytes.
    bool IntegrationHandlesZeroIntervals(RandomGenerator& gen) {
        const float a = static_cast<float>(gen.UniformFloat<double>(-10.0, 10.0));
        const float b = a + static_cast<float>(gen.UniformFloat<double>(0.5, 10.0));
        const cuda::numeric::IntegrationResult trapezoid = cuda::numeric::trapezoidal_integration(SquareFunction, a, b, 0);
        const cuda::numeric::IntegrationResult simpson = cuda::numeric::simpson_integration(SquareFunction, a, b, 0);
        const auto empty_result_ok = [](const cuda::numeric::IntegrationResult& result) {
            return result.value == 0.0f && result.intervals == 0 && result.error_estimate == 0.0f && result.converged && std::isfinite(result.value)
                   && std::isfinite(result.error_estimate);
        };
        if (!empty_result_ok(trapezoid) || !empty_result_ok(simpson)) {
            return false;
        }

        std::vector<float> x = {a, b};
        std::vector<float> y = {a * a, b * b};
        const size_t point_count = gen.Uniform<size_t>(0, 1);
        const cuda::numeric::InterpolationResult fewer_than_two = cuda::numeric::linear_interpolation(x.data(), y.data(), point_count);
        if (fewer_than_two.n != point_count || fewer_than_two.x.size() != point_count || fewer_than_two.y.size() != point_count || fewer_than_two.coeffs.size() != 0) {
            return false;
        }

        // Two points still describe one segment; the underflow guard must not disable the routine.
        const cuda::numeric::InterpolationResult one_segment = cuda::numeric::linear_interpolation(x.data(), y.data(), 2);
        if (one_segment.n != 2 || one_segment.coeffs.size() != 2) {
            return false;
        }
        std::vector<float> coefficients(2);
        one_segment.coeffs.copy_to(coefficients.data(), 2);
        return std::isfinite(coefficients[0]) && std::isfinite(coefficients[1]);
    }

    // 0a621d497827: cubic_spline_interpolation wrote the linear form into the coefficient buffer
    // and left the cubic and quadratic slots at zero, so every segment was a straight line. It
    // also accepted repeated or decreasing knots, which divide by a zero-width segment.
    bool CubicSplineIsActuallyNaturalCubic(RandomGenerator& gen) {
        const size_t n = gen.Uniform<size_t>(3, 8);
        std::vector<float> x(n);
        std::vector<float> y(n);
        x[0] = static_cast<float>(gen.UniformFloat<double>(-2.0, 2.0));
        for (size_t i = 1; i < n; ++i) {
            x[i] = x[i - 1] + static_cast<float>(gen.UniformFloat<double>(0.2, 1.5));
        }
        const double phase = gen.UniformFloat<double>(-1.0, 1.0);
        const double frequency = gen.UniformFloat<double>(0.5, 2.0);
        for (size_t i = 0; i < n; ++i) {
            y[i] = static_cast<float>(std::sin(static_cast<double>(x[i]) * frequency + phase));
        }

        const cuda::numeric::InterpolationResult result = cuda::numeric::cubic_spline_interpolation(x.data(), y.data(), n);
        // The coefficient buffer stores four floats per segment and (as the implementation
        // allocates it) one spare segment; only the first n-1 segments are meaningful.
        if (result.n != n || result.coeffs.size() < 4 * (n - 1)) {
            return false;
        }
        std::vector<float> coefficients(4 * (n - 1));
        result.coeffs.copy_to(coefficients.data(), coefficients.size());

        const auto close = [](double actual, double expected) { return std::abs(actual - expected) <= 1e-3 * std::max(1.0, std::abs(expected)); };
        bool curved = false;
        for (size_t i = 0; i + 1 < n; ++i) {
            const double cubic = coefficients[4 * i + 0];
            const double quadratic = coefficients[4 * i + 1];
            const double linear = coefficients[4 * i + 2];
            const double constant = coefficients[4 * i + 3];
            const double width = static_cast<double>(x[i + 1]) - x[i];
            if (!close(constant, y[i]) || !close(cubic * width * width * width + quadratic * width * width + linear * width + constant, y[i + 1])) {
                return false;
            }
            if (std::abs(cubic) > 1e-5 || std::abs(quadratic) > 1e-5) {
                curved = true;
            }
            if (i + 2 < n) {
                const double left_curvature = 6.0 * cubic * width + 2.0 * quadratic;
                const double right_curvature = 2.0 * coefficients[4 * (i + 1) + 1];
                if (!close(left_curvature, right_curvature)) {
                    return false;
                }
            }
        }
        // The old implementation satisfied every knot and end condition by being linear.
        if (!curved) {
            return false;
        }

        const double last_width = static_cast<double>(x[n - 1]) - x[n - 2];
        const double last_cubic = coefficients[4 * (n - 2) + 0];
        const double last_quadratic = coefficients[4 * (n - 2) + 1];
        if (!close(2.0 * coefficients[1], 0.0) || !close(6.0 * last_cubic * last_width + 2.0 * last_quadratic, 0.0)) {
            return false;
        }

        std::vector<float> repeated = x;
        repeated[1] = repeated[0];
        try {
            (void)cuda::numeric::cubic_spline_interpolation(repeated.data(), y.data(), n);
            return false;
        } catch (const std::invalid_argument&) {}
        return true;
    }

    // 3de974025459: cubic_spline_interpolation had no n < 2 guard; `i < n - 1` with n == 0 ran
    // i < SIZE_MAX, reading past the caller's arrays and writing past a zero-sized allocation.
    bool CubicSplineAcceptsFewerThanTwoPoints(RandomGenerator& gen) {
        const float x0 = static_cast<float>(gen.UniformFloat<double>(-2.0, 2.0));
        const float y0 = static_cast<float>(gen.UniformFloat<double>(-2.0, 2.0));

        const cuda::numeric::InterpolationResult empty = cuda::numeric::cubic_spline_interpolation(nullptr, nullptr, 0);
        if (empty.n != 0 || empty.x.size() != 0 || empty.y.size() != 0 || empty.coeffs.size() != 0) {
            return false;
        }

        const float x1[1] = {x0};
        const float y1[1] = {y0};
        const cuda::numeric::InterpolationResult single = cuda::numeric::cubic_spline_interpolation(x1, y1, 1);
        if (single.n != 1 || single.x.size() != 1 || single.y.size() != 1) {
            return false;
        }

        // Two points describe one straight segment; the guard must not disable the routine.
        const float width = static_cast<float>(gen.UniformFloat<double>(0.5, 2.0));
        const float slope = static_cast<float>(gen.UniformFloat<double>(-3.0, 3.0));
        const float x2[2] = {x0, x0 + width};
        const float y2[2] = {y0, y0 + slope * width};
        const cuda::numeric::InterpolationResult two = cuda::numeric::cubic_spline_interpolation(x2, y2, 2);
        if (two.n != 2 || two.coeffs.size() < 4) {
            return false;
        }
        std::vector<float> coefficients(4);
        two.coeffs.copy_to(coefficients.data(), 4);
        return std::abs(coefficients[0]) <= 1e-6f && std::abs(coefficients[1]) <= 1e-6f && std::abs(coefficients[2] - slope) <= 1e-4f * std::max(1.0f, std::abs(slope))
               && std::abs(coefficients[3] - y0) <= 1e-4f * std::max(1.0f, std::abs(y0));
    }

    // ddc3c8770875: the degradation manager is a process-wide singleton and had no way to clear
    // its state: the installed callback, the quality threshold and every operation's precision
    // and score survived across scopes, so one test's callback could outlive the objects it
    // captured. reset() must restore all of it to defaults.
    bool DegradationResetClearsInstalledState(RandomGenerator& gen) {
        nova::error::degradation_manager& manager = nova::error::degradation_manager::instance();
        manager.reset();

        size_t callbacks = 0;
        manager.set_callback([&callbacks](const nova::error::degradation_event&) { ++callbacks; });
        nova::error::quality_threshold custom;
        custom.min_quality_score = gen.UniformFloat<double>(0.2, 0.5);
        custom.max_retry_before_degrade = gen.Uniform<int>(1, 9);
        custom.min_acceptable_precision = nova::error::precision_level::low;
        manager.set_threshold(custom);

        const std::string operation = "op_" + std::to_string(gen.Uniform<int>(0, 9999));
        manager.trigger_degradation(operation, nova::error::precision_level::medium, "property_probe");
        manager.record_quality(operation, 0.0);
        if (callbacks != 1 || !manager.should_degrade(operation)) {
            return false;
        }

        manager.reset();
        const nova::error::quality_threshold& defaults = manager.get_threshold();
        if (defaults.min_quality_score != 0.8 || defaults.max_retry_before_degrade != 3 || defaults.min_acceptable_precision != nova::error::precision_level::medium) {
            return false;
        }
        if (manager.get_precision(operation) != nova::error::precision_level::high || manager.should_degrade(operation)) {
            return false;
        }
        // A callback installed before reset() must not be invoked afterwards.
        manager.trigger_degradation(operation, nova::error::precision_level::low, "property_after_reset");
        const bool callback_cleared = callbacks == 1;
        manager.reset();
        return callback_cleared;
    }

    struct PropertyCase {
        const char* id;
        const char* description;
        bool (*run)(RandomGenerator&);
        const char* fixed_commit;
        size_t iterations;
    };

    const PropertyCase kProperties[] = {
        {"PROP-BANK-CONFLICT-GCD", "bank-conflict degree is gcd(stride, 32)", BankConflictDegreeIsGcd, "915a3d6", 200},
        {"PROP-KL-AVERAGE-CONTRIBUTING", "average KL divides by contributing entries", KlAverageDividesByContributingEntries, "8ac7ef0", 200},
        {"PROP-CSR-REJECT-NEGATIVE-DIMS", "CSRGraph rejects negative dimensions", CsrGraphRejectsNegativeDimensions, "9ae219a", 200},
        {"PROP-BW-TRACKER-ZERO-DURATION", "non-positive copy durations contribute nothing", BandwidthTrackerIgnoresNonPositiveDurations, "505e79f9e5", 200},
        {"PROP-ROOFLINE-UTILIZATION", "utilization is finite and uses its own direction", RooflineUtilizationUsesItsOwnPeakAndStaysFinite, "11c65c2f13", 200},
        {"PROP-BITONIC-SORT-PADDING", "padded bitonic sort matches std::sort", BitonicSortMatchesStdSort, "6e27cb7fad", 12},
        {"PROP-ODDEVEN-SORT-GRID", "odd-even sort matches std::sort above one block", OddEvenSortMatchesStdSort, "4d71c81dfd", 8},
        {"PROP-BITONIC-FLOAT-PADDING", "floating-point padding sorts after the input", BitonicFloatPaddingSortsAfterInput, "found-2026-12-12", 8},
        {"PROP-KV-CACHE-ACCOUNTING", "KV cache block counters survive random lifecycles", KvCacheAccountingInvariantsHold, "found-2026-12-12-formal", 15},
        {"PROP-PROFILER-BENCHMARK-JSON-ESCAPE", "profiler and benchmark JSON escape caller names", ProfilerAndBenchmarkJsonEscapeCallerNames, "5669671a6b", 100},
        {"PROP-NVBLOX-JSON-ESCAPE", "nvblox JSON escapes the kernel name", NvBloxJsonEscapesKernelName, "86bcd72d75", 100},
        {"PROP-NVBLOX-CSV-QUOTE", "nvblox CSV doubles quotes in the kernel name", NvBloxCsvQuotesKernelName, "8e0d035f8d", 100},
        {"PROP-FUSION-JSON-ESCAPE", "fusion JSON escapes caller-supplied strings", FusionJsonEscapesCallerStrings, "b22c35cfc0", 100},
        {"PROP-TIMELINE-JSON-ESCAPE", "timeline exporters escape event names", TimelineExportersEscapeEventNames, "4db72c856c", 100},
        {"PROP-PARSE-OP-TYPE", "overlapping op-name keywords classify by meaning", ParseOpTypeUsesDistinguishingKeywords, "10dc8c9be4", 200},
        {"PROP-PRECISION-LEVEL-NAME", "the precision sentinel is named distinctly", PrecisionSentinelIsNamedDistinctly, "90624e7cd6", 100},
        {"PROP-NCCL-TYPE-SIZE", "all_reduce fallback copies each dtype's real width", NcclTypeSizeCopiesEachWidth, "7366e40651", 200},
        {"PROP-KERNEL-STATS-SENTINEL", "unknown kernel stats carry no DBL_MAX sentinel", KernelStatsSentinelNeverReachesCallers, "729129b029", 100},
        {"PROP-CHECKPOINT-SETTERS", "checkpoint setters refuse non-positive values", CheckpointSettersRejectNonPositiveValues, "aafb284791", 200},
        {"PROP-MEMORY-SETTINGS-GUARDS", "memory settings refuse feature-disabling values", MemorySettingsRejectFeatureDisablingValues, "f41524dde5", 200},
        {"PROP-GRADIENT-FIRST-ADD", "the first microbatch marks the accumulator ready", GradientAccumulatorMarksFirstMicrobatch, "eab4189a821b", 200},
        {"PROP-POOL-DEFAULT-CAP", "the default pool cap is the intended finite 2 GiB", DefaultPoolCapIsFiniteAndEnforced, "7cf4cfe4c7ae", 100},
        {"PROP-MEMORY-OPT-COMPRESSION-STATS", "compression stats guard the divisor and report their flags", MemoryOptimizationStatsGuardCompression, "df1913838a4a", 100},
        {"PROP-NVBLOX-RESET-REGISTRY", "collector reset clears the registered-metric registry", NvBloxResetClearsRegisteredMetrics, "05a2a05601d6", 100},
        {"PROP-TIMEOUT-SCOPED-SINGLE-OP", "a scoped timeout tracks exactly one operation", ScopedTimeoutRegistersExactlyOneOperation, "499a39ad0a6", 200},
        {"PROP-TIMEOUT-NOTIFY-ONCE", "an expired operation is notified once without a deadlock", ExpiredOperationIsNotifiedOnceAndCallbackMayReenter, "ae74dad2da26", 4},
        {"PROP-TRACE-EXPORT-METADATA", "trace export names its exporter and its process", TraceExportMetadataAndPid, "353c1ecf6e11", 100},
        {"PROP-CALC-GRID-ZERO", "calc_grid clamps zero-size input to one block", CalcGridClampsZeroSizedInput, "4ec9177aee7e", 200},
        {"PROP-STAGE-BALANCE-PROFILED", "stage balance counts only profiled stages", StageBalanceCountsOnlyProfiledStages, "8ae64c772f23", 100},
        {"PROP-ERROR-RECOVERY-HINTS", "recovery hints key on their error enumerators", ErrorRecoveryHintsMatchTheirEnumerators, "7a525022ebe2", 100},
        {"PROP-SAMPLER-INPUT-VALIDATION", "samplers refuse non-positive temperature and vocabulary", SamplerInputValidation, "232d0ebe99a3", 100},
        {"PROP-BANDWIDTH-PEAKS-REPORTED", "configured bandwidth peaks reach the reported numbers", BandwidthPeaksReachReportedNumbers, "c377b9034e51", 40},
        {"PROP-INTEGRATION-ZERO-INTERVALS", "zero intervals integrate to zero without NaN", IntegrationHandlesZeroIntervals, "07bb1e6bbd86", 20},
        {"PROP-SPLINE-NATURAL-CUBIC", "the spline is the natural cubic its name promises", CubicSplineIsActuallyNaturalCubic, "0a621d497827", 40},
        {"PROP-SPLINE-SMALL-N", "fewer than two knots describe no segment", CubicSplineAcceptsFewerThanTwoPoints, "3de974025459", 40},
        {"PROP-DEGRADE-RESET", "degradation reset clears callback, threshold and state", DegradationResetClearsInstalledState, "ddc3c8770875", 100},
    };

    struct ManifestRow {
        std::string commit;
        std::string row_class;
        std::string executable_test;
    };

    std::vector<ManifestRow> ReadManifest(const std::string& path) {
        std::vector<ManifestRow> rows;
        std::ifstream input(path);
        if (!input) {
            return rows;
        }
        std::string line;
        if (!std::getline(input, line)) {
            return rows;
        }

        // Locate columns by name rather than position: the manifest also carries the
        // proposed property category, which is not an executable test id.
        std::vector<std::string> header;
        {
            std::istringstream stream(line);
            std::string field;
            while (std::getline(stream, field, '\t')) {
                header.push_back(field);
            }
        }
        const auto column = [&](const std::string& name) -> size_t {
            const auto it = std::find(header.begin(), header.end(), name);
            return it == header.end() ? header.size() : static_cast<size_t>(it - header.begin());
        };
        const size_t commit_column = column("commit");
        const size_t class_column = column("class");
        const size_t executable_column = column("executable_test");
        if (commit_column == header.size() || class_column == header.size() || executable_column == header.size()) {
            return rows;
        }

        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            std::vector<std::string> fields;
            std::istringstream stream(line);
            std::string field;
            while (std::getline(stream, field, '\t')) {
                fields.push_back(field);
            }
            // A trailing empty column (an unmapped row ends in a tab) is not returned by
            // std::getline, so a short row is padded rather than dropped.
            while (fields.size() < header.size()) {
                fields.emplace_back();
            }
            rows.push_back({fields[commit_column], fields[class_column], fields[executable_column]});
        }
        return rows;
    }

}  // namespace

int main(int argc, char** argv) {
    std::cout << "==============================================\n";
    std::cout << "  Fixed-Defect Property Tests\n";
    std::cout << "==============================================\n\n";

    uint64_t seed = 0;
    if (argc > 1) {
        seed = std::stoull(argv[1]);
    }

    size_t passed = 0;
    const size_t total = sizeof(kProperties) / sizeof(kProperties[0]);
    for (const PropertyCase& property : kProperties) {
        const TestResult result = CheckProperty(property.id, property.run, property.iterations, seed);
        std::cout << "[" << (result.passed ? "PASS" : "FAIL") << "] " << property.id << " - " << property.description << "\n";
        std::cout << "  Seed: " << result.seed << " | Iterations: " << result.iterations << " | Fixed by: " << property.fixed_commit << "\n";
        if (!result.passed) {
            std::cout << "  Reason: " << result.failure_reason << "\n";
        }
        std::cout << "\n";
        if (result.passed) {
            ++passed;
        }
    }

    // Coverage gate over the checked-in manifest. The default mode reports the gap and
    // fails only on an inconsistent row; strict mode (used by the goal's verification
    // script) additionally requires every product-behaviour row to name a registered
    // property.
    std::set<std::string> registered;
    for (const PropertyCase& property : kProperties) {
        registered.insert(property.id);
    }

    const char* manifest_path = std::getenv("NOVA_FIX_MANIFEST");
#ifdef NOVA_FIX_MANIFEST_PATH
    if (manifest_path == nullptr) {
        manifest_path = NOVA_FIX_MANIFEST_PATH;
    }
#endif
    bool manifest_consistent = true;
    size_t manifest_rows = 0;
    size_t product_rows = 0;
    size_t mapped = 0;
    size_t product_mapped = 0;
    if (manifest_path != nullptr) {
        for (const ManifestRow& row : ReadManifest(manifest_path)) {
            ++manifest_rows;
            const bool product = row.row_class == "product-behavior";
            if (product) {
                ++product_rows;
            }
            if (!row.executable_test.empty()) {
                if (registered.count(row.executable_test) != 0) {
                    ++mapped;
                    if (product) {
                        ++product_mapped;
                    }
                } else {
                    std::cout << "[FAIL] manifest row " << row.commit << " names unknown property " << row.executable_test << "\n";
                    manifest_consistent = false;
                }
            } else if (product) {
                // Not covered yet; reported below.
            }
        }
    }

    const bool require_full = std::getenv("NOVA_PROPERTY_REQUIRE_FULL") != nullptr;
    std::cout << "Manifest: " << mapped << "/" << manifest_rows << " fix commits and " << product_mapped << "/" << product_rows
              << " product defects mapped to an executable property";
    if (manifest_path == nullptr) {
        std::cout << " (no manifest path set)";
    }
    std::cout << "\n";

    if (require_full && manifest_path == nullptr) {
        std::cout << "[FAIL] strict coverage requested but no manifest path is set\n";
        manifest_consistent = false;
    }
    if (require_full && product_mapped != product_rows) {
        std::cout << "[FAIL] strict coverage: " << (product_rows - product_mapped) << " product defects have no executable property\n";
    }
    const bool coverage_ok = !require_full || (product_rows > 0 && product_mapped == product_rows);
    std::cout << "==============================================\n";
    std::cout << "Results: " << passed << "/" << total << " properties passed\n";
    std::cout << "Coverage gate: " << (coverage_ok ? "PASS" : "FAIL") << (require_full ? " (strict)" : " (reporting only)") << "\n";
    std::cout << "==============================================\n";

    return (passed == total && manifest_consistent && coverage_ok) ? 0 : 1;
}
