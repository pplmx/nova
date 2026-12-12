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

#include <cuda/graph/csr_graph.h>
#include <cuda/inference/speculative_decoding.h>
#include <cuda/memory/buffer-inl.h>
#include <cuda/memory/buffer.h>
#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/performance/bandwidth/roofline_model.h>
#include <cuda/performance/profiler.h>
#include <cuda/tools/bank_conflict_analyzer.h>
#include <parallel/sort.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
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
                    allocator.merge_prefix_blocks(100 + gen.Uniform<int>(0, step));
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
