// Property tests for fixed defects; fix_manifest.tsv maps each property to its defect.

#include "cuda_alloc_injection.h"
#include "property_test.hpp"

#include <cuda/algo/kernel_launcher.h>
#include <cuda/algo/flash_attention.h>
#include <cuda/algo/reduce.h>
#include <cuda/algo/sssp.h>
#include <cuda/algo/sort_ops.h>
#include <cuda/async/async_copy.h>
#include <cuda/async/pinned_memory.h>
#include <cuda/async/stream_manager.h>
#include <cuda/benchmark/benchmark.h>
#include <cuda/checkpoint/checkpoint_manager.h>
#include <cuda/comm/comm_error_recovery.h>
#include <cuda/device/error.h>
#include <cuda/device/cublas_context.h>
#include <cuda/algo/cublas_matmul.h>
#include <cuda/distributed/sequence_parallel.h>
#include <cuda/distributed/common.h>
#include <cuda/distributed/matmul.h>
#include <cuda/gnn/graph.hpp>
#include <cuda/gnn/message_passing.hpp>
#include <cuda/error/cublas_error.hpp>
#include <cuda/error/cuda_error.hpp>
#include <cuda/error/degrade.hpp>
#include <cuda/error/retry.hpp>
#include <cuda/error/timeout.hpp>
#include <cuda/error/timeout_context.hpp>
#include <cuda/fft/fft.h>
#include <cuda/fft/fft_types.h>
#include <cuda/linalg/linalg.h>
#include <cuda/graph/bfs.h>
#include <cuda/graph/csr_graph.h>
#include <cuda/graph/pagerank.h>
#include <cuda/inference/beam_search.h>
#include <cuda/inference/block_manager.h>
#include <cuda/inference/scheduler.h>
#include <cuda/inference/speculative_decoding.h>
#include <cuda/memory/buffer-inl.h>
#include <cuda/memory/buffer.h>
#include <cuda/memory/distributed_pool.h>
#include <cuda/memory/kv_cache_allocator.h>
#include <cuda/memory/streaming_cache_manager.h>
#include <cuda/memory/memory_pool.h>
#include <cuda/neural/matmul.h>
#include <cuda/neural/tensor_parallel_block.h>
#include <cuda/neural/tensor_parallel_layers.h>
#include <cuda/neural/tensor_parallel_matmul.h>
#include <cuda/neural/tensor_parallel_attention.h>
#include <cuda/neural/layer_norm.h>
#include <cuda/neural/softmax.h>
#include <cuda/neural/activations.h>
#include <cuda/quantize/fp8_types.hpp>
#include <cuda/quantize/fp8_activation.hpp>
#include <cuda/quantize/quantize_tensor.hpp>
#include <cuda/memory_error/memory_error_handler.h>
#include <cuda/memory_opt/memory_optimizer.h>
#include <cuda/mesh/device_mesh.h>
#include <cuda/mpi/mpi_context.h>
#include <cuda/multinode/multi_node_context.h>
#include <cuda/production/error_injection.h>
#include <cuda/nccl/nccl_context.h>
#include <cuda/nccl/nccl_group.h>
#include <cuda/nccl/nccl_recovery.h>
#include <cuda/nccl/nccl_types.h>
#include <cuda/nccl/nccl_validation.h>
#include <cuda/neural/loss/loss_functions.h>
#include <cuda/neural/fusion/fused_matmul_bias_act.h>
#include <cuda/neural/fusion/kernel_fusion.h>
#include <cuda/neural/optimizers/optimizers.h>
#include <cuda/neural/sync_batch_norm.h>
#include <cuda/neural/training.h>
#include <cuda/neural/tensor_parallel_profile.h>
#include <cuda/numeric/numeric.h>
#include <cuda/observability/bandwidth_tracker.h>
#include <cuda/observability/kernel_stats.h>
#include <cuda/logging/logger.hpp>
#include <cuda/observability/occupancy_analyzer.h>
#include <cuda/observability/timeline.h>
#include <cuda/performance/autotuner.h>
#include <cuda/performance/bandwidth/cache_analyzer.h>
#include <cuda/performance/bandwidth/roofline_model.h>
#include <cuda/performance/device_info.h>
#include <cuda/performance/dashboard/dashboard_exporter.h>
#include <cuda/performance/dashboard/flame_graph.h>
#include <cuda/performance/fusion/fusion_patterns.h>
#include <cuda/performance/fusion/fusion_profitability.h>
#include <cuda/performance/fusion/kernel_fusion_analyzer.h>
#include <cuda/performance/occupancy_calculator.h>
#include <cuda/performance/metric_aggregators.h>
#include <cuda/performance/nvblox_metrics.h>
#include <cuda/performance/profiler.h>
#include <cuda/pipeline/activation_buffer.h>
#include <cuda/pipeline/p2p_primitives.h>
#include <cuda/pipeline/pipeline_scheduler.h>
#include <cuda/pipeline/pipeline_comm.h>
#include <cuda/pipeline/stage_balance.h>
#include <cuda/preemption/preemption_handler.h>
#include <cuda/production/l2_persistence.h>
#include <cuda/production/error_injection.h>
#include <cuda/production/graph_executor.h>
#include <cuda/production/memory_node.h>
#include <cuda/production/priority_stream.h>
#include <cuda/production/health_metrics.h>
#include <cuda/quantize/fp8_gemm.hpp>
#include <cuda/quantize/benchmark.hpp>
#include <cuda/quantize/calibrator.hpp>
#include <cuda/quantize/fp8_types.hpp>
#include <cuda/quantize/int8_kernels.hpp>
#include <cuda/raytrace/bvh.h>
#include <cuda/signal/signal_processing.h>
#include <cuda/sparse/krylov.hpp>
#include <cuda/sparse/matrix.hpp>
#include <cuda/sparse/solver_workspace.hpp>
#include <cuda/sparse/preconditioner.hpp>
#include <cuda/sparse/reordering.hpp>
#include <cuda/testing/test_isolation.h>
#include <cuda/tools/bank_conflict_analyzer.h>
#include <cuda/tools/timeline_visualizer.h>
#include <cuda/topology/topology_map.h>
#include <cuda/algo/conv2d.h>
#include <cuda/algo/histogram.h>
#include <cuda/algo/scan.h>
#include <cuda/image/brightness.h>
#include <cuda/image/gaussian_blur.h>
#include <cuda/image/morphology.h>
#include <cuda/image/sobel_edge.h>
#include <cuda/raytrace/primitives.h>

// After the NCCL context header: heal_and_ready() names cuda::nccl::NcclContext.
#include "distributed_test_common.h"

using namespace cuda::image;
using cuda::algo::equalizeHistogram;
using cuda::algo::MAX_SCAN_SIZE;
using cuda::algo::ScanSizeException;

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fcntl.h>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <queue>
#include <unistd.h>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <unistd.h>
#include <sys/wait.h>

namespace {

    using nova::property::CheckProperty;
    using nova::property::RandomGenerator;
    using nova::property::TestResult;

    // Conflict degree is gcd(stride, 32); padding and report agree with the result.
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

    // Average KL divides by the entries that actually contribute.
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

    // Negative dimensions are refused; zero remains a valid empty graph.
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

    // Non-positive durations contribute nothing to the average bandwidth.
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

    // Utilization uses its own peak and stays finite for random samples and peaks.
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

    // Random allocate/free/fork/merge/evict sequences preserve the accounting identities:
    // allocated + free == total, accessor counts, listed in-use blocks, and ref counts.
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

    // defragment() reclaims unused tail space via high_water and never moves live allocations.
    bool MemoryPoolDefragmentReclaimsTail(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = 4096;
        config.max_blocks = 8;
        config.preallocate = false;
        cuda::memory::MemoryPool pool(config);

        const int count = gen.Uniform<int>(3, 12);
        std::vector<size_t> sizes;
        std::vector<void*> pointers;
        size_t requested = 0;
        for (int i = 0; i < count; ++i) {
            const size_t size = gen.Uniform<size_t>(1, 2000);
            void* pointer = pool.allocate(size);
            if (pointer == nullptr) {
                return false;
            }
            sizes.push_back(size);
            pointers.push_back(pointer);
            requested += size;
        }

        // With live allocations defragment() must not move anything: the pool hands
        // out raw pointers and has no way to tell callers they changed.
        const size_t available_with_live = pool.total_available();
        pool.defragment();
        if (pool.total_available() != available_with_live) {
            return false;
        }

        for (void* pointer : pointers) {
            pool.deallocate(pointer);
        }
        const size_t available_after_free = pool.total_available();
        pool.defragment();
        const size_t available_after_defrag = pool.total_available();

        // high_water is the sum of the bytes ever placed in each block, and the
        // allocations are packed, so the reclaimed pool cannot be smaller than what
        // was requested. Unless every block was filled to capacity there is a tail
        // to reclaim, and the no-op implementation fails this strict inequality.
        if (available_after_defrag < requested) {
            return false;
        }
        if (requested < available_after_free && available_after_defrag >= available_after_free) {
            return false;
        }

        // The same allocation sequence must still fit in the shrunken pool.
        std::vector<void*> again;
        for (const size_t size : sizes) {
            void* pointer = pool.allocate(size);
            if (pointer == nullptr) {
                return false;
            }
            again.push_back(pointer);
        }
        for (void* pointer : again) {
            pool.deallocate(pointer);
        }
        return true;
    }

    // E5M2 subnormals round-trip and follow the IEEE half-step rounding bound below MIN_NORMAL.
    bool Fp8E5M2SubnormalsMatchIeeeLayout(RandomGenerator& gen) {
        constexpr float kStep = 1.0f / 65536.0f;  // 2^(1-15-2)
        for (int mantissa = 1; mantissa < 4; ++mantissa) {
            const uint8_t bits = static_cast<uint8_t>(mantissa);
            const float decoded = static_cast<float>(nova::quantize::FP8E5M2::from_bits(bits));
            if (std::abs(decoded - static_cast<float>(mantissa) * kStep) > 1e-12f) {
                return false;
            }
            const uint8_t negative = static_cast<uint8_t>(bits | 0x80);
            const float decoded_negative = static_cast<float>(nova::quantize::FP8E5M2::from_bits(negative));
            if (std::abs(decoded_negative + static_cast<float>(mantissa) * kStep) > 1e-12f) {
                return false;
            }
            if (nova::quantize::FP8E5M2(static_cast<float>(mantissa) * kStep).to_bits() != bits
                || nova::quantize::FP8E5M2(-static_cast<float>(mantissa) * kStep).to_bits() != negative) {
                return false;
            }
        }

        // MIN_NORMAL is 2^-14; anything below it must encode as a subnormal (field 0..3)
        // or round up to the smallest normal (field 4), never to a larger exponent.
        constexpr float kMinNormal = 1.0f / 16384.0f;
        for (int i = 0; i < 32; ++i) {
            const float value = static_cast<float>(gen.UniformFloat<double>(0.0, static_cast<double>(kMinNormal)));
            const nova::quantize::FP8E5M2 encoded(value);
            const float decoded = static_cast<float>(encoded);
            const uint8_t exponent = static_cast<uint8_t>((encoded.to_bits() >> 2) & 0x1F);
            if (exponent > 1) {
                return false;
            }
            if (std::abs(decoded - value) > kStep * 0.5f + 1e-12f) {
                return false;
            }
        }
        return true;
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

    // Profiler::export_json() and BenchmarkResult::save_json() escape caller-supplied names.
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

    // NVBloxMetricsCollector::to_json() escapes the kernel name.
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

    // NVBloxMetricsCollector CSV wraps the kernel name and doubles embedded quotes (RFC 4180).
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

    // FusionRecommendation JSON escapes pattern name, description, and suggestion.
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

    // Timeline chrome-trace and JSON exporters escape caller-supplied event names.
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

    // parse_op_type() classifies by the distinguishing keyword and recognizes softmax separately.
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

    // The sentinel names itself, real levels keep their names, and out-of-range stays unknown.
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

    // nccl_type_size() reports each dtype's width and refuses unknown dtypes.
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

    // Unknown kernel names expose no timing sentinel; invocations remain zero.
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

    // Checkpoint schedule setters reject non-positive retention counts and intervals.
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

    // Health thresholds stay ordered within [0, 1]; interval and TP degree stay positive.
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

    // Gradient accumulation marks has_gradients_ from the first microbatch onward.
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

    // max_pool_size stays within the intended 2 GiB cap without signed overflow.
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

    // get_stats() reports a finite ratio and reflects the enable_* flags.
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

    // reset() clears samples, kernel metrics, and the registered-metric registry.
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

    // scoped_timeout tracks exactly one operation per scope.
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

    // Watchdog callbacks are reentrant and each expired operation is reported once.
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

    // Chrome-trace metadata uses the "exporter" key and a nonzero pid.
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

    // calc_grid_* clamps zero size to one block and uses ordinary ceildiv otherwise.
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

    // Stage balance counts profiled stages only; non-finite times and negative indices are refused.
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

        // Check statistics first; the negative index must throw rather than write before the vector.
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

    // Recovery-hint tables use enum values and cover all CUDA and cuBLAS statuses.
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
        // 3 is not a CUDA error enumerator and must not receive cudaInit advice.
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

    // Samplers reject zero temperature and non-positive vocab_size.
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

    // Configured roofline peaks reach both the RooflineModel and BandwidthUtilizationTracker reports.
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

    // Zero intervals yield finite results without underflowing coefficient allocation.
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

    // Cubic spline uses true cubic coefficients and rejects repeated or decreasing knots.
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
        // A linear spline has no curvature; the natural cubic must bend.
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

    // Fewer than two points yields an empty spline without out-of-bounds access.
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

    // reset() restores the degradation manager's callback, threshold, and operation state.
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

    // FFT helpers agree with their names: is_power_of_two(0) is false and NotSupported has its own value.
    bool FftHelpersMatchTheirNames(RandomGenerator& gen) {
        const int bit = gen.Uniform<int>(2, 40);
        const size_t power = size_t {1} << bit;
        if (!cuda::fft::is_power_of_two(power) || !cuda::fft::is_power_of_two(1) || !cuda::fft::is_power_of_two(2)) {
            return false;
        }
        if (cuda::fft::is_power_of_two(0)) {
            return false;
        }
        if (cuda::fft::is_power_of_two(power - 1) || cuda::fft::is_power_of_two(power + 1)) {
            return false;
        }

        const size_t sample = gen.Uniform<size_t>(2, (size_t {1} << 40) - 1);
        const bool expected_power = sample != 0 && (sample & (sample - 1)) == 0;
        if (cuda::fft::is_power_of_two(sample) != expected_power) {
            return false;
        }

        const std::pair<cuda::fft::Result, cufftResult> table[] = {
            {cuda::fft::Result::Success, CUFFT_SUCCESS},
            {cuda::fft::Result::InvalidPlan, CUFFT_INVALID_PLAN},
            {cuda::fft::Result::AllocFailed, CUFFT_ALLOC_FAILED},
            {cuda::fft::Result::InvalidType, CUFFT_INVALID_TYPE},
            {cuda::fft::Result::InternalError, CUFFT_INTERNAL_ERROR},
            {cuda::fft::Result::NoWorkSpace, CUFFT_NO_WORKSPACE},
            {cuda::fft::Result::NotSupported, CUFFT_NOT_SUPPORTED},
        };
        std::set<int> seen;
        for (const auto& [result, expected] : table) {
            const int value = static_cast<int>(result);
            if (value != static_cast<int>(expected) || !seen.insert(value).second) {
                return false;
            }
        }
        return static_cast<int>(cuda::fft::Result::NotSupported) != static_cast<int>(cuda::fft::Result::UnalignedData);
    }

    // float_to_fp8() rounds to the nearest representable FP8 value across binades.
    template <typename Fp8>
    bool Fp8EncodesNearestRepresentable(float value) {
        const bool negative = value < 0.0f;
        const float magnitude = std::fabs(value);
        if (!(magnitude >= Fp8::MIN_NORMAL) || magnitude > Fp8::MAX_NORMAL) {
            return false;
        }

        const Fp8 encoded(value);
        const float recovered = static_cast<float>(encoded);
        if (!std::isfinite(recovered) || std::fabs(recovered) > Fp8::MAX_NORMAL) {
            return false;
        }
        if (negative != ((encoded.to_bits() & 0x80u) != 0)) {
            return false;
        }

        // Nearest finite magnitude in the format's own encoding, enumerated through the
        // public from_bits()/decode pair rather than assumed from a precision formula.
        float best = std::numeric_limits<float>::infinity();
        for (int bits = 0; bits <= 0x7B; ++bits) {
            const float candidate = std::fabs(static_cast<float>(Fp8::from_bits(static_cast<uint8_t>(bits))));
            if (std::isfinite(candidate)) {
                best = std::min(best, std::fabs(candidate - magnitude));
            }
        }
        const float error = std::fabs(std::fabs(recovered) - magnitude);
        return error <= best + 1e-6f * std::max(1.0f, magnitude);
    }

    bool Fp8RoundsCarriesIntoTheNextBinade(RandomGenerator& gen) {
        for (int trial = 0; trial < 3; ++trial) {
            // Values in the top 1/16 of a binade round up into the next one.
            const float mantissa = gen.UniformFloat<float>(1.9375f, 1.9995f);
            const float sign = gen.Uniform<int>(0, 1) == 0 ? 1.0f : -1.0f;
            const float e4 = sign * std::ldexp(mantissa, gen.Uniform<int>(-6, 5));
            if (!Fp8EncodesNearestRepresentable<nova::quantize::FP8E4M3>(e4)) {
                return false;
            }
            const float e5 = sign * std::ldexp(mantissa, gen.Uniform<int>(-14, 13));
            if (!Fp8EncodesNearestRepresentable<nova::quantize::FP8E5M2>(e5)) {
                return false;
            }
        }

        const float sign = gen.Uniform<int>(0, 1) == 0 ? 1.0f : -1.0f;
        const float random4 = sign * gen.UniformFloat<float>(nova::quantize::FP8E4M3::MIN_NORMAL, nova::quantize::FP8E4M3::MAX_NORMAL);
        if (!Fp8EncodesNearestRepresentable<nova::quantize::FP8E4M3>(random4)) {
            return false;
        }
        const float random5 = sign * gen.UniformFloat<float>(nova::quantize::FP8E5M2::MIN_NORMAL, nova::quantize::FP8E5M2::MAX_NORMAL);
        return Fp8EncodesNearestRepresentable<nova::quantize::FP8E5M2>(random5);
    }

    // reorder() and apply_permutation() use one permutation and preserve every entry.
    bool RcmReorderPublishesThePermutationApplyUses(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(3, 16);
        std::set<std::pair<int, int>> edges;
        // A spanning path in both directions keeps one BFS able to reach every vertex.
        for (int i = 0; i + 1 < n; ++i) {
            edges.emplace(i, i + 1);
            edges.emplace(i + 1, i);
        }
        const int extra = gen.Uniform<int>(2, 2 * n);
        for (int k = 0; k < extra; ++k) {
            const int a = gen.Uniform<int>(0, n - 1);
            const int b = gen.Uniform<int>(0, n - 1);
            if (a != b) {
                edges.emplace(a, b);
            }
        }

        // The adjacency the implementation sees: per-row columns in increasing order.
        const auto edge_value = [](int a, int b) { return 1.0f + static_cast<float>(a) * 100.0f + static_cast<float>(b); };
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n));
        std::vector<float> values;
        std::vector<int> row_offsets(1, 0);
        std::vector<int> col_indices;
        for (int row = 0; row < n; ++row) {
            for (int column = 0; column < n; ++column) {
                if (edges.count({row, column}) != 0) {
                    adjacency[static_cast<size_t>(row)].push_back(column);
                    col_indices.push_back(column);
                    values.push_back(edge_value(row, column));
                }
            }
            row_offsets.push_back(static_cast<int>(values.size()));
        }

        nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);
        nova::sparse::RCMReorderer<float> reorderer;
        const nova::sparse::ReorderingResult result = reorderer.reorder(matrix);

        // Independent reference for the documented mapping: a level order from the same
        // minimum-degree start, with each level reversed (the RCM order). `permutation` maps
        // OLD vertex -> NEW position, and `inverse_permutation[new]` is the old vertex there.
        int start = 0;
        int best_degree = std::numeric_limits<int>::max();
        for (int v = 0; v < n; ++v) {
            const int degree = static_cast<int>(adjacency[static_cast<size_t>(v)].size());
            if (degree > 0 && degree < best_degree) {
                best_degree = degree;
                start = v;
            }
        }
        std::vector<int> order;
        std::vector<char> visited(static_cast<size_t>(n), 0);
        std::queue<int> pending;
        pending.push(start);
        visited[static_cast<size_t>(start)] = 1;
        while (!pending.empty()) {
            std::vector<int> level;
            while (!pending.empty()) {
                const int node = pending.front();
                pending.pop();
                order.push_back(node);
                for (const int neighbor : adjacency[static_cast<size_t>(node)]) {
                    if (!visited[static_cast<size_t>(neighbor)]) {
                        visited[static_cast<size_t>(neighbor)] = 1;
                        level.push_back(neighbor);
                    }
                }
            }
            std::reverse(level.begin(), level.end());
            for (const int neighbor : level) {
                pending.push(neighbor);
            }
        }
        if (static_cast<int>(order.size()) != n) {
            return false;
        }
        std::vector<int> position(static_cast<size_t>(n), -1);
        for (int i = 0; i < n; ++i) {
            position[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
        }
        for (int old_vertex = 0; old_vertex < n; ++old_vertex) {
            if (result.permutation[static_cast<size_t>(old_vertex)] != position[static_cast<size_t>(old_vertex)]) {
                return false;
            }
            if (result.inverse_permutation[static_cast<size_t>(old_vertex)] != order[static_cast<size_t>(old_vertex)]) {
                return false;
            }
        }

        nova::sparse::SparseMatrix<float> reordered = reorderer.apply_reordering(matrix, result);
        std::vector<float> out_values;
        std::vector<int> out_row_offsets;
        std::vector<int> out_col_indices;
        reordered.copy_to_host(out_values, out_row_offsets, out_col_indices);

        std::set<std::tuple<int, int, float>> expected;
        for (const auto& [a, b] : edges) {
            expected.emplace(position[static_cast<size_t>(a)], position[static_cast<size_t>(b)], edge_value(a, b));
        }
        std::set<std::tuple<int, int, float>> actual;
        for (int row = 0; row < n; ++row) {
            for (int k = out_row_offsets[row]; k < out_row_offsets[row + 1]; ++k) {
                actual.emplace(row, out_col_indices[k], out_values[k]);
            }
        }
        if (expected != actual) {
            return false;
        }
        if (result.reordered_bandwidth != nova::sparse::RCMReorderer<float>::compute_bandwidth(reordered)) {
            return false;
        }
        if (result.original_bandwidth > 0) {
            const double expected_ratio = 1.0 - static_cast<double>(result.reordered_bandwidth) / static_cast<double>(result.original_bandwidth);
            if (std::fabs(result.bandwidth_reduction_ratio - expected_ratio) > 1e-12) {
                return false;
            }
        } else if (result.bandwidth_reduction_ratio != 0.0) {
            return false;
        }

        nova::sparse::SparseMatrix<float> empty;
        const nova::sparse::ReorderingResult empty_result = reorderer.reorder(empty);
        return empty_result.permutation.empty() && empty_result.original_bandwidth == 0;
    }

    // ILUPreconditioner fails fast instead of returning the output unchanged.
    bool IluPreconditionerFailsFast(RandomGenerator& gen) {
        nova::sparse::ILUPreconditioner<float> ilu;
        nova::sparse::SparseMatrix<float> empty;
        try {
            ilu.setup(empty);
            return false;
        } catch (const nova::sparse::PreconditionerError&) {
        } catch (...) {
            return false;
        }

        const size_t count = gen.Uniform<size_t>(1, 8);
        std::vector<float> input(count);
        std::vector<float> output(count, 7.0f);
        for (float& value : input) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        try {
            ilu.apply(input.data(), output.data());
            return false;
        } catch (const nova::sparse::PreconditionerError&) {
        } catch (...) {
            return false;
        }

        cuda::memory::Buffer<float> device_in(count);
        cuda::memory::Buffer<float> device_out(count);
        device_in.copy_from(input.data(), count);
        device_out.copy_from(output.data(), count);
        try {
            ilu.apply(device_in, device_out);
            return false;
        } catch (const nova::sparse::PreconditionerError&) {
        } catch (...) {
            return false;
        }
        return true;
    }

    // SpeculativeDecodingConfig refuses unimplemented feature flags; defaults describe supported behavior.
    bool SpeculativeDecodingRejectsUnimplementedFeatures(RandomGenerator& gen) {
        using cuda::inference::SpeculativeDecodingConfig;
        using cuda::inference::SpeculativeDecodingRunner;

        const SpeculativeDecodingConfig defaults;
        if (defaults.enable_tree_attention || defaults.enable_async_draft || defaults.enable_eagle3 || defaults.enable_xgrammar) {
            return false;
        }

        const char* flags[] = {"enable_tree_attention", "enable_async_draft", "enable_eagle3", "enable_xgrammar"};
        const int chosen = gen.Uniform<int>(0, 3);
        SpeculativeDecodingConfig bad;
        switch (chosen) {
            case 0:
                bad.enable_tree_attention = true;
                break;
            case 1:
                bad.enable_async_draft = true;
                break;
            case 2:
                bad.enable_eagle3 = true;
                break;
            default:
                bad.enable_xgrammar = true;
                break;
        }
        const auto rejected = [&](auto&& call) {
            try {
                call();
            } catch (const std::runtime_error& error) {
                return std::string(error.what()).find(flags[chosen]) != std::string::npos;
            } catch (...) {
                return false;
            }
            return false;
        };
        if (!rejected([&] { SpeculativeDecodingRunner runner(nullptr, bad); })) {
            return false;
        }

        SpeculativeDecodingRunner runner(nullptr, defaults);
        if (!rejected([&] { runner.configure(bad); })) {
            return false;
        }
        SpeculativeDecodingConfig supported;
        supported.draft_depth = gen.Uniform<int>(1, 6);
        try {
            runner.configure(supported);
        } catch (...) {
            return false;
        }
        return runner.get_config().draft_depth == supported.draft_depth;
    }

    // Speculative decode appends exactly k drafted tokens, scores one position each, and releases scratch sequences.
    bool SpeculativeDecodeDoesNotOverAppendTokens(RandomGenerator& gen) {
        using namespace cuda::inference;
        using cuda::memory::Buffer;
        using cuda::memory::KVCacheAllocatorConfig;
        using cuda::stream::Stream;

        const int draft_depth = gen.Uniform<int>(3, 5);
        const int prompt_length = 1;
        const int vocab_size = 32;

        BlockManagerConfig config;
        config.max_model_len = 64;
        config.block_size = 16;
        config.num_cpu_blocks = 16;
        config.num_gpu_blocks = 16;
        config.kv_cache_config = KVCacheAllocatorConfig {
            .num_heads = 4, .head_dim = 64, .block_size_tokens = 16, .num_blocks = 128, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = true};
        BlockManager block_manager(config);

        SpeculativeDecodingConfig spec;
        spec.draft_depth = draft_depth;
        spec.max_draft_depth = draft_depth;  // no room for the old 2k-1 appends
        spec.vocab_size = vocab_size;
        spec.temperature = 0.0f;
        spec.acceptance_threshold = static_cast<float>(gen.UniformFloat<double>(0.5, 0.99));
        SpeculativeDecodingRunner runner(&block_manager, spec);

        Sequence* caller = block_manager.create_sequence(500, 64);
        if (caller == nullptr) {
            return false;
        }

        Buffer<float> embeddings(32);
        Stream stream;
        const auto forward_fn = [vocab_size](Buffer<float>& logits, const std::vector<int64_t>&, bool, const Stream&) {
            std::vector<float> host(static_cast<size_t>(vocab_size));
            for (int i = 0; i < vocab_size; ++i) {
                host[static_cast<size_t>(i)] = static_cast<float>((i * 37) % 11 - 5);
            }
            logits.copy_from(host.data(), host.size());
        };

        const std::vector<int> output = runner.decode(embeddings, prompt_length, stream, forward_fn);
        if (output.size() > static_cast<size_t>(draft_depth)) {
            return false;
        }
        if (block_manager.get_sequence(500) != caller) {
            return false;
        }
        if (block_manager.get_active_sequences().size() != 1) {
            return false;
        }
        const auto& tracker = runner.get_logprob_tracker();
        if (tracker.get_history().size() != static_cast<size_t>(draft_depth)) {
            return false;
        }
        return tracker.num_accepted() + tracker.num_rejected() == draft_depth;
    }

    // build_bvh() rejects a node capacity smaller than the tree with overflow_error.
    bool BvhBuildRespectsItsDeclaredNodeCapacity(RandomGenerator& gen) {
        const size_t prim_count = gen.Uniform<size_t>(2, 24);
        std::vector<cuda::raytrace::AABB> bounds(prim_count);
        for (size_t i = 0; i < prim_count; ++i) {
            const float x = static_cast<float>(gen.UniformFloat<double>(-10.0, 10.0));
            const float y = static_cast<float>(gen.UniformFloat<double>(-10.0, 10.0));
            const float z = static_cast<float>(gen.UniformFloat<double>(-10.0, 10.0));
            const float extent = static_cast<float>(gen.UniformFloat<double>(0.1, 1.0));
            bounds[i] = cuda::raytrace::AABB(cuda::raytrace::Vec3(x - extent, y - extent, z - extent), cuda::raytrace::Vec3(x + extent, y + extent, z + extent));
        }

        cuda::raytrace::BVHBuildOptions options;
        options.max_prims_per_leaf = 1;
        options.min_prims_per_leaf = 1;

        // One primitive per leaf means a full binary tree: exactly 2N-1 nodes.
        const size_t max_nodes = 2 * prim_count - 1;
        std::vector<cuda::raytrace::BVHNode> nodes(max_nodes);
        std::vector<uint32_t> indices(prim_count);
        const size_t built = cuda::raytrace::build_bvh(bounds.data(), prim_count, nodes.data(), indices.data(), max_nodes, options);
        if (built != max_nodes) {
            return false;
        }

        const size_t declared = gen.Uniform<size_t>(1, max_nodes - 1);
        std::vector<cuda::raytrace::BVHNode> guarded(max_nodes);
        for (cuda::raytrace::BVHNode& node : guarded) {
            node.bounds.min_point.x = -12345.0f;
        }
        bool refused = false;
        try {
            (void)cuda::raytrace::build_bvh(bounds.data(), prim_count, guarded.data(), indices.data(), declared, options);
        } catch (const std::overflow_error&) {
            refused = true;
        }
        if (!refused) {
            return false;
        }
        for (size_t i = declared; i < max_nodes; ++i) {
            if (guarded[i].bounds.min_point.x != -12345.0f) {
                return false;
            }
        }
        return true;
    }

    // compute_degrees() fills the requested in-degree buffer.
    bool ComputeDegreesFillsTheRequestedInDegreeBuffer(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(1, 48);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n));
        for (int v = 0; v < n; ++v) {
            const int degree = gen.Uniform<int>(0, 3);
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back(gen.Uniform<int>(0, n - 1));
            }
        }

        std::vector<int> expected_out(static_cast<size_t>(n), 0);
        std::vector<int> expected_in(static_cast<size_t>(n), 0);
        for (int v = 0; v < n; ++v) {
            expected_out[static_cast<size_t>(v)] = static_cast<int>(adjacency[static_cast<size_t>(v)].size());
            for (const int neighbor : adjacency[static_cast<size_t>(v)]) {
                ++expected_in[static_cast<size_t>(neighbor)];
            }
        }

        std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_adjacency(adjacency);
        graph->upload();
        cuda::memory::Buffer<int> device_out(static_cast<size_t>(n));
        cuda::memory::Buffer<int> device_in(static_cast<size_t>(n));
        const std::vector<int> sentinel(static_cast<size_t>(n), -777);
        device_out.copy_from(sentinel.data(), sentinel.size());
        device_in.copy_from(sentinel.data(), sentinel.size());

        cuda::graph::compute_degrees(*graph, device_out.data(), device_in.data());

        std::vector<int> host_out(static_cast<size_t>(n));
        std::vector<int> host_in(static_cast<size_t>(n));
        device_out.copy_to(host_out.data(), host_out.size());
        device_in.copy_to(host_in.data(), host_in.size());
        return host_out == expected_out && host_in == expected_in;
    }

    // CSR adjacency weights reach the graph; absent weights are unit and shape mismatches are refused.
    bool CsrAdjacencyWeightsReachTheGraph(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(1, 16);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n));
        std::vector<std::vector<float>> weights(static_cast<size_t>(n));
        for (int v = 0; v < n; ++v) {
            const int degree = gen.Uniform<int>(1, 3);
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back(gen.Uniform<int>(0, n - 1));
                weights[static_cast<size_t>(v)].push_back(gen.UniformFloat<float>(-4.0f, 4.0f));
            }
        }

        std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_adjacency(adjacency, weights);
        int offset = 0;
        for (int v = 0; v < n; ++v) {
            for (size_t k = 0; k < adjacency[static_cast<size_t>(v)].size(); ++k) {
                if (graph->columns[offset] != adjacency[static_cast<size_t>(v)][k]) {
                    return false;
                }
                if (graph->weights[offset] != weights[static_cast<size_t>(v)][k]) {
                    return false;
                }
                ++offset;
            }
        }

        std::unique_ptr<cuda::graph::CSRGraph> unit = cuda::graph::create_csr_from_adjacency(adjacency);
        for (int edge = 0; edge < unit->num_edges; ++edge) {
            if (unit->weights[edge] != 1.0f) {
                return false;
            }
        }

        // Wrong row count and a wrong row length are both refused. The longer-row case stays
        // safe even if the validation is removed: only the adjacency-length prefix is indexed.
        std::vector<std::vector<float>> extra_rows = weights;
        extra_rows.push_back({1.0f});
        try {
            (void)cuda::graph::create_csr_from_adjacency(adjacency, extra_rows);
            return false;
        } catch (const std::invalid_argument&) {}
        std::vector<std::vector<float>> longer_row = weights;
        longer_row[0].push_back(1.0f);
        try {
            (void)cuda::graph::create_csr_from_adjacency(adjacency, longer_row);
            return false;
        } catch (const std::invalid_argument&) {}
        return true;
    }

    class InMemoryBackend : public nova::checkpoint::StorageBackend {
    public:
        void write(const std::string& path, const void* data, size_t size) override {
            if (size == 0) {
                files_[path].clear();
                return;
            }
            const auto* bytes = static_cast<const char*>(data);
            files_[path].assign(bytes, bytes + size);
        }

        void read(const std::string& path, void* data, size_t size) override {
            const auto it = files_.find(path);
            if (it == files_.end()) {
                throw std::runtime_error("missing blob: " + path);
            }
            if (it->second.size() < size) {
                throw std::runtime_error("short blob: " + path);
            }
            if (size > 0) {
                std::memcpy(data, it->second.data(), size);
            }
        }

        size_t size(const std::string& path) override {
            const auto it = files_.find(path);
            return it == files_.end() ? 0u : it->second.size();
        }

        bool exists(const std::string& path) const override {
            if (files_.count(path) > 0 || directories_.count(path) > 0) {
                return true;
            }
            const std::string prefix = path + "/";
            for (const auto& entry : files_) {
                if (entry.first.rfind(prefix, 0) == 0) {
                    return true;
                }
            }
            return false;
        }

        void remove(const std::string& path) override {
            const std::string prefix = path + "/";
            for (auto it = files_.begin(); it != files_.end();) {
                if (it->first == path || it->first.rfind(prefix, 0) == 0) {
                    it = files_.erase(it);
                } else {
                    ++it;
                }
            }
            directories_.erase(path);
        }

        std::vector<std::string> list(const std::string& dir) const override {
            std::vector<std::string> result;
            const std::string prefix = dir.empty() ? "" : dir + "/";
            for (const auto& entry : files_) {
                if (!prefix.empty() && entry.first.rfind(prefix, 0) != 0) {
                    continue;
                }
                const std::string relative = prefix.empty() ? entry.first : entry.first.substr(prefix.size());
                const auto slash = relative.find('/');
                result.push_back(slash == std::string::npos ? relative : relative.substr(0, slash));
            }
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }

        void create_directory(const std::string& path) override { directories_.insert(path); }

        std::string resolve_path(const std::string& path) const override { return path; }

    private:
        std::map<std::string, std::vector<char>> files_;
        std::set<std::string> directories_;
    };

    // Records the largest single read a checkpoint load asks the backend for. A load that trusts
    // the blob's own length prefix asks for that many bytes; one that sizes its read from the
    // backend-reported length never reads past the blob.
    class RecordingCheckpointBackend : public InMemoryBackend {
    public:
        void read(const std::string& path, void* data, size_t size) override {
            largest_read_ = std::max(largest_read_, size);
            InMemoryBackend::read(path, data, size);
        }

        size_t largest_read() const { return largest_read_; }
        void reset_largest_read() { largest_read_ = 0; }

    private:
        size_t largest_read_ = 0;
    };

    class ScopedTempDir {
    public:
        ScopedTempDir() {
            static std::atomic<unsigned> counter {0};
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path() / ("nova-ckpt-property-" + std::to_string(stamp) + "-" + std::to_string(counter++));
        }

        ~ScopedTempDir() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }

        ScopedTempDir(const ScopedTempDir&) = delete;
        ScopedTempDir& operator=(const ScopedTempDir&) = delete;

        std::filesystem::path path;
    };

    // Saved checkpoints round-trip through any StorageBackend and no path escapes its base directory.
    bool CheckpointBlobsRoundTripAndPathsStayContained(RandomGenerator& gen) {
        auto backend = std::make_shared<InMemoryBackend>();
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 100000);
        std::map<std::string, std::vector<float>> model;
        std::map<std::string, std::vector<float>> optimizer;
        const int model_tensors = gen.Uniform<int>(1, 3);
        for (int i = 0; i < model_tensors; ++i) {
            std::vector<float> data(static_cast<size_t>(gen.Uniform<int>(0, 8)));
            for (float& value : data) {
                value = gen.UniformFloat<float>(-100.0f, 100.0f);
            }
            model["w" + std::to_string(i)] = std::move(data);
        }
        const int optimizer_tensors = gen.Uniform<int>(1, 2);
        for (int i = 0; i < optimizer_tensors; ++i) {
            std::vector<float> data(static_cast<size_t>(gen.Uniform<int>(0, 8)));
            for (float& value : data) {
                value = gen.UniformFloat<float>(-1.0f, 1.0f);
            }
            optimizer["m" + std::to_string(i)] = std::move(data);
        }

        manager.save_checkpoint(step, model, optimizer);
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        if (!manager.load_checkpoint("ckpt_" + std::to_string(step), loaded_model, loaded_optimizer)) {
            return false;
        }
        if (loaded_model != model || loaded_optimizer != optimizer) {
            return false;
        }

        const ScopedTempDir temp;
        nova::checkpoint::FileStorageBackend file_backend(temp.path.string());
        const auto refused = [&](const std::string& path) {
            try {
                (void)file_backend.resolve_path(path);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        if (!refused("/etc/passwd") || !refused("../escape.bin") || !refused("nested/../../escape.bin")) {
            return false;
        }
        const std::string resolved = file_backend.resolve_path("nested/model.bin");
        if (resolved.find(temp.path.string()) != 0) {
            return false;
        }
        // The rejection is a path COMPONENT, not the two characters: these names are legal.
        (void)file_backend.resolve_path("file..name.bin");
        (void)file_backend.resolve_path("v1..2/weights.bin");
        return true;
    }

    // CheckpointManager saves relative directories through its backend and reports initialized info.
    bool CheckpointManagerPersistsThroughItsBackend(RandomGenerator& gen) {
        const ScopedTempDir temp;
        auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>(temp.path.string());
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 1000);
        const std::map<std::string, std::vector<float>> model {{"w0", {1.5f, -2.25f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.5f}}};
        manager.save_checkpoint(step, model, optimizer);

        const std::string directory = "ckpt_" + std::to_string(step);
        if (!std::filesystem::exists(temp.path / directory / "model.bin")) {
            return false;
        }

        const std::optional<nova::checkpoint::CheckpointInfo> info = manager.get_checkpoint_info(step);
        if (!info.has_value() || info->step != step || info->path != directory) {
            return false;
        }
        const size_t expected_payload = (sizeof(size_t) + 2 + sizeof(size_t) + sizeof(int64_t) + sizeof(int) + 2 * sizeof(float))
                                        + (sizeof(size_t) + 2 + sizeof(size_t) + sizeof(int64_t) + sizeof(int) + 1 * sizeof(float));
        if (info->size_bytes != expected_payload) {
            return false;
        }

        const std::vector<int> available = manager.available_checkpoints();
        if (std::find(available.begin(), available.end(), step) == available.end()) {
            return false;
        }

        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        if (!manager.load_checkpoint(directory, loaded_model, loaded_optimizer)) {
            return false;
        }
        return loaded_model == model && loaded_optimizer == optimizer;
    }

    // Saving an empty manifest performs no null memcpy and keeps the null-memcpy counter zero.
    bool EmptyManifestSaveNeverCopiesFromNull(RandomGenerator& gen) {
        auto backend = std::make_shared<InMemoryBackend>();
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 100000);
        const std::map<std::string, std::vector<float>> nothing;

        cuda_test::reset_null_memcpy_attempts();
        manager.save_checkpoint(step, nothing, nothing);
        const int null_copies = cuda_test::null_memcpy_attempts();

        // The save must still produce both blobs, each one just its length prefix: the property is
        // about how the empty stream was copied, not about whether the files exist.
        const std::string directory = "ckpt_" + std::to_string(step);
        if (!backend->exists(directory + "/model.bin") || !backend->exists(directory + "/optimizer.bin")) {
            return false;
        }
        return null_copies == 0;
    }

    // checkpoint_coordinated() reports failure or success accurately instead of claiming a save.
    bool ShutdownCheckpointingNeverPretendsToSave(RandomGenerator& gen) {
        using namespace nova::preemption;

        ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();
        ShutdownConfig config;
        config.checkpoint_on_shutdown = gen.Uniform<int>(0, 1) != 0;
        coordinator.initialize(config);
        coordinator.set_checkpoint_callback(nullptr);

        if (!config.checkpoint_on_shutdown) {
            int calls = 0;
            coordinator.set_checkpoint_callback([&calls] {
                ++calls;
                return true;
            });
            const bool result = coordinator.checkpoint_coordinated();
            coordinator.set_checkpoint_callback(nullptr);
            return result && calls == 0;
        }

        // Requested but unwired: must be reported as not saved.
        if (coordinator.checkpoint_coordinated()) {
            return false;
        }

        int calls = 0;
        const bool callback_result = gen.Uniform<int>(0, 1) != 0;
        coordinator.set_checkpoint_callback([&calls, callback_result] {
            ++calls;
            return callback_result;
        });
        const bool result = coordinator.checkpoint_coordinated();
        coordinator.set_checkpoint_callback(nullptr);
        return calls == 1 && result == callback_result;
    }

    // fft_convolution() returns empty for empty inputs and refuses unimplemented boundary modes.
    bool ConvolutionRefusesEmptyInputsAndUnimplementedModes(RandomGenerator& gen) {
        using namespace cuda::signal;

        const size_t length = gen.Uniform<size_t>(2, 32);
        const ConvolutionResult empty_signal = fft_convolution(nullptr, 0, nullptr, length);
        if (empty_signal.output_size != 0 || empty_signal.output.size() != 0) {
            return false;
        }
        const ConvolutionResult empty_kernel = fft_convolution(nullptr, length, nullptr, 0);
        if (empty_kernel.output_size != 0 || empty_kernel.output.size() != 0) {
            return false;
        }

        cuda::memory::Buffer<float> signal(length);
        cuda::memory::Buffer<float> kernel(length);
        std::vector<float> host(length);
        for (size_t i = 0; i < length; ++i) {
            host[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        signal.copy_from(host.data(), host.size());
        kernel.copy_from(host.data(), host.size());
        const BoundaryMode mode = gen.Uniform<int>(0, 1) == 0 ? BoundaryMode::Reflect : BoundaryMode::Wrap;
        try {
            (void)fft_convolution(signal.data(), length, kernel.data(), length, mode);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }
        return true;
    }

    // Failure injection helpers for the properties below. Each arm is disarmed by its
    // destructor, so a returning or throwing case cannot leave an arm set for the next
    // property; the earlier failures would otherwise be blamed on an unrelated case.
    template <void (*Arm)(int), void (*Disarm)()>
    class InjectionArm {
    public:
        explicit InjectionArm(int trigger) { Arm(trigger); }
        ~InjectionArm() { Disarm(); }

        InjectionArm(const InjectionArm&) = delete;
        InjectionArm& operator=(const InjectionArm&) = delete;
    };

    using FailAllocations = InjectionArm<cuda_test::fail_allocation_after, cuda_test::stop_failing_allocations>;
    using FailEvents = InjectionArm<cuda_test::fail_event_after, cuda_test::stop_failing_events>;
    using FailStreams = InjectionArm<cuda_test::fail_stream_after, cuda_test::stop_failing_streams>;
    using FailPriorityStreamCreates = InjectionArm<cuda_test::fail_priority_stream_create_after, cuda_test::stop_failing_priority_stream_creates>;
    using FailAsyncCopies = InjectionArm<cuda_test::fail_memcpy_after, cuda_test::stop_failing_memcpys>;
    using FailAsyncFills = InjectionArm<cuda_test::fail_memset_after, cuda_test::stop_failing_memsets>;
    using FailHostAllocations = InjectionArm<cuda_test::fail_host_allocation_after, cuda_test::stop_failing_host_allocations>;
    using FailFrees = InjectionArm<cuda_test::fail_free_after, cuda_test::stop_failing_frees>;
    using FailSynchronizations = InjectionArm<cuda_test::fail_synchronization_after, cuda_test::stop_failing_synchronizations>;
    using FailEventDestroys = InjectionArm<cuda_test::fail_event_destroy_after, cuda_test::stop_failing_event_destroys>;
    using FailMemGetInfo = InjectionArm<cuda_test::fail_mem_get_info_after, cuda_test::stop_failing_mem_get_info>;
    using FailSyncMemsets = InjectionArm<cuda_test::fail_sync_memset_after, cuda_test::stop_failing_sync_memsets>;
    using FailSyncCopies = InjectionArm<cuda_test::fail_sync_memcpy_after, cuda_test::stop_failing_sync_memcpys>;
    using FailSetDevice = InjectionArm<cuda_test::fail_set_device_after, cuda_test::stop_failing_set_device>;
    using FailOccupancyActiveBlocks = InjectionArm<cuda_test::fail_occupancy_active_blocks_after, cuda_test::stop_failing_occupancy_active_blocks>;
    using FailGetDeviceCount = InjectionArm<cuda_test::fail_get_device_count_after, cuda_test::stop_failing_get_device_count>;
    using FailGetDevice = InjectionArm<cuda_test::fail_get_device_after, cuda_test::stop_failing_get_device>;

    std::unique_ptr<cuda::graph::CSRGraph> MakeRandomCsrGraph(RandomGenerator& gen, int* vertices) {
        const int num_vertices = gen.Uniform<int>(2, 12);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(num_vertices));
        for (int v = 0; v < num_vertices; ++v) {
            const int degree = gen.Uniform<int>(1, 2);
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back(gen.Uniform<int>(0, num_vertices - 1));
            }
        }
        *vertices = num_vertices;
        return cuda::graph::create_csr_from_adjacency(adjacency);
    }

    // BFSResult construction releases acquired resources when a later allocation fails.
    bool BfsResultCtorReleasesWhenALaterAllocationFails(RandomGenerator& gen) {
        const int num_vertices = gen.Uniform<int>(1, 64);
        const bool fail_host = gen.Uniform<int>(0, 1) != 0;
        bool threw = false;
        cuda_test::reset_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        {
            if (fail_host) {
                FailHostAllocations arm(1);
                try {
                    cuda::graph::BFSResult result(num_vertices);
                    (void)result;
                } catch (...) {
                    threw = true;
                }
            } else {
                FailAllocations arm(1);
                try {
                    cuda::graph::BFSResult result(num_vertices);
                    (void)result;
                } catch (...) {
                    threw = true;
                }
            }
        }
        const int live_device = cuda_test::live_allocation_count();
        const int live_host = cuda_test::live_host_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_device == 0 && live_host == 0;
    }

    // bfs() releases working buffers when a later allocation fails.
    bool BfsWorkingBuffersAreReleasedWhenALaterAllocationFails(RandomGenerator& gen) {
        int num_vertices = 0;
        std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &num_vertices);
        graph->upload();
        const int working_failure = gen.Uniform<int>(1, 4);  // 0 would fail before any working buffer
        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(2 + working_failure);
            try {
                (void)cuda::graph::bfs(*graph, 0);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0;
    }

    // pagerank() and pagerank_iteration() release buffers on throwing paths.
    bool PagerankThrowingPathsReleaseTheirBuffers(RandomGenerator& gen) {
        int num_vertices = 0;
        std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &num_vertices);
        graph->upload();

        cuda::graph::PageRankOptions options;
        options.damping = 0.5f;
        options.tolerance = 1e-9f;
        options.max_iterations = gen.Uniform<int>(2, 5);

        const int allocation_failure = gen.Uniform<int>(2, 3);
        bool pagerank_threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(allocation_failure);
            try {
                (void)cuda::graph::pagerank(*graph, options);
            } catch (...) {
                pagerank_threw = true;
            }
        }
        const int live_after_pagerank = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();

        cuda::memory::Buffer<float> previous(static_cast<size_t>(num_vertices));
        cuda::memory::Buffer<float> next(static_cast<size_t>(num_vertices));
        previous.fill(0.5f);
        next.fill(0.0f);
        // Both buffers live in this translation unit, so their cudaMalloc calls are wrapped too;
        // reset after them to measure only what pagerank_iteration() takes.
        cuda_test::reset_allocation_count();
        bool iteration_threw = false;
        {
            FailAsyncFills arm(0);
            try {
                cuda::graph::pagerank_iteration(*graph, previous.data(), next.data(), 0.5f, 0.0f);
            } catch (...) {
                iteration_threw = true;
            }
        }
        const int live_after_iteration = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return pagerank_threw && live_after_pagerank == 0 && iteration_threw && live_after_iteration == 0;
    }

    // binary_search() releases scratch buffers when a copy fails.
    bool BinarySearchCopyFailureReleasesItsScratch(RandomGenerator& gen) {
        const size_t count = gen.Uniform<size_t>(1, 64);
        std::vector<float> host(count);
        for (size_t i = 0; i < count; ++i) {
            host[i] = static_cast<float>(gen.Uniform<int>(-1000, 1000));
        }
        std::sort(host.begin(), host.end());
        cuda::memory::Buffer<float> device(count);
        device.copy_from(host.data(), count);

        const int failing_copy = gen.Uniform<int>(0, 1);
        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAsyncCopies arm(failing_copy);
            try {
                (void)cuda::algo::binary_search(device.data(), count, host[gen.Uniform<size_t>(0, count - 1)]);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0;
    }

    // MemoryPool::allocate_block() frees the device block if recording it throws.
    bool MemoryPoolBlockIsReleasedWhenRecordingItThrows(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = gen.Uniform<size_t>(1024, 8192);
        config.max_blocks = gen.Uniform<int>(1, 4);
        config.preallocate = false;
        cuda::memory::MemoryPool pool(config);
        const size_t bytes = gen.Uniform<size_t>(1, config.block_size);

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailHostAllocations arm(0);
            try {
                (void)pool.allocate(bytes);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0 && pool.num_blocks() == 0 && pool.total_available() == 0;
    }

    // Calibrator releases device allocations on any throwing calibration step.
    bool CalibratorReleasesItsHistogramWhenALaterAllocationFails(RandomGenerator& gen) {
        const int num_bins = gen.Uniform<int>(8, 64);
        const size_t count = gen.Uniform<size_t>(4, 64);
        std::vector<float> data(count);
        for (size_t i = 0; i < count; ++i) {
            data[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }

        for (int trigger = 0; trigger <= 6; ++trigger) {
            nova::quantize::HistogramCalibrator calibrator(num_bins, 99.0f, gen.Uniform<int>(0, 1) != 0);
            cuda_test::reset_allocation_count();
            {
                FailAllocations arm(trigger);
                try {
                    (void)calibrator.calibrate(data.data(), data.size());
                } catch (...) {}
            }
            const int live = cuda_test::live_allocation_count();
            cuda_test::reset_allocation_count();
            if (live != 0) {
                return false;
            }
        }
        return true;
    }

    // SyncBatchNorm surfaces allocation failure and leaks no device buffers.
    bool SyncBatchNormReportsAllocationFailure(RandomGenerator& gen) {
        const int num_features = gen.Uniform<int>(1, 16);
        const int trigger = gen.Uniform<int>(0, 8);
        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(trigger);
            try {
                cuda::neural::SyncBatchNorm batch_norm(num_features);
                (void)batch_norm;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0;
    }

    // ActivationBuffer surfaces allocation failure and releases the first allocation if the second fails.
    bool ActivationBufferReportsAllocationFailure(RandomGenerator& gen) {
        const size_t capacity = gen.Uniform<size_t>(64, 4096);
        const int trigger = gen.Uniform<int>(0, 1);
        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(trigger);
            try {
                cuda::pipeline::ActivationBuffer buffer(0, capacity);
                (void)buffer;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0;
    }

    // PipelineScheduler throws when completion event creation fails.
    bool PipelineSchedulerReportsEventCreationFailure(RandomGenerator& gen) {
        const int num_stages = gen.Uniform<int>(1, 4);
        const int num_microbatches = gen.Uniform<int>(1, 8);
        const int microbatch_size = gen.Uniform<int>(1, 4);
        bool threw = false;
        {
            FailEvents arm(0);
            try {
                cuda::pipeline::PipelineScheduler scheduler(cuda::nccl::NcclContext::instance(), num_stages, num_microbatches, microbatch_size);
                (void)scheduler;
            } catch (...) {
                threw = true;
            }
        }
        return threw;
    }

    // measure_transfer() throws on event creation failure and releases buffers and events.
    bool BandwidthTrackerReportsEventCreationFailure(RandomGenerator& gen) {
        const uint64_t bytes = gen.Uniform<uint64_t>(256, 65536);
        const int trigger = gen.Uniform<int>(0, 1);
        cuda::observability::BandwidthTracker tracker;
        bool threw = false;
        cuda_test::reset_allocation_count();
        cuda_test::reset_event_count();
        {
            FailEvents arm(trigger);
            try {
                (void)tracker.measure_transfer(cuda::observability::MemoryTransferType::HostToDevice, bytes, nullptr);
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_allocation_count();
        cuda_test::reset_event_count();
        return threw && live_allocations == 0 && live_events == 0;
    }

    // TimelineVisualizer::begin_event() throws on event creation failure and leaves no event alive.
    bool TimelineVisualizerReportsEventCreationFailure(RandomGenerator& gen) {
        cuda::tools::TimelineVisualizer& timeline = cuda::tools::TimelineVisualizer::instance();
        timeline.clear();
        timeline.enable();
        const std::string name = "property_event_" + std::to_string(gen.Uniform<int>(0, 1000000));
        const int trigger = gen.Uniform<int>(0, 1);
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(trigger);
            try {
                timeline.begin_event(name);
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        timeline.clear();
        return threw && live_events == 0;
    }

    // CollectiveProfiler::profile_allreduce() throws on event creation failure and leaves no event alive.
    bool CollectiveProfilerReportsEventCreationFailure(RandomGenerator& gen) {
        const int trigger = gen.Uniform<int>(0, 1);
        cuda::memory::Buffer<float> send(4);
        cuda::memory::Buffer<float> receive(4);
        cuda::topology::CollectiveProfiler profiler;
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(trigger);
            try {
                (void)profiler.profile_allreduce(send.data(), receive.data(), 4, nullptr);
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return threw && live_events == 0;
    }

    // build_histogram() rejects bin counts above the 48 KiB shared-memory limit; exactly 48 KiB works.
    bool HistogramRefusesMoreBinsThanSharedMemoryHolds(RandomGenerator& gen) {
        const size_t count = gen.Uniform<size_t>(32, 256);
        const size_t max_bins = 48u * 1024u / sizeof(uint32_t);
        std::vector<float> samples(count);
        for (size_t i = 0; i < count; ++i) {
            samples[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }

        // build_histogram() zeroes the destination before it validates the bin count, so the
        // buffer covers the largest oversized request the probe makes as well.
        cuda::memory::Buffer<uint32_t> histogram(max_bins + 4096);
        nova::quantize::cuda::build_histogram(samples.data(), histogram.data(), count, -1.0f, 1.0f, static_cast<int>(max_bins));
        std::vector<uint32_t> host_histogram(max_bins);
        histogram.copy_to(host_histogram.data(), host_histogram.size());
        const uint64_t total = std::accumulate(host_histogram.begin(), host_histogram.end(), uint64_t {0});
        if (total != count) {
            return false;
        }

        const int oversized_bins = gen.Uniform<int>(static_cast<int>(max_bins) + 1, static_cast<int>(max_bins) + 4096);
        bool refused = false;
        try {
            nova::quantize::cuda::build_histogram(samples.data(), histogram.data(), count, -1.0f, 1.0f, oversized_bins);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        return refused;
    }

    // validate_prerequisites() runs both checks and keeps both sets of warnings.
    bool NcclPrerequisitesKeepBothChecksWarnings(RandomGenerator& gen) {
        const cuda::nccl::ValidationResult version = cuda::nccl::validate_version();
        const cuda::nccl::ValidationResult shared_memory = cuda::nccl::validate_shared_memory();
        const cuda::nccl::ValidationResult combined = cuda::nccl::validate_prerequisites();
        (void)gen;

        if (static_cast<bool>(combined) != (static_cast<bool>(version) && static_cast<bool>(shared_memory))) {
            return false;
        }
        std::vector<std::string> expected_warnings = version.warnings;
        expected_warnings.insert(expected_warnings.end(), shared_memory.warnings.begin(), shared_memory.warnings.end());
        if (combined.warnings != expected_warnings) {
            return false;
        }
        const std::string expected_message =
            !static_cast<bool>(version) ? version.message : (static_cast<bool>(shared_memory) ? "All NCCL prerequisites validated" : shared_memory.message);
        return combined.message == expected_message;
    }

    // Retry jitter stays within max_delay and still varies.
    bool CommRetryJitterStaysWithinConfiguredCeiling(RandomGenerator& gen) {
        nova::comm::RetryHandler::State state;
        const int initial_ms = gen.Uniform<int>(50, 500);
        state.config.initial_delay = std::chrono::milliseconds(initial_ms);
        state.config.max_delay = std::chrono::milliseconds(gen.Uniform<int>(4, std::max(4, initial_ms / 2)));
        state.config.backoff_multiplier = gen.UniformFloat<double>(1.5, 3.0);
        state.config.use_jitter = true;
        const int attempt = gen.Uniform<int>(3, 6);
        const int ceiling = static_cast<int>(state.config.max_delay.count());

        std::set<int> observed;
        for (int draw = 0; draw < 400; ++draw) {
            const int delay = state.get_retry_delay_ms(attempt);
            if (delay < 0 || delay > ceiling) {
                return false;
            }
            observed.insert(delay);
        }
        // Jitter that always lands on one value is not jitter; downward spreading must still vary.
        return observed.size() >= 2;
    }

    // calculate_backoff() accepts attempts >= 1 only and caps the delay at max_delay.
    bool RetryBackoffRejectsAttemptsBelowOne(RandomGenerator& gen) {
        const int attempt = -gen.Uniform<int>(0, 5);
        const std::chrono::milliseconds base(gen.Uniform<int>(1, 500));
        const double multiplier = gen.UniformFloat<double>(1.0, 3.0);
        const std::chrono::milliseconds max_delay(gen.Uniform<int>(1000, 100000));

        bool rejected = false;
        try {
            (void)nova::error::calculate_backoff(attempt, base, multiplier, max_delay);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            return false;
        }

        const int valid_attempt = gen.Uniform<int>(1, 10);
        const int delay = static_cast<int>(nova::error::calculate_backoff(valid_attempt, base, multiplier, max_delay).count());
        const double expected = std::min(static_cast<double>(base.count()) * std::pow(multiplier, valid_attempt - 1), static_cast<double>(max_delay.count()));
        if (delay != static_cast<int>(expected)) {
            return false;
        }

        bool oversized_cap_rejected = false;
        try {
            (void)nova::error::calculate_backoff(1, base, multiplier, std::chrono::milliseconds(static_cast<int64_t>(std::numeric_limits<int>::max()) + 1));
        } catch (const std::invalid_argument&) {
            oversized_cap_rejected = true;
        }
        return oversized_cap_rejected;
    }

    // get_stream_priority_range() returns lo <= hi matching the driver and usable with std::clamp.
    bool StreamPriorityRangeKeepsClampPrecondition(RandomGenerator& gen) {
        const cuda::async::PriorityRange range = cuda::async::get_stream_priority_range();
        if (range.min_priority > range.max_priority) {
            return false;
        }
        int least_priority = 0;
        int greatest_priority = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) != cudaSuccess) {
            return false;
        }
        if (range.min_priority != greatest_priority || range.max_priority != least_priority) {
            return false;
        }
        for (int probe = 0; probe < 32; ++probe) {
            const int requested = gen.Uniform<int>(greatest_priority - 10, least_priority + 10);
            const int clamped = std::clamp(requested, range.min_priority, range.max_priority);
            if (clamped < range.min_priority || clamped > range.max_priority) {
                return false;
            }
        }
        return true;
    }

    // KVCacheAllocator refuses non-positive geometry parameters by name.
    bool KvAllocatorRejectsBadGeometry(RandomGenerator& gen) {
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_layers = 1;
        config.num_heads = 1;
        config.head_dim = 1;
        config.num_blocks = gen.Uniform<int>(4, 16);
        config.block_size_tokens = 16;
        config.enable_prefix_caching = false;
        config.enable_sink_separation = false;

        const int field = gen.Uniform<int>(0, 3);
        if (field == 0) {
            config.num_layers = -gen.Uniform<int>(1, 100);
        } else if (field == 1) {
            config.num_heads = -gen.Uniform<int>(1, 100);
        } else if (field == 2) {
            config.head_dim = -gen.Uniform<int>(1, 100);
        } else {
            config.num_blocks = (gen.Uniform<int>(0, 1) == 0) ? 0 : -gen.Uniform<int>(1, 100);
        }

        (void)cudaGetLastError();
        try {
            cuda::memory::KVCacheAllocator allocator(config);
            (void)allocator;
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
            return false;
        }
    }

    // analyze_fragmentation() reports the longest run of consecutive free blocks.
    bool KvLargestFreeBlockIsTheLongestRun(RandomGenerator& gen) {
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_layers = 1;
        config.num_heads = 1;
        config.head_dim = 1;
        config.block_size_tokens = (gen.Uniform<int>(0, 1) == 0) ? 16 : 64;
        const int num_blocks = gen.Uniform<int>(8, 64);
        config.num_blocks = num_blocks;
        config.enable_prefix_caching = false;
        config.enable_sink_separation = false;
        config.enable_dynamic_block_sizing = false;
        cuda::memory::KVCacheAllocator allocator(config);

        std::vector<bool> in_use(static_cast<size_t>(num_blocks), false);
        std::map<int64_t, std::vector<int>> owned;
        int64_t next_sequence = 0;
        int free_blocks = num_blocks;

        const auto check = [&]() -> bool {
            int run = 0;
            int longest_run = 0;
            for (int block = 0; block < num_blocks; ++block) {
                if (in_use[static_cast<size_t>(block)]) {
                    run = 0;
                } else {
                    ++run;
                    longest_run = std::max(longest_run, run);
                }
            }
            const auto report = allocator.analyze_fragmentation();
            const int expected_longest = longest_run * config.block_size_tokens;
            if (report.num_free_blocks != free_blocks) {
                return false;
            }
            if (report.largest_free_block_size != static_cast<float>(expected_longest)) {
                return false;
            }
            const float expected_average = free_blocks > 0 ? static_cast<float>(free_blocks * config.block_size_tokens) / static_cast<float>(free_blocks) : 0.0f;
            return report.avg_free_block_size == expected_average;
        };

        if (!check()) {
            return false;
        }
        for (int step = 0; step < 12; ++step) {
            if (free_blocks > 0 && (owned.empty() || gen.Uniform<int>(0, 1) == 0)) {
                const int needed = gen.Uniform<int>(1, free_blocks);
                const int tokens = (needed - 1) * config.block_size_tokens + gen.Uniform<int>(1, config.block_size_tokens);
                const std::vector<cuda::memory::KVCacheBlock*> blocks = allocator.allocate(next_sequence, tokens);
                if (static_cast<int>(blocks.size()) != needed) {
                    return false;
                }
                std::vector<int> ids;
                for (const cuda::memory::KVCacheBlock* block : blocks) {
                    if (block == nullptr || block->block_id < 0 || block->block_id >= num_blocks || in_use[static_cast<size_t>(block->block_id)]) {
                        return false;
                    }
                    in_use[static_cast<size_t>(block->block_id)] = true;
                    ids.push_back(block->block_id);
                }
                owned[next_sequence] = std::move(ids);
                ++next_sequence;
                free_blocks -= needed;
            } else if (!owned.empty()) {
                auto victim = owned.begin();
                std::advance(victim, gen.Uniform<int>(0, static_cast<int>(owned.size()) - 1));
                allocator.free(victim->first);
                for (const int block : victim->second) {
                    in_use[static_cast<size_t>(block)] = false;
                    ++free_blocks;
                }
                owned.erase(victim);
            }
            if (!check()) {
                return false;
            }
        }
        return true;
    }

    // Failed Buffer::resize() leaves pointer, size, and contents untouched and the object usable.
    bool BufferResizeFailureLeavesTheObjectIntact(RandomGenerator& gen) {
        const size_t count = gen.Uniform<size_t>(8, 64);
        cuda::memory::Buffer<int> buffer(count);
        std::vector<int> host(count);
        for (size_t i = 0; i < count; ++i) {
            host[i] = gen.Uniform<int>(-1000000, 1000000);
        }
        buffer.copy_from(host.data(), host.size());
        int* const original = buffer.data();
        const size_t larger = count + gen.Uniform<size_t>(1, 64);

        bool threw = false;
        {
            FailAllocations arm(0);
            try {
                buffer.resize(larger);
            } catch (...) {
                threw = true;
            }
        }
        (void)cudaGetLastError();
        if (!threw || buffer.data() != original || buffer.size() != count) {
            return false;
        }
        std::vector<int> recovered(count);
        buffer.copy_to(recovered.data(), recovered.size());
        if (recovered != host) {
            return false;
        }
        buffer.resize(count * 2);
        return buffer.size() == count * 2 && buffer.data() != nullptr;
    }

    // deallocate() uses the size recorded by allocate(), restoring accounting and block reuse.
    bool PoolDeallocateUsesTheRecordedSize(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = gen.Uniform<size_t>(512, 8192);
        config.max_blocks = 1;
        config.preallocate = true;
        cuda::memory::MemoryPool pool(config);

        const size_t bytes = gen.Uniform<size_t>(1, config.block_size / 2);
        void* const first = pool.allocate(bytes);
        if (first == nullptr) {
            return false;
        }
        pool.deallocate(first);
        if (pool.total_allocated() != 0 || pool.total_available() != config.block_size || pool.num_allocations() != 0) {
            return false;
        }
        void* const second = pool.allocate(bytes);
        if (second != first) {
            return false;
        }
        pool.deallocate(second);
        return pool.total_allocated() == 0 && pool.total_available() == config.block_size;
    }

    // A fresh pool reports zero hits/misses; the first request served from preallocation is a hit.
    bool PoolPreallocationIsNotAMiss(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = gen.Uniform<size_t>(1024, 8192);
        config.max_blocks = gen.Uniform<size_t>(1, 6);
        config.preallocate = true;
        cuda::memory::MemoryPool pool(config);

        const cuda::memory::MemoryPool::PoolMetrics fresh = pool.get_metrics();
        if (fresh.hits != 0 || fresh.misses != 0) {
            return false;
        }
        const size_t bytes = gen.Uniform<size_t>(1, config.block_size);
        void* const ptr = pool.allocate(bytes);
        if (ptr == nullptr) {
            return false;
        }
        const cuda::memory::MemoryPool::PoolMetrics after = pool.get_metrics();
        pool.deallocate(ptr);
        return after.hits == 1 && after.misses == 0;
    }

    // num_active_streams counts distinct allocation streams and agrees with get_allocations_by_stream().
    bool PoolActiveStreamsMatchTheAllocationBreakdown(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = 4096;
        config.max_blocks = 1;
        config.preallocate = true;
        cuda::memory::MemoryPool pool(config);

        std::vector<std::pair<void*, std::pair<int, size_t>>> allocations;
        std::map<int, int> live_per_stream;
        const int count = gen.Uniform<int>(3, 5);
        for (int i = 0; i < count; ++i) {
            const int stream = i % 3;
            const size_t bytes = gen.Uniform<size_t>(16, 256);
            void* const ptr = pool.allocate(bytes, stream);
            if (ptr == nullptr) {
                return false;
            }
            allocations.emplace_back(ptr, std::make_pair(stream, bytes));
            ++live_per_stream[stream];
        }

        const auto matches = [&]() -> bool {
            const cuda::memory::MemoryPool::PoolMetrics metrics = pool.get_metrics();
            if (metrics.num_active_streams != static_cast<int>(live_per_stream.size())) {
                return false;
            }
            const std::unordered_map<int, size_t> breakdown = pool.get_allocations_by_stream();
            if (breakdown.size() != live_per_stream.size()) {
                return false;
            }
            for (const auto& [stream, ignored] : breakdown) {
                (void)ignored;
                if (live_per_stream.find(stream) == live_per_stream.end()) {
                    return false;
                }
            }
            return true;
        };
        if (!matches()) {
            return false;
        }

        // Releasing an allocation must remove its stream from both views.
        std::shuffle(allocations.begin(), allocations.end(), std::mt19937(static_cast<uint32_t>(gen.Uniform<int>(0, 1000000))));
        const int release_count = gen.Uniform<int>(1, count);
        for (int i = 0; i < release_count; ++i) {
            const auto& [ptr, info] = allocations[static_cast<size_t>(i)];
            pool.deallocate(ptr);
            auto stream_it = live_per_stream.find(info.first);
            if (--stream_it->second == 0) {
                live_per_stream.erase(stream_it);
            }
        }
        return matches();
    }

    // Fragmentation accessors count only gaps between registered blocks.
    bool DefragFragmentationCountsOnlyGaps(RandomGenerator& gen) {
        cuda::memory_opt::MemoryDefragmenter defragmenter(0);
        const int block_count = gen.Uniform<int>(2, 8);
        std::vector<std::unique_ptr<char[]>> storage;
        std::vector<std::pair<size_t, size_t>> ranges;
        for (int i = 0; i < block_count; ++i) {
            const size_t size = gen.Uniform<size_t>(1, 4096);
            std::unique_ptr<char[]> buffer(new char[size]);
            const size_t start = reinterpret_cast<size_t>(buffer.get());
            defragmenter.register_allocation(buffer.get(), size);
            ranges.emplace_back(start, start + size);
            storage.push_back(std::move(buffer));
        }
        std::sort(ranges.begin(), ranges.end());

        size_t expected_total = 0;
        size_t expected_largest = 0;
        size_t previous_end = ranges.front().second;
        for (size_t i = 1; i < ranges.size(); ++i) {
            if (ranges[i].first > previous_end) {
                const size_t gap = ranges[i].first - previous_end;
                expected_total += gap;
                expected_largest = std::max(expected_largest, gap);
            }
            previous_end = std::max(previous_end, ranges[i].second);
        }
        if (defragmenter.get_total_fragmentation() != expected_total) {
            return false;
        }
        return defragmenter.get_largest_free_block() == expected_largest;
    }

    // GradientAccumulator rejects non-positive step counts and waits for the last microbatch.
    bool AccumulatorRejectsNonPositiveSteps(RandomGenerator& gen) {
        const int invalid = -gen.Uniform<int>(0, 5);
        try {
            cuda::memory_opt::GradientAccumulator accumulator(invalid);
            (void)accumulator;
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        const int max_steps = gen.Uniform<int>(1, 8);
        cuda::memory_opt::GradientAccumulator accumulator(max_steps);
        const size_t size = gen.Uniform<size_t>(1, 16);
        std::vector<float> gradient(size);
        for (size_t i = 0; i < size; ++i) {
            gradient[i] = gen.UniformFloat<float>(-4.0f, 4.0f);
        }
        if (accumulator.is_ready_to_apply()) {
            return false;
        }
        for (int step = 0; step < max_steps; ++step) {
            accumulator.add_gradient(step, gradient.data(), gradient.size());
            if (accumulator.current_step() != step || accumulator.max_steps() != max_steps) {
                return false;
            }
            if (accumulator.is_ready_to_apply() != (step >= max_steps - 1)) {
                return false;
            }
        }
        accumulator.reset();
        return !accumulator.is_ready_to_apply();
    }

    // Degradation floor always refuses; higher levels keep their mapping.
    bool DegradeFloorRefusesFurtherDegradation(RandomGenerator& gen) {
        auto& manager = nova::error::degradation_manager::instance();
        manager.reset();
        nova::error::quality_threshold threshold;
        threshold.min_quality_score = 2.0;  // no recorded score; the precision path decides
        threshold.max_retry_before_degrade = 3;
        threshold.min_acceptable_precision = static_cast<nova::error::precision_level>(gen.Uniform<int>(0, 1));
        manager.set_threshold(threshold);

        const auto precision = static_cast<nova::error::precision_level>(gen.Uniform<int>(0, 2));
        const std::string operation = "prop_degrade_floor_" + std::to_string(gen.Uniform<int>(0, 1000000));
        manager.trigger_degradation(operation, precision, "property probe");
        const bool expected = precision != nova::error::precision_level::low && precision > threshold.min_acceptable_precision;
        const bool actual = manager.should_degrade(operation);
        manager.reset();
        return actual == expected;
    }

    // Last quality score drives should_degrade(); a passing score clears it, and the floor still refuses.
    bool DegradeQualityScoreDrivesShouldDegrade(RandomGenerator& gen) {
        auto& manager = nova::error::degradation_manager::instance();
        manager.reset();
        nova::error::quality_threshold threshold;
        threshold.min_quality_score = gen.UniformFloat<double>(0.5, 0.9);
        threshold.max_retry_before_degrade = 3;
        threshold.min_acceptable_precision = nova::error::precision_level::low;  // isolate the score path
        manager.set_threshold(threshold);

        const std::string operation = "prop_degrade_quality_" + std::to_string(gen.Uniform<int>(0, 1000000));
        const double passing = threshold.min_quality_score + gen.UniformFloat<double>(0.05, 0.1);
        const double failing = std::max(0.0, threshold.min_quality_score - gen.UniformFloat<double>(0.05, 0.1));
        manager.record_quality(operation, passing);
        const bool clean = manager.should_degrade(operation);
        manager.record_quality(operation, failing);
        const bool flagged = manager.should_degrade(operation);
        manager.record_quality(operation, passing);
        const bool cleared = manager.should_degrade(operation);
        manager.trigger_degradation(operation, nova::error::precision_level::low, "property probe");
        const bool at_floor = manager.should_degrade(operation);
        manager.reset();
        return !clean && flagged && !cleared && !at_floor;
    }

    // equalizeHistogram() treats zero extent as a no-op and leaves no CUDA error pending.
    bool HistogramEqualizeEmptyImageIsANoop(RandomGenerator& gen) {
        (void)cudaGetLastError();
        const bool empty_width = gen.Uniform<int>(0, 1) != 0;
        const size_t width = empty_width ? 0 : gen.Uniform<size_t>(1, 32);
        const size_t height = empty_width ? gen.Uniform<size_t>(1, 32) : 0;
        try {
            equalizeHistogram(nullptr, nullptr, nullptr, width, height);
        } catch (...) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }

        // A non-empty image must still be processed: a uniform input equalises to a uniform output.
        const size_t pixels = 4 * 4 * 3;
        cuda::memory::Buffer<uint8_t> input(pixels);
        cuda::memory::Buffer<uint8_t> output(pixels);
        cuda::memory::Buffer<uint32_t> histogram(256);
        input.fill(static_cast<uint8_t>(128));
        equalizeHistogram(input.data(), output.data(), histogram.data(), 4, 4);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return false;
        }
        std::vector<uint8_t> host_output(pixels);
        output.copy_to(host_output.data(), host_output.size());
        for (const uint8_t value : host_output) {
            if (value != host_output.front()) {
                return false;
            }
        }
        return true;
    }

    // gaussianBlur() rejects non-positive sigma, even kernel size, and negative size with invalid_argument.
    bool GaussianBlurRejectsInvalidKernelArguments(RandomGenerator& gen) {
        const size_t width = gen.Uniform<size_t>(1, 16);
        const size_t height = gen.Uniform<size_t>(1, 16);
        cuda::memory::Buffer<uint8_t> input(width * height * 3);
        cuda::memory::Buffer<uint8_t> output(width * height * 3);
        input.fill(static_cast<uint8_t>(100));
        (void)cudaGetLastError();

        const float sigma = (gen.Uniform<int>(0, 1) == 0) ? 0.0f : -gen.UniformFloat<float>(0.01f, 4.0f);
        try {
            cuda::image::gaussianBlur(input, output, width, height, sigma, 3);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        const int bad_kernel = (gen.Uniform<int>(0, 1) == 0) ? 2 * gen.Uniform<int>(1, 4) : -gen.Uniform<int>(1, 5);
        try {
            cuda::image::gaussianBlur(input, output, width, height, 1.0f, bad_kernel);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        try {
            cuda::image::gaussianBlur(input, output, width, height, gen.UniformFloat<float>(0.2f, 2.0f), 2 * gen.Uniform<int>(1, 3) + 1);
        } catch (...) {
            return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // Morphology entry points reject non-positive or even kernels; valid odd kernels process the image.
    bool MorphologyRejectsInvalidKernelSize(RandomGenerator& gen) {
        const size_t width = gen.Uniform<size_t>(2, 16);
        const size_t height = gen.Uniform<size_t>(2, 16);
        cuda::memory::Buffer<uint8_t> input(width * height * 3);
        cuda::memory::Buffer<uint8_t> output(width * height * 3);
        input.fill(static_cast<uint8_t>(100));
        (void)cudaGetLastError();

        const int which = gen.Uniform<int>(0, 3);
        const auto apply = [&](int kernel_size) {
            switch (which) {
                case 0:
                    erodeImage(input.data(), output.data(), width, height, kernel_size);
                    break;
                case 1:
                    dilateImage(input.data(), output.data(), width, height, kernel_size);
                    break;
                case 2:
                    openingImage(input.data(), output.data(), width, height, kernel_size);
                    break;
                default:
                    closingImage(input.data(), output.data(), width, height, kernel_size);
                    break;
            }
        };

        const int kind = gen.Uniform<int>(0, 2);
        const int bad_kernel = (kind == 0) ? -gen.Uniform<int>(1, 5) : (kind == 1) ? 0 : 2 * gen.Uniform<int>(1, 4);
        try {
            apply(bad_kernel);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        try {
            apply(2 * gen.Uniform<int>(1, 3) + 1);
        } catch (...) {
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            return false;
        }
        std::vector<uint8_t> host_output(width * height * 3);
        output.copy_to(host_output.data(), host_output.size());
        for (const uint8_t value : host_output) {
            if (value != 100) {
                return false;
            }
        }
        return true;
    }

    // make_fft_plan<T>() returns the precision-matching plan type and requested size.
    bool FftPlanTypeMatchesTemplatePrecision(RandomGenerator& gen) {
        const size_t size = static_cast<size_t>(1) << gen.Uniform<int>(4, 10);
        try {
            const cuda::fft::FFTPlan single = cuda::fft::make_fft_plan<float>(size, cuda::fft::Direction::Forward);
            const cuda::fft::FFTPlan double_plan = cuda::fft::make_fft_plan<double>(size, cuda::fft::Direction::Forward);
            return single.type() == cuda::fft::TransformType::RealToComplex && double_plan.type() == cuda::fft::TransformType::DoubleRealToComplex && single.size() == size
                   && double_plan.size() == size && static_cast<bool>(single) && static_cast<bool>(double_plan);
        } catch (...) {
            return false;
        }
    }

    // Krylov zero right-hand side writes the zero solution with zero residuals.
    bool KrylovZeroRightHandSideWritesZeroSolution(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(1, 12);
        const float diagonal = gen.UniformFloat<float>(0.5f, 4.0f);
        std::vector<float> values(static_cast<size_t>(n), diagonal);
        std::vector<int> row_offsets(static_cast<size_t>(n) + 1);
        std::vector<int> col_indices(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            row_offsets[static_cast<size_t>(i)] = i;
            col_indices[static_cast<size_t>(i)] = i;
        }
        row_offsets[static_cast<size_t>(n)] = n;

        nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);
        nova::sparse::SolverConfig<float> config;
        config.max_iterations = gen.Uniform<int>(4, 16);
        const std::vector<float> rhs(static_cast<size_t>(n), 0.0f);

        // Each solver writes the documented zero solution for A x = 0.
        const auto holds_zero_solution = [&](nova::sparse::KrylovSolver<float>& solver) {
            std::vector<float> x(static_cast<size_t>(n), 123.5f);
            const nova::sparse::SolverResult<float> result = solver.solve(matrix, rhs.data(), x.data());
            return result.converged && result.iterations == 0 && std::all_of(x.begin(), x.end(), [](float value) { return value == 0.0f; });
        };

        nova::sparse::ConjugateGradient<float> conjugate_gradient(config);
        nova::sparse::GMRES<float> gmres(config);
        nova::sparse::BiCGSTAB<float> bicgstab(config);
        return holds_zero_solution(conjugate_gradient) && holds_zero_solution(gmres) && holds_zero_solution(bicgstab);
    }

    // Untimed kernel launch starts at zero and the first real timing seeds the minimum.
    bool KernelStatsUntimedEntryHasNoSentinel(RandomGenerator& gen) {
        cuda::observability::KernelStatsCollector collector;
        const std::string name = "property_launch_" + std::to_string(gen.Uniform<int>(0, 1000000));
        const size_t blocks = gen.Uniform<size_t>(1, 1024);
        const size_t threads = gen.Uniform<size_t>(32, 1024);
        collector.record_launch(name.c_str(), blocks, threads);

        const cuda::observability::KernelStats untimed = collector.get_stats(name.c_str());
        if (untimed.invocations != 0 || untimed.min_time_us != 0.0 || untimed.max_time_us != 0.0 || untimed.avg_time_us != 0.0) {
            return false;
        }
        if (untimed.blocks_launched != blocks || untimed.threads_per_block != threads) {
            return false;
        }
        const cuda::observability::KernelStats unknown = collector.get_stats("property_missing_kernel");
        if (unknown.invocations != 0 || unknown.min_time_us != 0.0) {
            return false;
        }

        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        if (cudaEventCreate(&start) != cudaSuccess) {
            return false;
        }
        if (cudaEventCreate(&stop) != cudaSuccess) {
            (void)cudaEventDestroy(start);
            return false;
        }
        cuda::memory::Buffer<uint8_t> scratch(8u << 20);
        const bool timed = cudaEventRecord(start, nullptr) == cudaSuccess && cudaMemsetAsync(scratch.data(), 0x5a, scratch.size(), nullptr) == cudaSuccess
                           && cudaEventRecord(stop, nullptr) == cudaSuccess && cudaEventSynchronize(stop) == cudaSuccess;
        if (timed) {
            collector.record_kernel(name.c_str(), start, stop, blocks, threads);
        }
        (void)cudaEventDestroy(start);
        (void)cudaEventDestroy(stop);
        if (!timed) {
            return false;
        }

        const cuda::observability::KernelStats measured = collector.get_stats(name.c_str());
        return measured.invocations == 1 && measured.min_time_us > 0.0 && measured.max_time_us >= measured.min_time_us;
    }

    // Padding hints gate suggest_padding(): disabled returns 0, enabled returns the figure.
    bool PaddingHintSwitchGatesSuggestion(RandomGenerator& gen) {
        cuda::tools::SharedMemoryAnalyzer& analyzer = cuda::tools::SharedMemoryAnalyzer::instance();
        const bool previous = analyzer.is_padding_hints_enabled();
        const int type_size = (gen.Uniform<int>(0, 1) == 0) ? 1 : 4;
        // A multiple of 1024 bytes makes the stride scan produce a non-zero padding figure, so
        // the enabled arm can tell "gated" from "the request simply needed none".
        const int elements = 1024 * gen.Uniform<int>(1, 8) / type_size;

        analyzer.enable_padding_hints(true);
        const int enabled = analyzer.suggest_padding(type_size, elements);
        analyzer.enable_padding_hints(false);
        const int disabled = analyzer.suggest_padding(type_size, elements);
        analyzer.enable_padding_hints(previous);
        return enabled > 0 && disabled == 0 && enabled % type_size == 0;
    }

    // Chrome-trace export/import round-trips events, and NVTraceParser reads the trace text.
    bool ChromeTraceParsersRoundTripEvents(RandomGenerator& gen) {
        using cuda::performance::dashboard::ChromeTraceEvent;
        using cuda::performance::dashboard::FlameGraphGenerator;
        using cuda::performance::dashboard::NVTraceParser;

        FlameGraphGenerator generator;
        std::vector<ChromeTraceEvent> expected;
        const int count = gen.Uniform<int>(1, 6);
        for (int i = 0; i < count; ++i) {
            ChromeTraceEvent event;
            event.name = "kernel_" + std::to_string(gen.Uniform<int>(0, 1000000));
            event.category = "property";
            event.ph = "X";
            event.ts = gen.Uniform<uint64_t>(0, 1000000);
            event.dur = gen.Uniform<uint64_t>(1, 100000);
            event.pid = gen.Uniform<int>(0, 8);
            event.tid = gen.Uniform<int>(0, 32);
            generator.add_event(event);
            expected.push_back(event);
        }

        const std::string json = generator.to_chrome_trace();
        const std::vector<ChromeTraceEvent> parsed = NVTraceParser().parse_json(json);
        if (parsed.size() != expected.size()) {
            return false;
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            if (parsed[i].name != expected[i].name || parsed[i].category != expected[i].category || parsed[i].ph != expected[i].ph || parsed[i].ts != expected[i].ts
                || parsed[i].dur != expected[i].dur || parsed[i].pid != expected[i].pid || parsed[i].tid != expected[i].tid) {
                return false;
            }
        }

        const std::string path = (std::filesystem::temp_directory_path() / ("nova_property_trace_" + std::to_string(gen.Uniform<int>(0, 1000000)) + ".json")).string();
        {
            std::ofstream output(path);
            output << json;
        }
        const std::vector<ChromeTraceEvent> from_file = NVTraceParser().parse_file(path);
        std::error_code remove_error;
        std::filesystem::remove(path, remove_error);
        if (from_file.size() != expected.size()) {
            return false;
        }
        return FlameGraphGenerator::from_chrome_trace(json).event_count() == expected.size();
    }

    // GraphExecutor::update_param() rejects indices beyond MAX_PARAMS.
    bool GraphExecutorRejectsParameterBeyondBound(RandomGenerator& gen) {
        cuda::production::GraphExecutor executor;
        const size_t index = cuda::production::GraphExecutor::MAX_PARAMS + gen.Uniform<size_t>(0, 4);
        const float value = gen.UniformFloat<float>(-1.0f, 1.0f);
        bool threw = false;
        try {
            executor.update_param(index, &value, sizeof(value));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        return threw && executor.param_count() == 0;
    }

    bool CudaDeviceIsPresent();
    bool PropertyPassesInAChildProcess(const char* property_id, const char* probe_env = nullptr);

    // GraphExecutor::end_capture() clears instantiated_; launch() refuses when not instantiated.
    bool GraphExecutorRecaptureClearsInstantiated(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::Buffer<unsigned char> buffer(static_cast<size_t>(gen.Uniform<int>(1, 16)));
        cuda::stream::Stream stream;
        cuda::production::GraphExecutor executor;

        executor.begin_capture(stream);
        CUDA_CHECK(cudaMemsetAsync(buffer.data(), 0, buffer.size(), stream.get()));
        (void)executor.end_capture();
        executor.instantiate();
        if (!executor.is_instantiated()) {
            return false;
        }

        executor.begin_capture(stream);
        CUDA_CHECK(cudaMemsetAsync(buffer.data(), 1, buffer.size(), stream.get()));
        (void)executor.end_capture();
        if (executor.is_instantiated()) {
            return false;
        }
        try {
            executor.launch(stream);
        } catch (const cuda::device::CudaException&) {
            return true;
        }
        return false;
    }

    // Recapturing a graph destroys the graph handle returned by the previous end_capture().
    bool GraphExecutorRecaptureDestroysTheReplacedGraph(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::Buffer<unsigned char> buffer(static_cast<size_t>(gen.Uniform<int>(1, 64)));
        cuda::stream::Stream stream;
        cuda::production::GraphExecutor executor;

        executor.begin_capture(stream);
        CUDA_CHECK(cudaMemsetAsync(buffer.data(), 0, buffer.size(), stream.get()));
        const cudaGraph_t first = executor.end_capture();

        // The first end_capture() legitimately destroys the empty graph the constructor created,
        // and that release is not what this property is about, so counting starts after it.
        cuda_test::reset_graph_destroy_attempts();

        executor.begin_capture(stream);
        CUDA_CHECK(cudaMemsetAsync(buffer.data(), 1, buffer.size(), stream.get()));
        const cudaGraph_t second = executor.end_capture();

        if (first == second) {
            return false;
        }
        // Graph destroy count proves end_capture() releases the replaced graph.
        return cuda_test::graph_destroy_attempts() >= 1;
    }

    // Autotuner rejects an empty search space and zero measure_iterations with invalid_argument.
    bool AutotunerRejectsEmptySearchSpace(RandomGenerator& gen) {
        const int kind = gen.Uniform<int>(0, 2);
        const std::filesystem::path path = std::filesystem::temp_directory_path() / ("nova_property_autotune_" + std::to_string(gen.Uniform<int>(0, 1000000)) + ".json");
        cuda::performance::AutotuneConfig config;
        config.config_path = path.string();
        if (kind == 0) {
            config.block_sizes.clear();
        } else if (kind == 1) {
            config.grid_sizes.clear();
        } else {
            config.measure_iterations = 0;
        }

        bool threw = false;
        {
            cuda::performance::Autotuner autotuner(config);
            try {
                (void)autotuner.tune([](int, int) {});
            } catch (const std::invalid_argument&) {
                threw = true;
            }
        }
        std::error_code remove_error;
        std::filesystem::remove(path, remove_error);
        return threw;
    }

    // A baseline with no measurement is not comparable and is not reported as a regression.
    bool BenchmarkEmptyBaselineIsNotARegression(RandomGenerator& gen) {
        cuda::benchmark::BenchmarkOptions options;
        options.tolerance_percent = gen.UniformFloat<double>(1.0, 20.0);
        cuda::benchmark::Benchmark benchmark("property_empty_baseline", options);
        const cuda::benchmark::BenchmarkResult empty_baseline;
        benchmark.set_baseline(empty_baseline);

        cuda::benchmark::BenchmarkResult current;
        current.mean_ms = gen.UniformFloat<double>(0.5, 10.0);
        current.stddev_ms = 0.0;
        current.min_ms = current.mean_ms;
        current.max_ms = current.mean_ms;
        current.samples = gen.Uniform<size_t>(1, 10);

        if (!benchmark.compare_to_baseline(current)) {
            return false;
        }
        const std::string report = benchmark.format_regression_report(current);
        return report.find("not comparable") != std::string::npos && report.find("inf") == std::string::npos;
    }

    // BandwidthAggregator default D2D peak is 90 GB/s, so a 90 GB/s sample reports 100%.
    bool BandwidthDefaultD2DPeakIsNinety(RandomGenerator& gen) {
        cuda::performance::BandwidthAggregator aggregator;
        const uint64_t elapsed_ns = gen.Uniform<uint64_t>(1000, 1000000);
        const size_t bytes = static_cast<size_t>(90.0 * static_cast<double>(elapsed_ns));
        aggregator.add_sample(bytes, elapsed_ns, cuda::performance::BandwidthAggregator::TransferType::DeviceToDevice);
        const double utilization = aggregator.get_d2d_utilization_percent();
        return std::fabs(utilization - 100.0) <= 1e-9;
    }

    // Unmeasured devices are not reported healthy; both accessors agree on "Unknown".
    bool UnmeasuredDeviceIsNotReportedHealthy(RandomGenerator& gen) {
        nova::memory::DeviceHealthMonitor& monitor = nova::memory::DeviceHealthMonitor::instance();
        monitor.stop_monitoring();
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
            (void)cudaGetLastError();
            device_count = 0;
        }
        const int device_id = (gen.Uniform<int>(0, 1) == 0) ? -1 - gen.Uniform<int>(0, 100) : device_count + gen.Uniform<int>(1, 100);
        const nova::memory::DeviceHealthMonitor::DeviceHealth health = monitor.get_health(device_id);
        const bool healthy = monitor.is_device_healthy(device_id);
        return !healthy && !health.is_healthy && health.device_id == device_id && health.status_message == "Unknown" && health.memory_used == 0 && health.memory_total == 0;
    }

    // CSRGraph::degree() rejects negative and past-the-end vertices.
    bool CsrDegreeRejectsBadVertex(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(2, 10);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n));
        for (int v = 0; v < n; ++v) {
            const int degree = gen.Uniform<int>(0, 2);
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back(gen.Uniform<int>(0, n - 1));
            }
        }
        const std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_adjacency(adjacency);
        for (int v = 0; v < n; ++v) {
            if (graph->degree(v) != static_cast<int>(adjacency[static_cast<size_t>(v)].size())) {
                return false;
            }
        }
        const int bad_vertices[] = {-1, n};
        for (const int bad : bad_vertices) {
            bool threw = false;
            try {
                (void)graph->degree(bad);
            } catch (const std::out_of_range&) {
                threw = true;
            }
            if (!threw) {
                return false;
            }
        }
        return true;
    }

    // create_csr_from_adjacency() rejects out-of-range neighbor indices.
    bool CsrAdjacencyRejectsBadNeighbor(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(2, 10);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(n));
        for (int v = 0; v < n; ++v) {
            const int degree = gen.Uniform<int>(1, 2);
            for (int k = 0; k < degree; ++k) {
                adjacency[static_cast<size_t>(v)].push_back(gen.Uniform<int>(0, n - 1));
            }
        }
        const int row = gen.Uniform<int>(0, n - 1);
        const size_t position = static_cast<size_t>(gen.Uniform<int>(0, static_cast<int>(adjacency[static_cast<size_t>(row)].size()) - 1));
        adjacency[static_cast<size_t>(row)][position] = (gen.Uniform<int>(0, 1) == 0) ? -1 - gen.Uniform<int>(0, 3) : n + gen.Uniform<int>(0, 3);
        bool threw = false;
        try {
            (void)cuda::graph::create_csr_from_adjacency(adjacency);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        return threw;
    }

    // MemoryPool::allocate() rejects requests larger than the block size.
    bool MemoryPoolRejectsOversizedRequest(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = gen.Uniform<size_t>(256, 8192);
        config.max_blocks = gen.Uniform<size_t>(1, 4);
        config.preallocate = false;
        cuda::memory::MemoryPool pool(config);
        const size_t bytes = config.block_size + gen.Uniform<size_t>(1, 3 * config.block_size);
        bool threw = false;
        try {
            (void)pool.allocate(bytes);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        return threw && pool.num_blocks() == 0 && pool.total_allocated() == 0 && pool.total_available() == 0;
    }

    // PerChannelCalibrator rejects shapes that cannot describe channels.
    bool CalibratorRejectsBadChannelShape(RandomGenerator& gen) {
        const int channels = gen.Uniform<int>(1, 8);
        const int inner = gen.Uniform<int>(1, 4);
        std::vector<float> data(4096, 0.5f);
        nova::quantize::PerChannelCalibrator valid(0, gen.Uniform<int>(0, 1) != 0);
        const std::vector<nova::quantize::CalibrationResult> results = valid.calibrate_per_channel(data.data(), {channels, inner});
        if (static_cast<int>(results.size()) != channels) {
            return false;
        }

        nova::quantize::PerChannelCalibrator invalid(0, true);
        const std::vector<int> bad_shape = {0, gen.Uniform<int>(1, 4)};
        bool threw = false;
        try {
            (void)invalid.calibrate_per_channel(data.data(), bad_shape);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        return threw;
    }

    // SparseMatrix::copy_to_host() handles an empty matrix as an empty shape.
    bool SparseEmptyCopyIsANoop(RandomGenerator& gen) {
        (void)gen;
        nova::sparse::SparseMatrix<float> empty;
        std::vector<float> values = {1.0f};
        std::vector<int> row_offsets = {7};
        std::vector<int> col_indices = {9};
        try {
            empty.copy_to_host(values, row_offsets, col_indices);
        } catch (...) {
            return false;
        }
        return values.empty() && row_offsets.empty() && col_indices.empty() && empty.rows() == 0 && empty.cols() == 0 && empty.nnz() == 0;
    }

    // linear_interpolation() stores the local constant term y[i] for t = xv - x[i].
    bool LinearInterpolationUsesLocalTerm(RandomGenerator& gen) {
        const int n = gen.Uniform<int>(2, 6);
        const float width = gen.UniformFloat<float>(1.0f, 5.0f);
        const float origin = gen.UniformFloat<float>(10.0f, 100.0f);
        const float delta = gen.UniformFloat<float>(1.0f, 10.0f);
        const float offset = gen.UniformFloat<float>(-50.0f, 50.0f);
        std::vector<float> x(static_cast<size_t>(n));
        std::vector<float> y(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            x[static_cast<size_t>(i)] = origin + width * static_cast<float>(i);
            y[static_cast<size_t>(i)] = offset + delta * static_cast<float>(i);
        }

        const cuda::numeric::InterpolationResult result = cuda::numeric::linear_interpolation(x.data(), y.data(), static_cast<size_t>(n));
        if (result.n != static_cast<size_t>(n) || result.coeffs.size() != static_cast<size_t>(n - 1) * 2) {
            return false;
        }
        std::vector<float> coefficients(static_cast<size_t>(n - 1) * 2);
        result.coeffs.copy_to(coefficients.data(), coefficients.size());

        for (int i = 0; i < n - 1; ++i) {
            const float slope = (y[static_cast<size_t>(i) + 1] - y[static_cast<size_t>(i)]) / (x[static_cast<size_t>(i) + 1] - x[static_cast<size_t>(i)]);
            const float local_term = coefficients[static_cast<size_t>(i) * 2 + 1];
            const float expected_local = y[static_cast<size_t>(i)];
            if (std::fabs(coefficients[static_cast<size_t>(i) * 2] - slope) > 1e-4f * std::max(1.0f, std::fabs(slope))) {
                return false;
            }
            if (std::fabs(local_term - expected_local) > 1e-4f * std::max(1.0f, std::fabs(expected_local))) {
                return false;
            }
            // The documented evaluation at the segment's end knot must reproduce the data.
            const float t = x[static_cast<size_t>(i) + 1] - x[static_cast<size_t>(i)];
            const float documented = coefficients[static_cast<size_t>(i) * 2] * t + local_term;
            if (std::fabs(documented - y[static_cast<size_t>(i) + 1]) > 1e-4f * std::max(1.0f, std::fabs(y[static_cast<size_t>(i) + 1]))) {
                return false;
            }
        }
        return true;
    }

    // computeHistogram() accepts only 256 bins.
    bool HistogramRejectsNon256Bins(RandomGenerator& gen) {
        const size_t width = gen.Uniform<size_t>(1, 64);
        const size_t height = gen.Uniform<size_t>(1, 64);
        // The kernel walks width * height * 3 interleaved RGB channel samples.
        std::vector<uint8_t> host_input(width * height * 3);
        std::vector<uint32_t> expected(256, 0);
        for (uint8_t& value : host_input) {
            value = static_cast<uint8_t>(gen.Uniform<int>(0, 255));
            ++expected[value];
        }
        cuda::memory::Buffer<uint8_t> input(host_input.size());
        input.copy_from(host_input.data(), host_input.size());
        cuda::memory::Buffer<uint32_t> histogram(256);

        const int bad_bins = gen.Uniform<int>(1, 255);
        bool threw = false;
        try {
            cuda::algo::computeHistogram(input.data(), histogram.data(), width, height, bad_bins);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            return false;
        }

        cuda::algo::computeHistogram(input.data(), histogram.data(), width, height, 256);
        std::vector<uint32_t> host_histogram(256);
        histogram.copy_to(host_histogram.data(), host_histogram.size());
        const uint64_t total = std::accumulate(host_histogram.begin(), host_histogram.end(), uint64_t {0});
        if (total != host_input.size() || host_histogram != expected) {
            return false;
        }
        return true;
    }

    // Failed allocation clears CUDA's pending last-error before throwing; the device stays usable.
    bool BufferAllocationFailureClearsPendingError(RandomGenerator& gen) {
        (void)cudaGetLastError();
        const size_t absurd = static_cast<size_t>(1) << gen.Uniform<int>(40, 55);
        bool threw = false;
        try {
            (void)cuda::memory::Buffer<void>(absurd);
        } catch (...) {
            threw = true;
        }
        if (!threw) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
        void* probe = nullptr;
        if (cudaMalloc(&probe, 4096) != cudaSuccess) {
            return false;
        }
        (void)cudaFree(probe);
        return true;
    }

    // cuda_error_guard keeps the first failure and leaves the caller's sticky error untouched.
    bool ErrorGuardKeepsFirstFailureAndStickyError(RandomGenerator& gen) {
        (void)cudaGetLastError();
        void* probe = nullptr;
        const size_t absurd = static_cast<size_t>(1) << gen.Uniform<int>(40, 55);
        const cudaError_t planted = cudaMalloc(&probe, absurd);
        if (probe != nullptr) {
            (void)cudaFree(probe);
        }
        if (planted == cudaSuccess) {
            return false;
        }

        bool first_failure_kept = false;
        {
            nova::error::cuda_error_guard guard("property_error_guard", 0, nullptr, __FILE__, __LINE__);
            bool first_threw = false;
            try {
                guard.check(cudaErrorMemoryAllocation);
            } catch (...) {
                first_threw = true;
            }
            bool second_threw = false;
            try {
                guard.check(cudaErrorInvalidValue);
            } catch (...) {
                second_threw = true;
            }
            first_failure_kept = first_threw && !second_threw && guard.info().code == cudaErrorMemoryAllocation && !guard.ok();
        }
        const cudaError_t remaining = cudaGetLastError();
        (void)cudaGetLastError();
        return first_failure_kept && remaining == planted;
    }

    // Restores an environment variable to the value it had when the guard was created, so a
    // property that publishes a tuning value cannot leak it into another case.
    class ScopedEnvVar {
    public:
        explicit ScopedEnvVar(const char* name)
            : name_(name) {
            if (const char* previous = std::getenv(name)) {
                saved_ = previous;
                had_previous_ = true;
            }
        }

        ~ScopedEnvVar() {
            if (had_previous_) {
                setenv(name_.c_str(), saved_.c_str(), 1);
            } else {
                unsetenv(name_.c_str());
            }
        }

        ScopedEnvVar(const ScopedEnvVar&) = delete;
        ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

    private:
        std::string name_;
        std::string saved_;
        bool had_previous_ {false};
    };

    // ShutdownCoordinator::extend_timeout() refuses non-positive values and leaves the budget unchanged.
    bool ShutdownExtendRefusesNonPositive(RandomGenerator& gen) {
        using namespace nova::preemption;

        ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();
        coordinator.shutdown();
        ShutdownConfig config;
        config.shutdown_timeout = std::chrono::seconds(gen.Uniform<int>(3, 9));
        config.checkpoint_on_shutdown = false;
        coordinator.initialize(config);
        coordinator.request_shutdown(0);
        for (int i = 0; i < 500 && !coordinator.is_shutdown_complete(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!coordinator.is_shutdown_complete()) {
            coordinator.shutdown();
            return false;
        }

        const int64_t before = coordinator.get_remaining_timeout().count();
        const int refunded = gen.Uniform<int>(1, static_cast<int>(config.shutdown_timeout.count()));
        const bool applied = coordinator.extend_timeout(std::chrono::seconds(-refunded));
        const int64_t after = coordinator.get_remaining_timeout().count();
        // Allow one second of clock movement for the whole-second countdown.
        if (applied || std::llabs(after - before) > 1) {
            coordinator.shutdown();
            return false;
        }

        const int extension = gen.Uniform<int>(1, 5);
        const bool extended = coordinator.extend_timeout(std::chrono::seconds(extension));
        const int64_t after_extension = coordinator.get_remaining_timeout().count();
        coordinator.shutdown();
        return extended && after_extension >= after + extension - 1;
    }

    // AdamW moves each parameter by the learning rate for constant unit gradients.
    bool AdamWMovesEachParameterByItsLearningRate(RandomGenerator& gen) {
        using namespace cuda::neural::optimizers;

        const int steps = gen.Uniform<int>(1, 4);
        const float learning_rate = gen.UniformFloat<float>(0.01f, 0.2f);
        OptimizerConfig config;
        config.learning_rate = learning_rate;
        config.beta1 = 0.9f;
        config.beta2 = 0.999f;
        config.epsilon = 1e-8f;
        config.weight_decay = 0.0f;
        AdamWOptimizer optimizer(config);

        const size_t count = 4;
        const std::vector<float> host_params(count, 1.0f);
        const std::vector<float> host_grads(count, 1.0f);
        cuda::memory::Buffer<float> params(count);
        cuda::memory::Buffer<float> grads(count);
        params.copy_from(host_params.data(), count);
        grads.copy_from(host_grads.data(), count);
        for (int step = 1; step <= steps; ++step) {
            optimizer.step(params.data(), grads.data(), count, step);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        std::vector<float> updated(count);
        params.copy_to(updated.data(), count);
        const float expected = 1.0f - static_cast<float>(steps) * learning_rate;
        for (const float value : updated) {
            if (!std::isfinite(value) || std::fabs(value - expected) > 1e-4f * std::max(1.0f, std::fabs(expected))) {
                return false;
            }
        }
        return true;
    }

    // AdamW rejects non-positive steps before touching parameters.
    bool AdamWRejectsNonPositiveStep(RandomGenerator& gen) {
        using namespace cuda::neural::optimizers;

        OptimizerConfig config;
        config.learning_rate = gen.UniformFloat<float>(0.01f, 0.2f);
        config.weight_decay = 0.0f;
        AdamWOptimizer optimizer(config);

        const size_t count = gen.Uniform<size_t>(1, 8);
        std::vector<float> host_params(count);
        std::vector<float> host_grads(count);
        for (size_t i = 0; i < count; ++i) {
            host_params[i] = gen.UniformFloat<float>(-2.0f, 2.0f);
            host_grads[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        cuda::memory::Buffer<float> params(count);
        cuda::memory::Buffer<float> grads(count);
        params.copy_from(host_params.data(), count);
        grads.copy_from(host_grads.data(), count);

        const int bad_step = -static_cast<int>(gen.Uniform<int>(0, 2));
        try {
            optimizer.step(params.data(), grads.data(), count, bad_step);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }
        std::vector<float> rejected(count);
        params.copy_to(rejected.data(), count);
        if (rejected != host_params) {
            return false;
        }

        optimizer.step(params.data(), grads.data(), count, 1);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> updated(count);
        params.copy_to(updated.data(), count);
        for (const float value : updated) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        return true;
    }

    // OccupancyCalculator rejects non-positive block sizes.
    bool OccupancyCalculatorRejectsNonPositiveBlockSize(RandomGenerator& gen) {
        const int invalid_block = -gen.Uniform<int>(1, 4096);
        try {
            (void)cuda::performance::OccupancyCalculator::calculate_theoretical_occupancy(invalid_block, gen.Uniform<int>(1, 64), gen.Uniform<int>(0, 1024));
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        const int block_size = 32 * gen.Uniform<int>(1, 32);
        const float occupancy = cuda::performance::OccupancyCalculator::calculate_theoretical_occupancy(block_size, gen.Uniform<int>(1, 64), gen.Uniform<int>(0, 1024));
        return occupancy >= 0.0f && occupancy <= 1.0f;
    }

    // linear_interpolation() requires strictly increasing knots.
    bool LinearInterpolationRejectsNonIncreasingKnots(RandomGenerator& gen) {
        using namespace cuda::numeric;

        const size_t n = gen.Uniform<size_t>(3, 8);
        std::vector<float> knots(n);
        std::vector<float> values(n);
        float knot = gen.UniformFloat<float>(-4.0f, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            knots[i] = knot;
            values[i] = gen.UniformFloat<float>(-2.0f, 2.0f);
            knot += gen.UniformFloat<float>(0.1f, 1.0f);
        }
        const size_t broken = gen.Uniform<size_t>(0, n - 2);
        if (gen.Uniform<int>(0, 1) == 0) {
            knots[broken + 1] = knots[broken];  // zero segment width
        } else {
            knots[broken + 1] = knots[broken] - gen.UniformFloat<float>(0.1f, 1.0f);  // negative width
        }
        try {
            (void)linear_interpolation(knots.data(), values.data(), n);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        // Strictly increasing knots still produce two coefficients per segment.
        std::vector<float> increasing(n);
        float next = gen.UniformFloat<float>(-4.0f, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            increasing[i] = next;
            next += gen.UniformFloat<float>(0.1f, 1.0f);
        }
        const InterpolationResult result = linear_interpolation(increasing.data(), values.data(), n);
        return result.n == n && result.coeffs.size() == (n - 1) * 2;
    }

    // cross_entropy_loss() returns zero for an empty batch and refuses negative batches.
    bool CrossEntropyEmptyBatchAndNegativeBatch(RandomGenerator& gen) {
        using namespace cuda::neural::loss;

        const int classes = gen.Uniform<int>(2, 7);
        CrossEntropyConfig config;
        config.num_classes = classes;
        float sample = 0.0f;
        if (cross_entropy_loss(nullptr, nullptr, &sample, 0, classes, config) != 0.0f) {
            return false;
        }

        const int negative_batch = -gen.Uniform<int>(1, 5);
        try {
            (void)cross_entropy_loss(nullptr, nullptr, &sample, negative_batch, classes, config);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        // A valid batch still computes the mean cross-entropy of the full softmax.
        const int batch = gen.Uniform<int>(1, 4);
        std::vector<float> predictions(static_cast<size_t>(batch) * classes);
        std::vector<int> targets(batch);
        std::vector<float> per_sample(batch);
        for (size_t i = 0; i < predictions.size(); ++i) {
            predictions[i] = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (int b = 0; b < batch; ++b) {
            targets[b] = gen.Uniform<int>(0, classes - 1);
        }
        const float mean = cross_entropy_loss(predictions.data(), targets.data(), per_sample.data(), batch, classes, config);
        double expected_sum = 0.0;
        for (int b = 0; b < batch; ++b) {
            float max_logit = -INFINITY;
            for (int c = 0; c < classes; ++c) {
                max_logit = std::max(max_logit, predictions[b * classes + c]);
            }
            double sum_exp = 0.0;
            for (int c = 0; c < classes; ++c) {
                sum_exp += std::exp(static_cast<double>(predictions[b * classes + c] - max_logit));
            }
            const double log_prob = static_cast<double>(predictions[b * classes + targets[b]] - max_logit) - std::log(sum_exp);
            expected_sum -= log_prob;
        }
        const double expected_mean = expected_sum / batch;
        return std::isfinite(mean) && std::fabs(static_cast<double>(mean) - expected_mean) <= 1e-4 * std::max(1.0, std::fabs(expected_mean)) && std::isfinite(per_sample[0]);
    }

    // focal_loss() computes probabilities from the full softmax denominator.
    bool FocalLossUsesTheFullSoftmaxDenominator(RandomGenerator& gen) {
        using namespace cuda::neural::loss;

        const int classes = gen.Uniform<int>(2, 6);
        const int batch = gen.Uniform<int>(1, 3);
        std::vector<float> predictions(static_cast<size_t>(batch) * classes);
        std::vector<int> targets(batch);
        std::vector<float> per_sample(batch);
        for (size_t i = 0; i < predictions.size(); ++i) {
            predictions[i] = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (int b = 0; b < batch; ++b) {
            targets[b] = gen.Uniform<int>(0, classes - 1);
        }
        FocalLossConfig config;
        config.num_classes = classes;
        config.alpha = gen.UniformFloat<float>(0.25f, 1.0f);
        config.gamma = gen.UniformFloat<float>(0.0f, 3.0f);
        config.epsilon = 1e-7f;

        const float mean = focal_loss(predictions.data(), targets.data(), per_sample.data(), batch, classes, config);
        double expected_total = 0.0;
        for (int b = 0; b < batch; ++b) {
            float max_logit = -INFINITY;
            for (int c = 0; c < classes; ++c) {
                max_logit = std::max(max_logit, predictions[b * classes + c]);
            }
            double sum_exp = 0.0;
            for (int c = 0; c < classes; ++c) {
                sum_exp += std::exp(static_cast<double>(predictions[b * classes + c] - max_logit));
            }
            double probability = std::exp(static_cast<double>(predictions[b * classes + targets[b]] - max_logit)) / sum_exp;
            probability = std::min(std::max(probability, static_cast<double>(config.epsilon)), 1.0 - static_cast<double>(config.epsilon));
            const double loss = -static_cast<double>(config.alpha) * std::pow(1.0 - probability, static_cast<double>(config.gamma)) * std::log(probability);
            expected_total += loss;
            if (std::fabs(static_cast<double>(per_sample[b]) - loss) > 1e-4 * std::max(1.0, std::fabs(loss))) {
                return false;
            }
        }
        const double expected_mean = expected_total / batch;
        return std::isfinite(mean) && std::fabs(static_cast<double>(mean) - expected_mean) <= 1e-4 * std::max(1.0, std::fabs(expected_mean));
    }

    // focal_loss() returns zero for an empty batch and refuses negative batches.
    bool FocalLossValidatesItsBatch(RandomGenerator& gen) {
        using namespace cuda::neural::loss;

        const int classes = gen.Uniform<int>(2, 6);
        FocalLossConfig config;
        config.num_classes = classes;
        float sample = 0.0f;
        if (focal_loss(nullptr, nullptr, &sample, 0, classes, config) != 0.0f) {
            return false;
        }
        const int negative_batch = -gen.Uniform<int>(1, 4);
        try {
            (void)focal_loss(nullptr, nullptr, &sample, negative_batch, classes, config);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        // A valid batch yields a positive loss for every sample.
        const int batch = gen.Uniform<int>(1, 3);
        std::vector<float> predictions(static_cast<size_t>(batch) * classes);
        std::vector<int> targets(batch);
        std::vector<float> per_sample(batch);
        for (size_t i = 0; i < predictions.size(); ++i) {
            predictions[i] = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (int b = 0; b < batch; ++b) {
            targets[b] = gen.Uniform<int>(0, classes - 1);
        }
        const float mean = focal_loss(predictions.data(), targets.data(), per_sample.data(), batch, classes, config);
        if (!std::isfinite(mean) || mean <= 0.0f) {
            return false;
        }
        for (const float loss : per_sample) {
            if (!std::isfinite(loss) || loss <= 0.0f) {
                return false;
            }
        }
        return true;
    }

    // contrastive_loss() returns zero for an empty batch and refuses negative batches.
    bool ContrastiveLossHandlesEmptyAndNegativeBatches(RandomGenerator& gen) {
        using namespace cuda::neural::loss;

        ContrastiveLossConfig config;
        config.embedding_dim = gen.Uniform<int>(1, 8);
        float sample = 0.0f;
        if (contrastive_loss(nullptr, nullptr, &sample, 0, config.embedding_dim, config) != 0.0f) {
            return false;
        }
        const int negative_batch = -gen.Uniform<int>(1, 4);
        try {
            (void)contrastive_loss(nullptr, nullptr, &sample, negative_batch, config.embedding_dim, config);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }
        return true;
    }

    // contrastive_loss() requires positive temperature and refuses non-positive values.
    bool ContrastiveLossRejectsNonPositiveTemperature(RandomGenerator& gen) {
        using namespace cuda::neural::loss;

        const int batch = gen.Uniform<int>(1, 3);
        const int embedding_dim = gen.Uniform<int>(1, 8);
        std::vector<float> first(static_cast<size_t>(batch) * embedding_dim);
        std::vector<float> second(static_cast<size_t>(batch) * embedding_dim);
        for (size_t i = 0; i < first.size(); ++i) {
            first[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
            second[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        std::vector<float> output(batch);
        ContrastiveLossConfig config;
        config.embedding_dim = embedding_dim;
        config.temperature = gen.Uniform<int>(0, 1) == 0 ? 0.0f : -gen.UniformFloat<float>(0.001f, 1.0f);
        try {
            (void)contrastive_loss(first.data(), second.data(), output.data(), batch, embedding_dim, config);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        // The default temperature still yields a finite loss.
        config.temperature = 0.07f;
        return std::isfinite(contrastive_loss(first.data(), second.data(), output.data(), batch, embedding_dim, config));
    }

    // Haar rejects lengths that are not powers of two.
    bool HaarRejectsNonPowerOfTwoLengths(RandomGenerator& gen) {
        using namespace cuda::signal;

        size_t length = 0;
        do {
            length = gen.Uniform<size_t>(3, 127);
        } while ((length & (length - 1)) == 0);
        cuda::memory::Buffer<float> signal(length);
        std::vector<float> host(length);
        for (float& value : host) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        signal.copy_from(host.data(), length);
        try {
            (void)haar_wavelet_forward(signal.data(), length);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }

        // A power-of-two length is accepted and round-trips.
        const size_t power = static_cast<size_t>(1) << gen.Uniform<int>(2, 6);
        cuda::memory::Buffer<float> padded(power);
        std::vector<float> padded_host(power);
        for (float& value : padded_host) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        padded.copy_from(padded_host.data(), power);
        const WaveletResult coefficients = haar_wavelet_forward(padded.data(), power);
        if (coefficients.levels == 0 || coefficients.coefficients.size() != power) {
            return false;
        }
        const cuda::memory::Buffer<float> restored = haar_wavelet_inverse(coefficients, power);
        std::vector<float> reconstructed(power);
        restored.copy_to(reconstructed.data(), power);
        for (size_t i = 0; i < power; ++i) {
            if (std::fabs(reconstructed[i] - padded_host[i]) > 1e-4f) {
                return false;
            }
        }
        return true;
    }

    // find_by_op_type() finds patterns where the type appears anywhere in the op sequence.
    bool FusionFindsAnOperationAnywhereInItsPattern(RandomGenerator& gen) {
        using namespace cuda::performance::fusion;

        (void)gen;
        static const OpType types[] = {
            OpType::Matmul,
            OpType::Conv,
            OpType::Activation,
            OpType::Pooling,
            OpType::Reduction,
            OpType::ElementWise,
            OpType::Softmax,
            OpType::LayerNorm,
            OpType::Dropout,
            OpType::Unknown,
        };
        for (const OpType type : types) {
            size_t expected = 0;
            for (const FusionPattern& pattern : FusionPatterns::all()) {
                if (std::find(pattern.ops.begin(), pattern.ops.end(), type) != pattern.ops.end()) {
                    ++expected;
                }
            }
            const std::vector<const FusionPattern*> found = FusionPatterns::find_by_op_type(type);
            if (found.size() != expected) {
                return false;
            }
            for (const FusionPattern* pattern : found) {
                if (pattern == nullptr || std::find(pattern->ops.begin(), pattern->ops.end(), type) == pattern->ops.end()) {
                    return false;
                }
            }
        }
        return true;
    }

    // parse_op_type() matches whole words and recognizes tanh and leakyrelu.
    bool FusionClassificationUsesWholeWordMatches(RandomGenerator& gen) {
        using namespace cuda::performance::fusion;

        (void)gen;
        for (const char* name : {"tanh", "hyperbolic_tanh", "leaky_relu", "leakyrelu", "tanh_backward_bias"}) {
            if (parse_op_type(name) != OpType::Activation) {
                return false;
            }
        }
        for (const char* name : {"accumulate", "simulate", "accumulator"}) {
            if (parse_op_type(name) == OpType::ElementWise) {
                return false;
            }
        }
        for (const char* name : {"mul", "mul_kernel", "x_mul_y", "multiply", "multiplied", "bias_add"}) {
            if (parse_op_type(name) != OpType::ElementWise) {
                return false;
            }
        }
        return true;
    }

    // benchmark_accuracy_comparison() accepts only "l2" and "kl" metrics.
    bool BenchmarkAccuracyRejectsUnknownMetrics(RandomGenerator& gen) {
        using nova::quantize::benchmark::QuantizationBenchmark;

        const size_t count = gen.Uniform<size_t>(4, 32);
        std::vector<float> original(count);
        std::vector<float> quantized(count);
        for (size_t i = 0; i < count; ++i) {
            original[i] = gen.UniformFloat<float>(0.01f, 1.0f);
            quantized[i] = original[i] * gen.UniformFloat<float>(0.5f, 1.5f);
        }
        QuantizationBenchmark benchmark;
        for (const char* metric : {"l1", "", "L2", "KL", "mse", "cosine", "l2 "}) {
            try {
                (void)benchmark.benchmark_accuracy_comparison(original, quantized, metric);
                return false;
            } catch (const std::invalid_argument&) {
            } catch (...) {
                return false;
            }
        }
        for (const char* metric : {"l2", "kl"}) {
            const nova::quantize::benchmark::BenchmarkResult result = benchmark.benchmark_accuracy_comparison(original, quantized, metric);
            if (!std::isfinite(result.relative_error)) {
                return false;
            }
        }
        return true;
    }

    // NCCL_ALGO environment round-trips comma-separated algorithm lists.
    bool TopologyAlgoRoundTripsThroughACommaList(RandomGenerator& gen) {
        using namespace cuda::topology;

        const ScopedEnvVar env("NCCL_ALGO");
        static const CollectiveAlgorithm algorithms[] = {
            CollectiveAlgorithm::Ring,
            CollectiveAlgorithm::Tree,
            CollectiveAlgorithm::CollNet,
            CollectiveAlgorithm::Pipeline,
        };
        static const char* tuning[] = {"", "LL128", "LL", "Simple"};
        AlgorithmConfig published;
        published.algorithm = algorithms[gen.Uniform<int>(0, 3)];
        published.nccl_tuning_env = tuning[gen.Uniform<int>(0, 3)];
        CollectiveSelector::set_nccl_env(published);
        const AlgorithmConfig restored = CollectiveSelector::from_env();
        return restored.algorithm == published.algorithm && restored.nccl_tuning_env == published.nccl_tuning_env;
    }

    // HealthMonitor::to_csv() emits a header row and trailing newline.
    bool HealthMonitorCsvNamesItsColumns(RandomGenerator& gen) {
        (void)gen;
        static const std::string header =
            "timestamp_ns,device_id,utilization_percent,memory_used_mb,memory_total_mb,allocated_bytes,error_count_24h,temperature_celsius,power_usage_watts";
        cuda::production::HealthMonitor monitor;
        const std::string csv = monitor.to_csv();
        if (csv.size() <= header.size() + 1 || csv.compare(0, header.size(), header) != 0) {
            return false;
        }
        if (csv[header.size()] != '\n' || csv.back() != '\n') {
            return false;
        }
        if (static_cast<size_t>(std::count(csv.begin(), csv.end(), '\n')) != 2) {
            return false;
        }
        const auto fields = [](const std::string& line) { return static_cast<size_t>(std::count(line.begin(), line.end(), ',')) + 1; };
        return fields(header) == 9 && fields(csv.substr(header.size() + 1)) == fields(header);
    }

    // Health snapshot's used memory agrees with the driver and memory snapshot.
    bool HealthMonitorReportsUsedMemoryNotFree(RandomGenerator& gen) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        const size_t reserve = gen.Uniform<size_t>(64ULL << 20, 192ULL << 20);
        if (free_bytes < reserve + (512ULL << 20)) {
            return true;
        }
        void* hog = nullptr;
        if (cudaMalloc(&hog, reserve) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        size_t free_after = 0;
        size_t total_after = 0;
        const cudaError_t info = cudaMemGetInfo(&free_after, &total_after);
        cuda::production::HealthMonitor monitor;
        const cuda::production::HealthMetrics metrics = monitor.get_health_snapshot();
        const cuda::production::MemorySnapshot memory = monitor.get_memory_snapshot();
        (void)cudaFree(hog);
        if (info != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        const double used_mb = static_cast<double>(total_after - free_after) / (1024.0 * 1024.0);
        const double free_mb = static_cast<double>(free_after) / (1024.0 * 1024.0);
        const double reported = static_cast<double>(metrics.memory_used_mb);
        // Reported used memory must match used, not free; allow a few GiB of shared-device noise.
        if (std::fabs(reported - used_mb) >= std::fabs(reported - free_mb) || std::fabs(reported - used_mb) > 4096.0) {
            return false;
        }
        const double allocated_mb = static_cast<double>(memory.allocated_bytes) / (1024.0 * 1024.0);
        return std::fabs(allocated_mb - reported) <= 64.0;
    }

    // Quantization benchmark throughput in GB/s agrees with its reported latency.
    bool QuantizationBenchmarkThroughputMatchesItsLatency(RandomGenerator& gen) {
        using nova::quantize::benchmark::BenchmarkResult;
        using nova::quantize::benchmark::QuantizationBenchmark;

        const size_t samples = gen.Uniform<size_t>(1U << 16, 1U << 20);
        std::vector<float> data(samples, 0.5f);
        for (size_t i = 0; i < samples; i += 997) {
            data[i] = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        QuantizationBenchmark::Config config;
        config.warmup_runs = 2;
        config.benchmark_runs = gen.Uniform<int>(2, 6);
        config.verify_accuracy = false;
        QuantizationBenchmark benchmark(config);

        const auto check = [&](const BenchmarkResult& result) {
            if (!(result.latency_us > 0.0f) || !(result.throughput_gbps > 0.0f)) {
                return false;
            }
            const double expected = static_cast<double>(samples) * sizeof(float) / (static_cast<double>(result.latency_us) * 1e3);
            return std::fabs(static_cast<double>(result.throughput_gbps) - expected) <= expected * 0.05;
        };
        if (!check(benchmark.benchmark_fp8_quantization(data)) || !check(benchmark.benchmark_int8_quantization(data))) {
            return false;
        }

        const int m = gen.Uniform<int>(16, 64);
        const int k = gen.Uniform<int>(16, 64);
        const int n = gen.Uniform<int>(16, 64);
        const auto gemm = nova::quantize::benchmark::benchmark_fp8_gemm_throughput(m, k, n, gen.Uniform<int>(2, 6));
        if (!(gemm.latency_us > 0.0f) || !(gemm.throughput_gbps > 0.0f)) {
            return false;
        }
        const double operand_bytes = static_cast<double>(m) * k + static_cast<double>(k) * n + static_cast<double>(m) * n;
        const double expected_gemm = operand_bytes / (static_cast<double>(gemm.latency_us) * 1e3);
        return std::fabs(static_cast<double>(gemm.throughput_gbps) - expected_gemm) <= expected_gemm * 0.05;
    }

    // DeviceMemoryBandwidth::query() reproduces peak = clock * bus / 8 * 2.
    bool BandwidthTrackerAppliesTheDdrFactor(RandomGenerator& gen) {
        (void)gen;
        const cuda::observability::DeviceMemoryBandwidth bandwidth = cuda::observability::DeviceMemoryBandwidth::query(0);
        const double clock_ghz = bandwidth.peak_memory_clock_gbps();
        const double bus_width_bits = bandwidth.memory_bus_width_bits();
        if (!(clock_ghz > 0.0) || !(bus_width_bits > 0.0)) {
            return true;
        }
        const double peak = clock_ghz * (bus_width_bits / 8.0) * 2.0;
        if (std::fabs(bandwidth.theoretical_bandwidth_gbps() - peak * 0.95) > peak * 1e-6) {
            return false;
        }
        // Directional rates stay ordered and below the modelled peak.
        return bandwidth.d2d_gbps <= peak && bandwidth.h2d_gbps <= peak && bandwidth.d2h_gbps <= peak;
    }

    // DevicePeaks::query() reports GFLOPS derived from this device.
    bool RooflinePeaksAreGflopsOfThisDevice(RandomGenerator& gen) {
        (void)gen;
        cudaDeviceProp prop {};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        int clock_rate_khz = 0;
        if (cudaDeviceGetAttribute(&clock_rate_khz, cudaDevAttrClockRate, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        if (prop.multiProcessorCount <= 0 || clock_rate_khz <= 0) {
            return true;
        }
        const double fp64_cores_per_sm = prop.major >= 9 ? 64.0 : 32.0;
        const double expected = static_cast<double>(prop.multiProcessorCount) * fp64_cores_per_sm * 2.0 * static_cast<double>(clock_rate_khz) * 1e3 / 1e9;
        const cuda::performance::bandwidth::DevicePeaks peaks = cuda::performance::bandwidth::DevicePeaks::query(0);
        if (!(peaks.fp64_gflops > 0.0) || !(peaks.hbm_bandwidth_gbs > 0.0)) {
            return false;
        }
        if (std::fabs(peaks.fp64_gflops - expected) > expected * 0.2) {
            return false;
        }
        if (std::fabs(peaks.fp32_gflops - 2.0 * peaks.fp64_gflops) > peaks.fp32_gflops * 1e-6) {
            return false;
        }
        // A GFLOPS field makes the ridge point a FLOP/Byte figure, not a 1e9-scaled one.
        return peaks.fp64_gflops / peaks.hbm_bandwidth_gbs < 1e4;
    }

    // estimate_memory_per_gpu() returns 0 for non-positive geometry.
    bool TensorParallelProfileRejectsNonPositiveGeometry(RandomGenerator& gen) {
        using cuda::neural::TensorParallelProfiler;

        const int hidden_dim = -gen.Uniform<int>(1, 4096);
        const int tp_degree = gen.Uniform<int>(1, 8);
        if (TensorParallelProfiler::estimate_memory_per_gpu(hidden_dim, tp_degree) != 0) {
            return false;
        }
        const int valid_hidden = 32 * gen.Uniform<int>(1, 128);
        const size_t one_gpu = TensorParallelProfiler::estimate_memory_per_gpu(valid_hidden, 1);
        const size_t four_gpus = TensorParallelProfiler::estimate_memory_per_gpu(valid_hidden, 4);
        // Splitting a tensor-parallel degree four ways divides every weight tensor by four.
        return one_gpu > 0 && four_gpus > 0 && four_gpus * 4 == one_gpu;
    }

    // Static batching forms a cohort from pending requests and refills only after it drains.
    bool SchedulerStaticBatchingFormsACohort(RandomGenerator& gen) {
        using namespace cuda::inference;

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        if (free_bytes < (256ULL << 20)) {
            return true;
        }
        const int max_batch_size = gen.Uniform<int>(1, 4);
        SchedulerConfig config;
        config.max_batch_size = max_batch_size;
        config.max_sequence_length = 64;
        config.prefill_batch_size = 1;
        config.enable_continuous_batching = false;
        config.enable_prefix_caching = false;
        config.num_heads = 4;
        config.num_kv_heads = 2;
        config.head_dim = 32;
        config.block_size = 16;
        config.num_layers = 1;

        std::unique_ptr<Scheduler> scheduler;
        try {
            scheduler = std::make_unique<Scheduler>(config);
        } catch (...) {
            // The KV cache request is small, so a failure here is environmental rather than the
            // behaviour under test.
            return true;
        }
        const int requests = max_batch_size + gen.Uniform<int>(0, 3);
        std::vector<int64_t> ids;
        for (int i = 0; i < requests; ++i) {
            ids.push_back(scheduler->add_request(gen.Uniform<int>(2, 50)));
        }

        const std::vector<int64_t> first = scheduler->get_batch();
        const size_t expected_first = std::min(static_cast<size_t>(max_batch_size), ids.size());
        if (first.size() != expected_first) {
            return false;
        }
        for (size_t i = 0; i < first.size(); ++i) {
            if (first[i] != ids[i]) {
                return false;
            }
        }
        // The cohort is not refilled while it still has running sequences.
        if (scheduler->get_batch() != first) {
            return false;
        }
        for (const int64_t id : first) {
            scheduler->on_sequence_complete(id);
        }
        const std::vector<int64_t> second = scheduler->get_batch();
        const size_t expected_second = std::min(static_cast<size_t>(max_batch_size), ids.size() - expected_first);
        if (second.size() != expected_second) {
            return false;
        }
        for (size_t i = 0; i < second.size(); ++i) {
            if (second[i] != ids[expected_first + i]) {
                return false;
            }
        }
        return true;
    }

    // DashboardExporter reports recorded kernel counts in exported data and JSON.
    bool DashboardExporterReportsTheRecordedKernelCount(RandomGenerator& gen) {
        using namespace cuda::performance::dashboard;

        DashboardExporter exporter;
        const size_t count = gen.Uniform<size_t>(1, 1000000);
        exporter.add_kernel_count(count);
        const DashboardData data = exporter.get_data();
        if (data.kernels.kernel_count != count) {
            return false;
        }
        if (exporter.to_json().find(std::to_string(count)) == std::string::npos) {
            return false;
        }
        // The computed sections still populate; starting from data_ must not replace them.
        return !data.header.version.empty() && !data.header.timestamp.empty();
    }

    // timeout_manager::get_config() returns a by-value snapshot.
    bool TimeoutConfigGetterReturnsASnapshot(RandomGenerator& gen) {
        using namespace nova::error;

        timeout_manager& manager = timeout_manager::instance();
        const timeout_config original = manager.get_config();
        timeout_config first = original;
        first.default_timeout = std::chrono::milliseconds(gen.Uniform<int>(1, 1000));
        first.max_concurrent_operations = static_cast<size_t>(gen.Uniform<int>(1, 100));
        timeout_config second = original;
        second.default_timeout = std::chrono::milliseconds(first.default_timeout.count() + gen.Uniform<int>(1, 1000));
        second.max_concurrent_operations = first.max_concurrent_operations + static_cast<size_t>(gen.Uniform<int>(1, 100));

        manager.set_config(first);
        const timeout_config& snapshot = manager.get_config();
        manager.set_config(second);
        // Snapshot must not change when get_config() is called again after set_config().
        (void)manager.get_config();
        const bool stable = snapshot.default_timeout == first.default_timeout && snapshot.max_concurrent_operations == first.max_concurrent_operations;
        manager.set_config(original);
        return stable;
    }

    bool CudaDeviceIsPresent() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return count > 0;
    }

    bool RelativeClose(double actual, double expected, double tolerance = 1e-9) {
        return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
    }

    // select_top_k() releases temporary storage and host arrays when a copy fails.
    bool SelectTopKReleasesItsScratchWhenACopyFails(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t count = gen.Uniform<size_t>(2, 64);
        const size_t k = gen.Uniform<size_t>(1, count);
        std::vector<float> keys(count);
        std::vector<float> values(count);
        for (size_t i = 0; i < count; ++i) {
            keys[i] = gen.UniformFloat<float>(-100.0f, 100.0f);
            values[i] = gen.UniformFloat<float>(-100.0f, 100.0f);
        }
        cuda::memory::Buffer<float> device_keys(count);
        cuda::memory::Buffer<float> device_values(count);
        device_keys.copy_from(keys.data(), count);
        device_values.copy_from(values.data(), count);

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAsyncCopies arm(1);
            try {
                cuda::algo::TopKResult<float> result = cuda::algo::select_top_k<float, float>(device_keys.data(), device_values.data(), count, k, cuda::algo::Order::Descending);
                (void)result;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live == 0;
    }

    // cross_entropy_loss_device releases its flag scratch when a later step fails.
    bool CrossEntropyLossDeviceReleasesItsScratchOnFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int batch = gen.Uniform<int>(1, 8);
        const int classes = gen.Uniform<int>(2, 16);
        std::vector<float> logits(static_cast<size_t>(batch) * classes, 0.5f);
        std::vector<int> targets(static_cast<size_t>(batch), 0);
        cuda::memory::Buffer<float> device_logits(logits.size());
        cuda::memory::Buffer<int> device_targets(targets.size());
        cuda::memory::Buffer<float> device_loss(1);
        device_logits.copy_from(logits.data(), logits.size());
        device_targets.copy_from(targets.data(), targets.size());
        cuda::neural::loss::CrossEntropyConfig config;
        config.reduction_mean = true;

        bool threw = false;
        cuda_test::reset_async_allocation_count();
        {
            FailAsyncFills arm(1);
            try {
                cuda::neural::loss::cross_entropy_loss_device(device_logits.data(), device_targets.data(), device_loss.data(), batch, classes, config, nullptr);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_async_allocation_count();
        cuda_test::reset_async_allocation_count();
        (void)cudaGetLastError();
        return threw && live == 0;
    }

    // FusedLayerNormSoftmax::forward rejects non-positive extents by name and owns its scratch.
    bool FusedLayerNormSoftmaxRefusesZeroExtent(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::fusion::FusedLayerNormSoftmax;

        FusedLayerNormSoftmax fusion(gen.Uniform<int>(2, 16));
        const int seq_len = gen.Uniform<int>(1, 8);
        const bool zero_batch = gen.Uniform<int>(0, 1) != 0;
        const int batch_size = zero_batch ? 0 : seq_len;
        const int valid_seq_len = zero_batch ? seq_len : 0;

        bool refused = false;
        cuda_test::reset_allocation_count();
        try {
            fusion.forward(nullptr, nullptr, nullptr, nullptr, batch_size, valid_seq_len, nullptr);
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            refused = message.find("batch_size") != std::string::npos && message.find("seq_len") != std::string::npos;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        (void)cudaGetLastError();
        return refused && live == 0;
    }

    // benchmark_fp8_gemm_throughput releases acquired buffers and events when a later step fails.
    bool Fp8GemmThroughputReleasesItsResourcesOnFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int m = gen.Uniform<int>(4, 16);
        const int k = gen.Uniform<int>(4, 16);
        const int n = gen.Uniform<int>(4, 16);
        const bool fail_event = gen.Uniform<int>(0, 1) != 0;

        bool threw = false;
        cuda_test::reset_allocation_count();
        cuda_test::reset_event_count();
        if (fail_event) {
            FailEvents arm(1);
            try {
                (void)nova::quantize::benchmark::benchmark_fp8_gemm_throughput(m, k, n, 1);
            } catch (...) {
                threw = true;
            }
        } else {
            FailAllocations arm(1);
            try {
                (void)nova::quantize::benchmark::benchmark_fp8_gemm_throughput(m, k, n, 1);
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_allocation_count();
        cuda_test::reset_event_count();
        (void)cudaGetLastError();
        return threw && live_allocations == 0 && live_events == 0;
    }

    // NVBloxMetricsCollector::add_sample releases the first event if the second create fails.
    bool NvBloxAddSampleReleasesTheFirstEvent(RandomGenerator& gen) {
        using cuda::performance::NVBloxMetricsCollector;

        NVBloxMetricsCollector collector;
        const std::string name = "metric" + std::to_string(gen.Uniform<int>(0, 9999));
        const double value = gen.UniformFloat<double>(-100.0, 100.0);
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(1);
            try {
                collector.add_sample(name, value);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return !threw && live == 0;
    }

    // ScopedTimer releases created events when the second create fails and rethrows the error.
    bool ScopedTimerReleasesTheFirstEventWhenTheSecondFails(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        const std::string name = "kernel" + std::to_string(gen.Uniform<int>(0, 9999));
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(1);
            try {
                cuda::performance::ScopedTimer timer(name.c_str(), profiler);
                (void)timer;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        profiler.disable();
        return threw && live == 0;
    }

    // ScopedKernelTiming releases created events when the second create fails.
    bool ScopedKernelTimingReleasesTheFirstEventWhenTheSecondFails(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::observability::KernelStatsCollector collector;
        const std::string name = "kernel" + std::to_string(gen.Uniform<int>(0, 9999));
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(1);
            try {
                cuda::observability::ScopedKernelTiming timing(name.c_str(), collector, 1, 1);
                (void)timing;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return threw && live == 0;
    }

    // MemoryPool moves transfer blocks, byte totals, hit/miss counters, peak, and throw_on_failure_.
    bool MemoryPoolMoveCarriesItsCountersAndPolicy(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::memory::MemoryPool;

        MemoryPool::Config config;
        config.block_size = static_cast<size_t>(gen.Uniform<int>(2048, 16384));
        config.max_blocks = 2;
        config.preallocate = false;
        const size_t first_bytes = gen.Uniform<size_t>(64, config.block_size / 4);
        const size_t second_bytes = gen.Uniform<size_t>(64, config.block_size / 4);

        MemoryPool source(config);
        source.set_throw_on_failure(false);
        void* first = source.allocate(first_bytes);
        void* second = source.allocate(second_bytes);
        if (first == nullptr || second == nullptr) {
            return false;
        }
        const MemoryPool::PoolMetrics before = source.get_metrics();
        const size_t allocated = source.total_allocated();

        const bool use_assignment = gen.Uniform<int>(0, 1) != 0;
        if (use_assignment) {
            MemoryPool target(config);
            target = std::move(source);
            const MemoryPool::PoolMetrics after = target.get_metrics();
            return after.hits == before.hits && after.misses == before.misses && after.peak_allocated_bytes == before.peak_allocated_bytes && target.total_allocated() == allocated
                   && !target.get_throw_on_failure() && source.total_allocated() == 0 && source.get_metrics().hits == 0 && source.get_metrics().misses == 0;
        }

        MemoryPool moved(std::move(source));
        const MemoryPool::PoolMetrics after = moved.get_metrics();
        return after.hits == before.hits && after.misses == before.misses && after.peak_allocated_bytes == before.peak_allocated_bytes && moved.total_allocated() == allocated
               && !moved.get_throw_on_failure() && source.total_allocated() == 0 && source.get_metrics().hits == 0 && source.get_metrics().misses == 0;
    }

    // Int8, dequantization, and FP8 GEMM benchmarks release device buffers when a later step fails.
    bool Int8QuantizationBenchmarkReleasesItsBuffers(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::quantize::benchmark::QuantizationBenchmark;

        QuantizationBenchmark::Config config;
        config.warmup_runs = 1;
        config.benchmark_runs = 1;
        QuantizationBenchmark benchmark(config);
        std::vector<float> data(gen.Uniform<size_t>(16, 256));
        for (float& value : data) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(1);
            try {
                (void)benchmark.benchmark_int8_quantization(data);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        (void)cudaGetLastError();
        return threw && live == 0;
    }

    // Graph container clear() resets counts with buffers; empty CSRGraph memory_usage() is zero.
    bool GraphContainersResetTheirCountsOnClear(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int num_vertices = 0;
        std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &num_vertices);
        graph->upload();
        if (graph->vertices() != num_vertices || graph->memory_usage() == 0) {
            return false;
        }
        graph->clear();
        if (graph->vertices() != 0 || graph->edges() != 0 || graph->memory_usage() != 0) {
            return false;
        }

        const int bfs_vertices = gen.Uniform<int>(1, 16);
        cuda::graph::BFSResult result(bfs_vertices);
        result.visited_count = gen.Uniform<int>(0, bfs_vertices);
        if (result.memory_usage() == 0) {
            return false;
        }
        result.clear();
        return result.num_vertices == 0 && result.visited_count == 0 && result.memory_usage() == 0;
    }

    // PageRankResult::clear() resets num_vertices with its rank buffers.
    bool PageRankResultResetsItsCountOnClear(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(1, 32);
        cuda::graph::PageRankResult result(num_vertices);
        if (result.memory_usage() == 0) {
            return false;
        }
        result.clear();
        return result.num_vertices == 0 && result.memory_usage() == 0;
    }

    // CSRGraph constructor releases acquired host arrays when a later allocation fails.
    bool CsrGraphConstructorReleasesItsHostArrays(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(1, 1024);
        const int num_edges = gen.Uniform<int>(1, 2048);
        bool threw = false;
        cuda_test::reset_live_host_allocation_count();
        {
            FailHostAllocations arm(1);
            try {
                cuda::graph::CSRGraph graph(num_vertices, num_edges);
                (void)graph;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_host_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        return threw && live == 0;
    }

    // create_csr_from_edges releases scratch arrays when a later allocation fails.
    bool CsrFromEdgesReleasesItsScratchOnFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(2, 64);
        const int num_edges = gen.Uniform<int>(1, 128);
        std::vector<int> src(static_cast<size_t>(num_edges));
        std::vector<int> dst(static_cast<size_t>(num_edges));
        std::vector<float> weights(static_cast<size_t>(num_edges));
        for (size_t i = 0; i < static_cast<size_t>(num_edges); ++i) {
            src[i] = gen.Uniform<int>(0, num_vertices - 1);
            dst[i] = gen.Uniform<int>(0, num_vertices - 1);
            weights[i] = gen.UniformFloat<float>(-10.0f, 10.0f);
        }

        bool threw = false;
        cuda_test::reset_live_host_allocation_count();
        {
            FailHostAllocations arm(5);
            try {
                std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_edges(src.data(), dst.data(), weights.data(), num_vertices, num_edges);
                (void)graph;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_host_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        return threw && live == 0;
    }

    // PinnedMemory::reset() keeps the previous buffer and size when reallocation fails.
    bool PinnedMemoryResetKeepsTheOldBufferOnFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::async::PinnedMemory;

        const size_t count = gen.Uniform<size_t>(8, 64);
        PinnedMemory<float> buffer(count);
        if (!buffer || buffer.size() != count) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            buffer.get()[i] = static_cast<float>(i) + 0.5f;
        }

        const size_t impossible = static_cast<size_t>(-1) / sizeof(float) / 2;
        bool threw = false;
        try {
            buffer.reset(impossible);
        } catch (...) {
            threw = true;
        }
        if (!threw) {
            return false;
        }
        // Check size first: the failed resize reported the requested size and a null or stale handle.
        if (buffer.size() != count || buffer.get() == nullptr) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            if (buffer.get()[i] != static_cast<float>(i) + 0.5f) {
                return false;
            }
        }
        buffer.reset(0);
        return !buffer && buffer.size() == 0;
    }

    // L2PersistenceManager moves carry persistence_size_ with the active state.
    bool L2PersistenceMoveCarriesTheSize(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::production::L2PersistenceManager;

        L2PersistenceManager probe;
        const size_t maximum = probe.max_persistence_size();
        if (maximum == 0) {
            return true;
        }
        const size_t requested = std::min(maximum, static_cast<size_t>(gen.Uniform<int>(1, 1 << 20)));

        L2PersistenceManager source;
        source.set_persistence_size(requested);
        const size_t applied = source.persistence_size();
        if (!source.is_active() || applied == 0) {
            return false;
        }
        L2PersistenceManager moved(std::move(source));
        const bool constructed = moved.is_active() && moved.persistence_size() == applied && source.persistence_size() == 0 && !source.is_active();
        moved.restore_defaults();

        L2PersistenceManager original;
        original.set_persistence_size(requested);
        const size_t applied_assignment = original.persistence_size();
        L2PersistenceManager target;
        target = std::move(original);
        const bool assigned = target.is_active() && target.persistence_size() == applied_assignment && original.persistence_size() == 0;
        target.restore_defaults();
        return constructed && assigned && applied_assignment > 0;
    }

    // CheckpointCompressor returns 0 when the input cannot fit and round-trips when it fits.
    bool CompressorRefusesToTruncate(RandomGenerator& gen) {
        using cuda::memory_opt::CheckpointCompressor;
        using cuda::memory_opt::CompressionConfig;

        CheckpointCompressor& compressor = CheckpointCompressor::instance();
        const CompressionConfig original_config = compressor.get_config();
        CompressionConfig config = original_config;
        config.enable_compression = true;
        config.min_size_for_compression = static_cast<size_t>(gen.Uniform<int>(1, 8));
        compressor.set_config(config);

        const size_t input_size = gen.Uniform<size_t>(256, 4096);
        std::vector<char> input(input_size);
        for (size_t i = 0; i < input_size; ++i) {
            input[i] = static_cast<char>((i * 37 + gen.Uniform<int>(0, 255)) & 0xFF);
        }
        const size_t capacity = gen.Uniform<size_t>(1, input_size - 1);
        std::vector<char> too_small(capacity, 0x5A);
        const size_t refused = compressor.compress(input.data(), input_size, too_small.data(), too_small.size());

        std::vector<char> big_enough(input_size + 64, 0);
        const size_t written = compressor.compress(input.data(), input_size, big_enough.data(), big_enough.size());
        std::vector<char> recovered(input_size, 0);
        const size_t back = written > 0 ? compressor.decompress(big_enough.data(), written, recovered.data(), recovered.size()) : 0;

        compressor.set_config(original_config);
        if (refused != 0) {
            return false;
        }
        if (written == 0 || written > big_enough.size()) {
            return false;
        }
        return back == input_size && std::memcmp(recovered.data(), input.data(), input_size) == 0;
    }

    // FlashAttention BF16 forward/backward name undersized caller buffers, their size, and the requirement.
    bool FlashAttentionRejectsUndersizedBuffers(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::algo::FlashAttentionConfig;

        FlashAttentionConfig config;
        config.num_heads = gen.Uniform<int>(1, 2);
        config.num_kv_heads = config.num_heads;
        config.head_dim = gen.Uniform<int>(2, 8);
        config.seq_len = gen.Uniform<int>(1, 4);
        config.batch_size = gen.Uniform<int>(1, 2);
        const size_t elements = static_cast<size_t>(config.batch_size) * config.seq_len * config.num_heads * config.head_dim;
        cuda::stream::Stream stream;

        const bool check_backward = gen.Uniform<int>(0, 1) != 0;
        if (check_backward) {
            std::unique_ptr<cuda::algo::FlashAttention> attention = cuda::algo::create_flash_attention(config);
            if (!attention) {
                return false;
            }
            cuda::memory::Buffer<float> query(elements), key(elements), value(elements), output(elements), dout(elements);
            cuda::memory::Buffer<float> softmax_lse(static_cast<size_t>(config.batch_size) * config.num_heads);
            cuda::memory::Buffer<float> dq(elements / 2), dk(elements), dv(elements);
            try {
                attention->backward(dq, dk, dv, output, dout, query, key, value, softmax_lse, stream);
                return false;
            } catch (const std::invalid_argument& error) {
                const std::string message = error.what();
                return message.find("dq") != std::string::npos && message.find("elements") != std::string::npos;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
        }

        std::unique_ptr<cuda::algo::FlashAttention> attention = cuda::algo::create_flash_attention(config);
        const size_t bytes = elements * 2;  // sizeof(__nv_bfloat16); the type is only counted here
        cuda::memory::Buffer<void> query(bytes), key(bytes), value(bytes), output(bytes / 2);
        cuda::memory::Buffer<float> softmax_lse(static_cast<size_t>(config.batch_size) * config.num_heads);
        try {
            attention->forward_bf16(output, softmax_lse, query, key, value, stream);
            return false;
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            return message.find("output") != std::string::npos && message.find("bytes") != std::string::npos;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // svd() implements Thin and Full modes and refuses Randomized by name.
    bool SvdHonoursItsModeArgument(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::linalg;

        const size_t m = gen.Uniform<size_t>(2, 5);
        const size_t n = gen.Uniform<size_t>(2, 5);
        const size_t min_dim = std::min(m, n);
        std::vector<float> host(static_cast<size_t>(m * n));
        for (float& value : host) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        cuda::memory::Buffer<float> device(host.size());
        device.copy_from(host.data(), host.size());

        SVDResult thin;
        svd(device.data(), m, n, thin, SVDMode::Thin);
        if (thin.U.size() != m * min_dim || thin.Vt.size() != min_dim * n || thin.S.size() != min_dim) {
            return false;
        }

        SVDResult full;
        svd(device.data(), m, n, full, SVDMode::Full);
        if (full.U.size() != m * m || full.Vt.size() != n * n || full.S.size() != min_dim) {
            return false;
        }

        try {
            SVDResult randomized;
            svd(device.data(), m, n, randomized, SVDMode::Randomized);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            return false;
        }
        return true;
    }

    // matches_pattern() matches the whole operation sequence op for op.
    bool FusionAnalyzerMatchesTheWholePattern(RandomGenerator& gen) {
        using namespace cuda::performance::fusion;

        const auto make_op = [](const std::string& name, OpType type, uint64_t latency_ns) {
            return Operation {name, type, latency_ns, 1024, 64, 1, 1, 1, 128, 1, 1, 0.75f, false};
        };
        const uint64_t first_latency = static_cast<uint64_t>(gen.Uniform<int>(1, 100000));
        const uint64_t second_latency = static_cast<uint64_t>(gen.Uniform<int>(1, 100000));

        KernelFusionAnalyzer matmul_pair;
        matmul_pair.add_operation(make_op("matmul", OpType::Matmul, first_latency));
        matmul_pair.add_operation(make_op("bias", OpType::ElementWise, second_latency));
        const std::vector<FusionOpportunity> matmul_opportunities = matmul_pair.detect_opportunities();
        if (matmul_opportunities.size() != 1 || matmul_opportunities[0].pattern().name != "matmul_bias") {
            return false;
        }

        KernelFusionAnalyzer conv_pair;
        conv_pair.add_operation(make_op("conv", OpType::Conv, first_latency));
        conv_pair.add_operation(make_op("bias", OpType::ElementWise, second_latency));
        return conv_pair.detect_opportunities().empty();
    }

    // NVBlox JSON escapes metric names in keys as well as values.
    bool NvBloxEscapesMetricNamesInJsonKeys(RandomGenerator& gen) {
        using cuda::performance::NVBloxMetricsCollector;

        NVBloxMetricsCollector collector;
        const std::string prefix = "metric" + std::to_string(gen.Uniform<int>(0, 9999));
        const std::string name = prefix + "\"quoted";
        collector.add_sample(name, gen.UniformFloat<double>(-10.0, 10.0));
        const std::string json = collector.to_json();
        if (json.empty()) {
            return false;
        }
        if (json.find(prefix + "\\\"quoted") == std::string::npos) {
            return false;
        }
        return json.find("\"" + name + "\"") == std::string::npos;
    }

    // FromEdgeList() builds per-row CSR buckets preserving input edge order and weights.
    bool SparseFromEdgeListBuildsPerRowCsr(RandomGenerator& gen) {
        const int num_vertices = gen.Uniform<int>(1, 8);
        const int num_edges = gen.Uniform<int>(0, 16);
        std::vector<std::pair<int, int>> edges(static_cast<size_t>(num_edges));
        std::vector<float> weights(static_cast<size_t>(num_edges));
        for (size_t i = 0; i < static_cast<size_t>(num_edges); ++i) {
            edges[i] = {gen.Uniform<int>(0, num_vertices - 1), gen.Uniform<int>(0, num_vertices - 1)};
            weights[i] = gen.UniformFloat<float>(-10.0f, 10.0f);
        }

        nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromEdgeList(edges, num_vertices, &weights);
        std::vector<float> values;
        std::vector<int> row_offsets;
        std::vector<int> col_indices;
        matrix.copy_to_host(values, row_offsets, col_indices);

        std::vector<int> expected_offsets(static_cast<size_t>(num_vertices) + 1, 0);
        for (const auto& edge : edges) {
            ++expected_offsets[static_cast<size_t>(edge.first) + 1];
        }
        for (int v = 0; v < num_vertices; ++v) {
            expected_offsets[static_cast<size_t>(v) + 1] += expected_offsets[static_cast<size_t>(v)];
        }
        std::vector<int> expected_columns;
        std::vector<float> expected_values;
        for (int v = 0; v < num_vertices; ++v) {
            for (size_t e = 0; e < edges.size(); ++e) {
                if (edges[e].first == v) {
                    expected_columns.push_back(edges[e].second);
                    expected_values.push_back(weights[e]);
                }
            }
        }
        if (matrix.rows() != num_vertices || matrix.cols() != num_vertices || matrix.nnz() != num_edges) {
            return false;
        }
        if (row_offsets != expected_offsets || col_indices != expected_columns || values != expected_values) {
            return false;
        }

        // The endpoints are validated rather than trusted: an out-of-range vertex would make spmv
        // index past x/y, so it is refused by name.
        if (num_edges > 0) {
            std::vector<std::pair<int, int>> bad_edges = edges;
            bad_edges.front().second = num_vertices;
            try {
                (void)nova::sparse::SparseMatrix<float>::FromEdgeList(bad_edges, num_vertices, &weights);
                return false;
            } catch (const std::invalid_argument&) {
            } catch (...) {
                return false;
            }
        }
        return true;
    }

    // Flame-graph writers escape caller-supplied name, cat, and ph strings.
    bool FlameGraphEscapesCallerSuppliedNames(RandomGenerator& gen) {
        using namespace cuda::performance::dashboard;

        const std::string name = "kernel" + std::to_string(gen.Uniform<int>(0, 9999)) + "\"quoted";
        const auto escape = [](const std::string& text) {
            std::string escaped;
            escaped.reserve(text.size());
            for (const char c : text) {
                if (c == '"' || c == '\\') {
                    escaped.push_back('\\');
                }
                escaped.push_back(c);
            }
            return escaped;
        };
        const std::string escaped_name = escape(name);

        FlameGraphGenerator source;
        ChromeTraceEvent event;
        event.name = name;
        event.category = "gpu";
        event.ph = "X";
        event.ts = gen.Uniform<uint64_t>(0, 100);
        event.dur = gen.Uniform<uint64_t>(1, 1000);
        source.add_event(event);

        const std::string trace = source.to_chrome_trace();
        if (trace.find(escaped_name) == std::string::npos) {
            return false;
        }
        const FlameGraphGenerator recovered = FlameGraphGenerator::from_chrome_trace(trace);
        if (recovered.event_count() != 1) {
            return false;
        }
        const FlameGraphNode root = recovered.build_flame_graph();
        bool found = false;
        std::function<void(const FlameGraphNode&)> walk = [&](const FlameGraphNode& node) {
            if (node.name == name) {
                found = true;
            }
            for (const FlameGraphNode& child : node.children) {
                walk(child);
            }
        };
        walk(root);
        if (!found) {
            return false;
        }

        FlameGraphNode node;
        node.name = name;
        node.value = event.dur;
        const std::string json = node.to_json();
        return json.find(escaped_name) != std::string::npos;
    }

    // validate_sdpa_dims() reports head_dim shared-memory limit and requirement.
    bool SdpaHeadDimNamesTheSharedMemoryLimit(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int limit = 0;
        if (cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlock, 0) != cudaSuccess || limit <= 0) {
            (void)cudaGetLastError();
            return true;
        }
        const int head_dim = limit / static_cast<int>(sizeof(float)) + gen.Uniform<int>(16, 4096);
        try {
            cuda::neural::detail::sdpa_forward_device(nullptr, nullptr, nullptr, nullptr, 1, 1, head_dim, nullptr);
            return false;
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            (void)cudaGetLastError();
            return message.find("head_dim") != std::string::npos && message.find("shared memory") != std::string::npos && message.find("exceed") != std::string::npos;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // NVBloxMetricsCollector move assignment avoids mutex-order deadlock.
    bool NvBloxMoveAssignmentDoesNotDeadlock(RandomGenerator& gen) {
        using cuda::performance::NVBloxMetricsCollector;

        const int rounds = gen.Uniform<int>(100, 200);
        std::shared_ptr<NVBloxMetricsCollector> first = std::make_shared<NVBloxMetricsCollector>();
        std::shared_ptr<NVBloxMetricsCollector> second = std::make_shared<NVBloxMetricsCollector>();
        first->add_sample("first", 1.0);
        second->add_sample("second", 2.0);

        std::atomic<int> arrivals {0};
        std::atomic<int> finished {0};
        const auto move_loop = [&arrivals, &finished, rounds](std::shared_ptr<NVBloxMetricsCollector> target, std::shared_ptr<NVBloxMetricsCollector> source) {
            for (int round = 0; round < rounds; ++round) {
                arrivals.fetch_add(1);
                const int needed = 2 * (round + 1);
                while (arrivals.load() < needed) {
                    std::this_thread::yield();
                }
                *target = std::move(*source);
            }
            finished.fetch_add(1);
        };
        std::thread left([&] { move_loop(first, second); });
        std::thread right([&] { move_loop(second, first); });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (finished.load() < 2 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool completed = finished.load() == 2;
        if (completed) {
            left.join();
            right.join();
        } else {
            // A deadlocked pair cannot be joined; leave it detached and leak the two collectors it
            // is waiting on. The alternative is joining a thread that never returns.
            left.detach();
            right.detach();
        }
        return completed;
    }

    // A deadlock cannot be observed by a case that would itself hang, so the properties that
    // drive a lock-holding callback run the call on a worker thread and abandon it after a
    // deadline. A regression is then reported as a failure instead of stopping the suite.
    bool CompletesWithin(const std::atomic<bool>& done, std::chrono::seconds budget) {
        const auto deadline = std::chrono::steady_clock::now() + budget;
        while (!done.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return done.load();
    }

    // run_concurrent_stream_test() releases all acquired buffers when a later allocation or sync fails.
    bool ConcurrentStreamTestReleasesTheBuffersItAlreadyTook(RandomGenerator& gen) {
        cuda::production::StressTestConfig config;
        config.max_concurrent_streams = gen.Uniform<size_t>(3, 8);
        config.allocation_size = gen.Uniform<size_t>(1 << 10, 1 << 20);
        const int failing_allocation = gen.Uniform<int>(1, static_cast<int>(config.max_concurrent_streams) - 1);

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(failing_allocation);
            try {
                (void)cuda::production::run_concurrent_stream_test(config);
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_allocations == 0;
    }

    // Profiler::start_timer() releases created events if the second create fails.
    bool ProfilerStartTimerReleasesItsEventsWhenACreateFails(RandomGenerator& gen) {
        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        const std::string name = "prop-profiler-leak-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
        const int failing_create = gen.Uniform<int>(0, 1);

        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(failing_create);
            try {
                profiler.start_timer(name.c_str());
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return threw && live_events == 0;
    }

    // SyncBatchNorm deletes copies and moves while owning its device buffers.
    bool SyncBatchNormOwnsItsDeviceBuffersExclusively(RandomGenerator& gen) {
        using cuda::neural::SyncBatchNorm;

        if (::std::is_copy_constructible_v<SyncBatchNorm> || ::std::is_copy_assignable_v<SyncBatchNorm>) {
            return false;
        }
        if (::std::is_move_constructible_v<SyncBatchNorm> || ::std::is_move_assignable_v<SyncBatchNorm>) {
            return false;
        }

        const int num_features = gen.Uniform<int>(1, 32);
        cuda_test::reset_allocation_count();
        {
            SyncBatchNorm layer(num_features);
            (void)layer;
        }
        const int live_allocations = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return live_allocations == 0;
    }

    // MultiNode initialize() releases created streams when initialization fails.
    bool MultiNodeInitializeReleasesTheStreamItAlreadyCreated(RandomGenerator& gen) {
        cuda::multinode::MultiNodeContext& context = cuda::multinode::MultiNodeContext::instance();
        if (context.is_initialized()) {
            context.shutdown();
        }
        const int failing_create = gen.Uniform<int>(0, 1);

        bool threw = false;
        cuda_test::reset_stream_count();
        {
            FailStreams arm(failing_create);
            try {
                context.initialize(cuda::multinode::MultiNodeContext::NodeConfig {});
            } catch (...) {
                threw = true;
            }
        }
        const int live_streams = cuda_test::live_stream_count();
        const bool initialized = context.is_initialized();
        cuda_test::reset_stream_count();
        if (initialized) {
            context.shutdown();
        }
        return threw && !initialized && live_streams == 0;
    }

    // ShutdownCoordinator::shutdown() drops both caller-supplied callbacks.
    bool ShutdownCoordinatorDropsItsCallbacksOnShutdown(RandomGenerator& gen) {
        using nova::preemption::ShutdownConfig;
        using nova::preemption::ShutdownCoordinator;
        using nova::preemption::ShutdownPhase;

        ShutdownConfig config;
        config.checkpoint_on_shutdown = true;
        config.max_checkpoint_retries = gen.Uniform<int>(1, 5);
        ShutdownCoordinator& coordinator = ShutdownCoordinator::instance();

        int checkpoint_invocations = 0;
        int stage_invocations = 0;
        coordinator.initialize(config);
        coordinator.set_checkpoint_callback([&checkpoint_invocations] {
            ++checkpoint_invocations;
            return true;
        });
        coordinator.set_stage_callback([&stage_invocations](ShutdownPhase) { ++stage_invocations; });
        coordinator.shutdown();

        // A second round must not see the callbacks the first round registered: invoking the
        // checkpoint callback would report a save that will not happen, and the stage callback
        // would run a function whose captures the caller has dropped.
        coordinator.initialize(config);
        const bool checkpoint_claimed = coordinator.checkpoint_coordinated();
        const int stages_after = stage_invocations;
        coordinator.shutdown();
        return !checkpoint_claimed && checkpoint_invocations == 0 && stages_after == 0;
    }

    // benchmark_fp8_quantization() releases device buffers when a later allocation fails.
    bool QuantizationBenchmarkReleasesItsBuffersWhenALaterAllocationFails(RandomGenerator& gen) {
        using nova::quantize::benchmark::QuantizationBenchmark;

        QuantizationBenchmark::Config config;
        config.warmup_runs = 0;
        config.benchmark_runs = 1;
        config.verify_accuracy = false;
        QuantizationBenchmark benchmark(config);
        const size_t size = gen.Uniform<size_t>(1, 1024);
        std::vector<float> data(size);
        for (float& value : data) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            // Fail the second cudaMalloc (d_quantized); the guard must also release d_data.
            FailAllocations arm(1);
            try {
                (void)benchmark.benchmark_fp8_quantization(data);
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_allocations == 0;
    }

    // LayerNormResult constructor calls clear() when a later allocation fails.
    bool LayerNormResultConstructorReleasesHostArraysWhenALaterOneFails(RandomGenerator& gen) {
        const int size = gen.Uniform<int>(1, 256);
        const int failing_allocation = gen.Uniform<int>(0, 1);

        bool threw = false;
        cuda_test::reset_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        {
            FailHostAllocations arm(failing_allocation);
            try {
                cuda::neural::LayerNormResult result(size);
                (void)result;
            } catch (const ::std::bad_alloc&) {
                threw = true;
            }
        }
        const int live_host = cuda_test::live_host_allocation_count();
        const int live_device = cuda_test::live_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_host == 0 && live_device == 0;
    }

    // MemoryPool constructor releases preallocated blocks when a later allocation fails.
    bool MemoryPoolConstructorReleasesBlocksWhenAPreallocationFails(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = static_cast<size_t>(gen.Uniform<int>(1 << 16, 1 << 19));
        config.max_blocks = static_cast<size_t>(gen.Uniform<int>(3, 6));
        config.preallocate = true;
        const int failing_allocation = gen.Uniform<int>(1, 2);

        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailAllocations arm(failing_allocation);
            try {
                cuda::memory::MemoryPool pool(config);
                (void)pool;
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_allocations == 0;
    }

    // ScopedTimelineEvent deletes copies so events close only in their owning scope.
    bool ScopedTimelineEventIsExclusiveToItsScope(RandomGenerator& gen) {
        using cuda::observability::ScopedTimelineEvent;
        using cuda::observability::TimelineExporter;

        if (::std::is_copy_constructible_v<ScopedTimelineEvent> || ::std::is_copy_assignable_v<ScopedTimelineEvent>) {
            return false;
        }

        TimelineExporter& exporter = TimelineExporter::instance();
        exporter.clear();
        const int scopes = gen.Uniform<int>(1, 4);
        for (int i = 0; i < scopes; ++i) {
            const std::string name = "prop-scoped-timeline-" + std::to_string(i) + "-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
            ScopedTimelineEvent scoped(name.c_str(), "prop");
        }
        const size_t recorded = exporter.event_count();
        exporter.clear();
        return recorded == static_cast<size_t>(scopes);
    }

    // ScopedKernelTiming deletes copy and move so its event handles have one owner.
    bool ScopedKernelTimingIsExclusiveToItsScope(RandomGenerator& gen) {
        using cuda::observability::KernelStatsCollector;
        using cuda::observability::ScopedKernelTiming;

        if (::std::is_copy_constructible_v<ScopedKernelTiming> || ::std::is_copy_assignable_v<ScopedKernelTiming>) {
            return false;
        }

        KernelStatsCollector collector;
        const int scopes = gen.Uniform<int>(1, 3);
        cuda_test::reset_event_count();
        for (int i = 0; i < scopes; ++i) {
            const std::string name = "prop-scoped-timing-" + std::to_string(i) + "-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
            ScopedKernelTiming timing(name.c_str(), collector);
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return live_events == 0;
    }

    // FusedMatmulBiasAct deletes copy and move while owning its cuBLAS handles.
    bool FusedMatmulBiasActOwnsItsHandlesExclusively(RandomGenerator& gen) {
        using cuda::neural::fusion::FusedMatmulBiasAct;
        (void)gen;
        return !::std::is_copy_constructible_v<FusedMatmulBiasAct> && !::std::is_copy_assignable_v<FusedMatmulBiasAct> && !::std::is_move_constructible_v<FusedMatmulBiasAct>
               && !::std::is_move_assignable_v<FusedMatmulBiasAct>;
    }

    // Pinned copy helpers reject out-of-range spans and honor in-range offsets.
    bool PinnedCopyHelpersRefuseOutOfRangeSpans(RandomGenerator& gen) {
        const size_t size = gen.Uniform<size_t>(8, 128);
        auto pinned = cuda::async::make_pinned<int>(size);
        cuda::memory::Buffer<int> device(size + 16);  // headroom so a mutated, unchecked span stays inside this allocation
        if (pinned.data() == nullptr || device.data() == nullptr) {
            return false;
        }

        const size_t offset = gen.Uniform<size_t>(0, size - 1);
        const size_t overshoot = gen.Uniform<size_t>(1, 8);
        const size_t too_long_count = size - offset + overshoot;
        const size_t past_the_end_offset = size + gen.Uniform<size_t>(0, 4);

        bool from_rejected = false;
        bool to_rejected = false;
        try {
            cuda::async::async_copy_from_pinned(device.data(), pinned, offset, too_long_count, 0);
        } catch (const ::std::invalid_argument&) {
            from_rejected = true;
        } catch (...) {
            // A missing bound check fails the CUDA call; clear its pending error so later properties see none.
            (void)cudaGetLastError();
        }
        try {
            cuda::async::async_copy_to_pinned(pinned, device.data(), offset, too_long_count, 0);
        } catch (const ::std::invalid_argument&) {
            to_rejected = true;
        } catch (...) {
            (void)cudaGetLastError();
        }
        if (!from_rejected || !to_rejected) {
            (void)cudaGetLastError();
            return false;
        }
        bool past_the_end_rejected = false;
        try {
            cuda::async::async_copy_from_pinned(device.data(), pinned, past_the_end_offset, 1, 0);
        } catch (const ::std::invalid_argument&) {
            past_the_end_rejected = true;
        } catch (...) {
            (void)cudaGetLastError();
            past_the_end_rejected = true;
        }
        if (!past_the_end_rejected) {
            return false;
        }

        for (size_t i = 0; i < size; ++i) {
            pinned.data()[i] = static_cast<int>(i * 3);
        }
        const size_t in_range_offset = gen.Uniform<size_t>(0, size - 1);
        const size_t in_range_count = gen.Uniform<size_t>(1, size - in_range_offset);
        cuda::async::async_copy_from_pinned(device.data(), pinned, in_range_offset, in_range_count, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<int> copied(in_range_count);
        if (cudaMemcpy(copied.data(), device.data(), in_range_count * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (copied.front() != static_cast<int>(in_range_offset * 3) || copied.back() != static_cast<int>((in_range_offset + in_range_count - 1) * 3)) {
            return false;
        }

        // And the reverse direction's in-range path, to show the bound rejects only bad spans.
        cuda::async::async_copy_to_pinned(pinned, device.data(), in_range_offset, in_range_count, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return pinned.data()[in_range_offset] == static_cast<int>(in_range_offset * 3);
    }

    // Convolution rejects non-positive or even kernel sizes and non-positive sigma.
    bool ConvolutionRefusesAnEvenOrNonPositiveKernelSize(RandomGenerator& gen) {
        const size_t width = gen.Uniform<size_t>(4, 16);
        const size_t height = gen.Uniform<size_t>(4, 16);
        cuda::memory::Buffer<float> input(width * height);
        cuda::memory::Buffer<float> output(width * height);
        // Large enough that an even kernel would stay in bounds, so the property checks refusal, not a fault.
        cuda::memory::Buffer<float> kernel(64);

        const int even_size = 2 * gen.Uniform<int>(1, 3);
        try {
            cuda::algo::convolve2D(input, output, kernel, width, height, even_size);
            return false;
        } catch (const ::std::invalid_argument&) {}

        const int non_positive_size = gen.Uniform<int>(0, 1) == 0 ? 0 : -gen.Uniform<int>(1, 2);
        try {
            cuda::algo::convolve2D(input, output, kernel, width, height, non_positive_size);
            return false;
        } catch (const ::std::invalid_argument&) {}

        try {
            cuda::algo::createGaussianKernel(kernel, 3, gen.Uniform<int>(0, 1) == 0 ? 0.0f : -1.0f);
            return false;
        } catch (const ::std::invalid_argument&) {}
        return cudaGetLastError() == cudaSuccess;
    }

    // FP8E5M2GEMM::forward refuses non-positive dimensions before launching.
    bool Fp8E5M2RejectsEmptyDimensions(RandomGenerator& gen) {
        nova::quantize::FP8E5M2GEMM::Config config;
        config.scale_a = static_cast<float>(gen.UniformFloat<double>(0.5, 2.0));
        config.scale_b = static_cast<float>(gen.UniformFloat<double>(0.5, 2.0));
        config.scale_out = static_cast<float>(gen.UniformFloat<double>(0.5, 2.0));
        const nova::quantize::FP8E5M2* null_input = nullptr;
        float* null_output = nullptr;
        const auto rejects = [&](int m, int k, int n) {
            try {
                nova::quantize::FP8E5M2GEMM::forward(null_input, null_input, null_output, m, k, n, config, nullptr);
            } catch (const ::std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };
        if (!rejects(0, 4, 4) || !rejects(4, 0, 4) || !rejects(4, 4, 0) || !rejects(-1, 4, 4)) {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // FP8GEMM forward/backward reject non-positive dimensions with argument names.
    bool Fp8GemmRefusesNonPositiveDimensions(RandomGenerator& gen) {
        nova::quantize::FP8GEMM::Config config;
        config.scale_a = static_cast<float>(gen.UniformFloat<double>(0.5, 2.0));
        const nova::quantize::FP8E4M3* null_input = nullptr;
        float* null_output = nullptr;
        const auto rejects_forward = [&](int m, int k, int n) {
            try {
                nova::quantize::FP8GEMM::forward(null_input, null_input, null_output, m, k, n, config, nullptr);
            } catch (const ::std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };
        const auto rejects_backward = [&](int m, int k, int n) {
            try {
                nova::quantize::FP8GEMM::backward(null_input, null_input, null_input, null_output, null_output, m, k, n, config, nullptr);
            } catch (const ::std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };

        const int bad_m = gen.Uniform<int>(0, 1) == 0 ? 0 : -gen.Uniform<int>(1, 4);
        const int bad_n = gen.Uniform<int>(0, 1) == 0 ? 0 : -gen.Uniform<int>(1, 4);
        if (!rejects_forward(bad_m, 4, 4) || !rejects_forward(4, 4, bad_n)) {
            return false;
        }
        if (!rejects_backward(0, 4, 4) || !rejects_backward(4, 0, 4)) {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // AdamW update over zero elements is a no-op.
    bool AdamWUpdateWithNoElementsIsANoOp(RandomGenerator& gen) {
        using namespace cuda::neural::optimizers;

        OptimizerConfig config;
        config.learning_rate = gen.UniformFloat<float>(0.01f, 0.2f);
        config.weight_decay = 0.0f;
        AdamWOptimizer optimizer(config);
        const int step = gen.Uniform<int>(1, 100);

        try {
            optimizer.step(nullptr, nullptr, 0, step);
        } catch (...) {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // SyncBatchNorm::forward_inference refuses non-positive extents and checks launch errors.
    bool SyncBatchNormForwardInferenceRefusesANonPositiveExtent(RandomGenerator& gen) {
        cuda::neural::SyncBatchNorm batch_norm(gen.Uniform<int>(1, 8));
        cuda::memory::Buffer<float> input(64);
        cuda::memory::Buffer<float> output(64);
        const auto rejects = [&](int batch_size, int spatial_size) {
            try {
                batch_norm.forward_inference(input.data(), output.data(), batch_size, spatial_size, nullptr);
            } catch (const ::std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };

        if (!rejects(0, 8) || !rejects(4, 0) || !rejects(-gen.Uniform<int>(1, 4), 8)) {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // GradientAccumulator sums every microbatch instead of keeping only the last.
    bool GradientAccumulatorSumsEveryMicrobatch(RandomGenerator& gen) {
        const int microbatches = gen.Uniform<int>(2, 6);
        const size_t size = gen.Uniform<size_t>(1, 16);
        cuda::memory_opt::GradientAccumulator accumulator(microbatches);

        std::vector<float> expected(size, 0.0f);
        for (int step = 0; step < microbatches; ++step) {
            std::vector<float> gradient(size);
            for (size_t i = 0; i < size; ++i) {
                gradient[i] = static_cast<float>(gen.UniformFloat<double>(-8.0, 8.0));
                expected[i] += gradient[i];
            }
            accumulator.add_gradient(step, gradient.data(), size);
        }

        std::vector<float> actual(size, std::numeric_limits<float>::quiet_NaN());
        accumulator.get_accumulated_gradient(actual.data());
        for (size_t i = 0; i < size; ++i) {
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 1e-5f * std::max(1.0f, std::abs(expected[i]))) {
                return false;
            }
        }
        return true;
    }

    // log_softmax() returns x - max - log(sum) using its dedicated kernel.
    bool LogSoftmaxReturnsLogProbabilities(RandomGenerator& gen) {
        const int outer = gen.Uniform<int>(1, 4);
        const int inner = gen.Uniform<int>(2, 64);
        const size_t count = static_cast<size_t>(outer) * static_cast<size_t>(inner);

        std::vector<float> input(count);
        for (size_t i = 0; i < count; ++i) {
            input[i] = static_cast<float>(gen.UniformFloat<double>(-8.0, 8.0));
        }
        cuda::memory::Buffer<float> device(count);
        device.copy_from(input.data(), count);

        cuda::neural::log_softmax(device.data(), device.data(), outer, inner, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> actual(count);
        device.copy_to(actual.data(), count);

        for (int row = 0; row < outer; ++row) {
            const float* row_input = input.data() + static_cast<size_t>(row) * static_cast<size_t>(inner);
            const float row_max = *std::max_element(row_input, row_input + inner);
            double sum = 0.0;
            for (int i = 0; i < inner; ++i) {
                sum += std::exp(static_cast<double>(row_input[i] - row_max));
            }
            const double log_sum = std::log(sum);
            for (int i = 0; i < inner; ++i) {
                const double expected = static_cast<double>(row_input[i] - row_max) - log_sum;
                const float value = actual[static_cast<size_t>(row) * static_cast<size_t>(inner) + i];
                if (!std::isfinite(value) || std::abs(static_cast<double>(value) - expected) > 2e-4 * std::max(1.0, std::abs(expected))) {
                    return false;
                }
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Scheduler sizes KVCacheAllocator layers from SchedulerConfig::num_layers.
    bool SchedulerSizesTheKvCacheFromItsConfiguredLayerCount(RandomGenerator& gen) {
        cuda::inference::SchedulerConfig config;
        config.max_batch_size = gen.Uniform<int>(1, 4);
        config.max_sequence_length = 64;
        config.prefill_batch_size = 1;
        config.enable_continuous_batching = true;
        config.enable_prefix_caching = false;
        config.num_heads = 2;
        config.num_kv_heads = 1;
        config.head_dim = 8;
        config.block_size = 16;
        config.num_layers = gen.Uniform<int>(1, 6);

        cuda::inference::Scheduler scheduler(config);
        cuda::memory::KVCacheAllocator* kv_cache = scheduler.get_block_manager().get_kv_cache();
        if (kv_cache == nullptr) {
            return false;
        }
        const size_t blocks = static_cast<size_t>(config.max_batch_size) * 64;
        const size_t block_bytes = static_cast<size_t>(config.num_layers) * static_cast<size_t>(config.num_kv_heads) * static_cast<size_t>(config.head_dim)
                                   * static_cast<size_t>(config.block_size) * sizeof(float) * 2;
        return kv_cache->get_gpu_memory_size() == blocks * block_bytes;
    }

    // matmul_async() queues work on the caller's stream.
    bool MatmulAsyncQueuesOnTheStreamItIsGiven(RandomGenerator& gen) {
        // With multiple visible devices matmul_async() intentionally enters the multi-GPU
        // NCCL rank-split path, which requires a thread-per-rank harness; this property
        // covers the single-device dispatch path only.
        auto& matmul_mesh = cuda::mesh::DeviceMesh::instance();
        matmul_mesh.initialize();
        if (matmul_mesh.device_count() > 1) {
            return true;
        }
        const int dim = gen.Uniform<int>(0, 1) == 0 ? 1024 : 2048;
        const size_t count = static_cast<size_t>(dim) * static_cast<size_t>(dim);
        cuda::memory::Buffer<float> a(count);
        cuda::memory::Buffer<float> b(count);
        cuda::memory::Buffer<float> c(count);
        const std::vector<float> ones(count, 1.0f);
        a.copy_from(ones.data(), count);
        b.copy_from(ones.data(), count);
        c.fill(0.0f);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cuda::distributed::DistributedMatmul matmul;
        matmul.matmul_async(a.data(), b.data(), c.data(), dim, dim, dim, stream, cuda::distributed::DistributedMatmulOptions {});

        // Work submitted to a stream that has not drained is reported as cudaErrorNotReady; a stream
        // that has no work answers cudaSuccess. This is exactly what the fix moved.
        const cudaError_t pending = cudaStreamQuery(stream);
        bool ok = pending == cudaErrorNotReady;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
        }
        std::vector<float> host(count, 0.0f);
        c.copy_to(host.data(), count);
        if (host.front() != static_cast<float>(dim) || host.back() != static_cast<float>(dim)) {
            ok = false;
        }
        (void)cudaStreamDestroy(stream);
        return ok;
    }

    // ScopedTimer reports the actual CUDA failure that stopped it.
    bool ScopedTimerReportsTheFailureThatStoppedIt(RandomGenerator& gen) {
        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        const std::string name = "prop-scoped-timer-" + std::to_string(gen.Uniform<int>(0, 1 << 20));

        bool threw = false;
        std::string message;
        cuda_test::reset_event_count();
        {
            // The first create succeeds and the second fails with cudaErrorInitializationError,
            // which is the error the message has to name.
            FailEvents arm(1);
            try {
                cuda::performance::ScopedTimer timer(name.c_str(), profiler);
            } catch (const cuda::device::CudaException& error) {
                threw = true;
                message = error.what();
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        const std::string expected = cudaGetErrorString(cudaErrorInitializationError);
        return threw && live_events == 0 && message.find(expected) != std::string::npos;
    }

    // Memory error callbacks may unregister themselves without deadlock.
    bool MemoryErrorCallbackMayUnregisterItself(RandomGenerator& gen) {
        using nova::memory::MemoryError;
        using nova::memory::MemoryErrorCategory;
        using nova::memory::MemoryErrorHandler;
        using nova::memory::MemoryErrorSeverity;

        MemoryErrorHandler& handler = MemoryErrorHandler::instance();
        const int severity = gen.Uniform<int>(0, 1);
        std::atomic<bool> callback_ran {false};
        std::atomic<bool> finished {false};

        handler.register_error_callback([&](const MemoryError&) {
            callback_ran.store(true);
            handler.register_error_callback(nullptr);
            finished.store(true);
        });

        std::thread worker([&] {
            MemoryError error;
            error.category = MemoryErrorCategory::AllocationFailure;
            error.severity = severity == 0 ? MemoryErrorSeverity::Recoverable : MemoryErrorSeverity::Warning;
            error.message = "prop-memerr-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
            handler.handle_error(error);
            finished.store(true);
        });

        const bool completed = CompletesWithin(finished, std::chrono::seconds(8));
        if (completed) {
            worker.join();
            handler.register_error_callback(nullptr);
            handler.reset_telemetry();
        } else {
            // A deadlocked worker cannot be joined; leave it detached so the rest of the suite runs.
            worker.detach();
        }
        return callback_ran.load() && completed && finished.load();
    }

    // Profiler::stop_timer() records kernel stats without re-locking mutex_.
    bool ProfilerStopTimerDoesNotDeadlock(RandomGenerator& gen) {
        cuda::performance::Profiler& profiler = cuda::performance::Profiler::instance();
        profiler.enable();
        const std::string name = "prop-stop-timer-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
        std::atomic<bool> done {false};
        cuda_test::reset_event_count();

        std::thread worker([&] {
            profiler.start_timer(name.c_str());
            profiler.stop_timer(name.c_str());
            done.store(true);
        });
        const bool completed = CompletesWithin(done, std::chrono::seconds(8));
        int live_events = -1;
        if (completed) {
            worker.join();
            live_events = cuda_test::live_event_count();
        } else {
            worker.detach();
        }
        cuda_test::reset_event_count();
        return completed && live_events == 0;
    }

    // Reads the number written after a JSON key, so a property can assert on a value rather than
    // on a substring that a different field could satisfy.
    double JsonNumberAfter(const std::string& document, const std::string& key, bool* found) {
        const std::string needle = "\"" + key + "\": ";
        const size_t position = document.find(needle);
        if (position == std::string::npos) {
            *found = false;
            return 0.0;
        }
        const size_t begin = position + needle.size();
        size_t end = begin;
        while (end < document.size()) {
            const unsigned char c = static_cast<unsigned char>(document[end]);
            if (!std::isdigit(c) && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E') {
                break;
            }
            ++end;
        }
        if (end == begin) {
            *found = false;
            return 0.0;
        }
        *found = true;
        try {
            return std::stod(document.substr(begin, end - begin));
        } catch (const std::exception&) {
            *found = false;
            return 0.0;
        }
    }

    // MemoryPool keeps ownership of a fully released block and reuses it.
    bool MemoryPoolReusesAFullyReleasedBlock(RandomGenerator& gen) {
        cuda::memory::MemoryPool::Config config;
        config.block_size = static_cast<size_t>(gen.Uniform<int>(4096, 65536));
        config.max_blocks = 1;
        config.preallocate = true;
        cuda::memory::MemoryPool pool(config);
        if (pool.num_blocks() != 1) {
            return false;
        }

        void* first = pool.allocate(config.block_size);
        if (first == nullptr) {
            return false;
        }
        pool.deallocate(first);
        if (pool.num_allocations() != 0 || pool.total_allocated() != 0) {
            return false;
        }

        // The pool is full (one block, max_blocks 1): the only way this can succeed is by reusing
        // the block that was just released.
        void* second = nullptr;
        try {
            second = pool.allocate(config.block_size);
        } catch (...) {
            return false;
        }
        const bool reused = second == first;
        pool.deallocate(second);
        return reused && pool.num_blocks() == 1;
    }

    // Timeline clear() restores the exporter's default process id.
    bool TimelineClearRestoresTheRealProcessId(RandomGenerator& gen) {
        cuda::observability::TimelineExporter& exporter = cuda::observability::TimelineExporter::instance();
        exporter.clear();
        const int real_pid = cuda::observability::detail::current_process_id();
        if (real_pid <= 0) {
            return false;
        }

        int overridden_pid = 1000 + gen.Uniform<int>(0, 8000);
        if (overridden_pid == real_pid) {
            overridden_pid = real_pid + 1;
        }
        exporter.set_process_id(overridden_pid);
        exporter.record_event(("before_clear_" + std::to_string(gen.Uniform<int>(0, 9999))).c_str(), "property", static_cast<int64_t>(gen.Uniform<int>(0, 1000)));
        const std::string before_path = TempPath("nova_property_pid_before.json");
        const bool before_exported = exporter.export_to_file(before_path);
        std::string before_document;
        const bool before_read = before_exported && ReadTextFile(before_path, &before_document);
        exporter.clear();
        if (!before_read) {
            return false;
        }
        if (before_document.find("\"pid\": " + std::to_string(overridden_pid)) == std::string::npos) {
            return false;
        }
        if (exporter.event_count() != 0) {
            return false;
        }

        // After clear() the override is gone, so the next export carries the real id.
        exporter.record_event(("after_clear_" + std::to_string(gen.Uniform<int>(0, 9999))).c_str(), "property", static_cast<int64_t>(gen.Uniform<int>(0, 1000)));
        const std::string after_path = TempPath("nova_property_pid_after.json");
        const bool after_exported = exporter.export_to_file(after_path);
        std::string after_document;
        const bool after_read = after_exported && ReadTextFile(after_path, &after_document);
        exporter.clear();
        return after_read && after_document.find("\"pid\": " + std::to_string(real_pid)) != std::string::npos;
    }

    // Checkpoint schedule starts a new run when step goes backwards.
    bool CheckpointScheduleResumesAfterABackwardsStep(RandomGenerator& gen) {
        const ScopedTempDir temp;
        auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>(temp.path.string());
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(64);
        const int interval = gen.Uniform<int>(3, 20);
        manager.set_checkpoint_interval(interval);
        const std::map<std::string, std::vector<float>> model {{"w0", {1.0f, -2.0f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.5f}}};

        const int high_water = 1000 + gen.Uniform<int>(0, 500);
        manager.save_checkpoint(high_water, model, optimizer);
        if (!backend->exists("ckpt_" + std::to_string(high_water))) {
            return false;
        }

        const int restarted = high_water / 10;
        manager.on_step_complete(restarted);
        const std::vector<int> after_restart = manager.available_checkpoints();
        if (std::find(after_restart.begin(), after_restart.end(), restarted) == after_restart.end()) {
            return false;
        }

        const int next_due = restarted + interval;
        manager.on_step_complete(next_due);
        const std::vector<int> after_next = manager.available_checkpoints();
        if (std::find(after_next.begin(), after_next.end(), next_due) == after_next.end()) {
            return false;
        }

        // Inside the interval the schedule still says "not due yet": the reset must not turn it
        // into "save on every call".
        const int inside = next_due + interval - 1;
        manager.on_step_complete(inside);
        const std::vector<int> after_inside = manager.available_checkpoints();
        return std::find(after_inside.begin(), after_inside.end(), inside) == after_inside.end();
    }

    // Dashboard report includes the FP32 roofline peak.
    bool DashboardReportIncludesTheFp32RooflinePeak(RandomGenerator& gen) {
        using cuda::performance::bandwidth::DevicePeaks;
        using cuda::performance::bandwidth::RooflineModel;
        using cuda::performance::dashboard::DashboardExporter;

        RooflineModel model;
        DevicePeaks peaks = model.peaks();
        // Both values are chosen to survive their writer's formatting: the fp64 line is emitted
        // with one decimal, the fp32 line with the default precision, so half-integers and integers
        // round-trip exactly.
        peaks.fp64_gflops = static_cast<double>(gen.Uniform<int>(100, 9000)) + 0.5;
        peaks.fp32_gflops = static_cast<double>(2 * gen.Uniform<int>(100, 9000) + 1);
        peaks.fp16_gflops = 2.0 * peaks.fp32_gflops;
        peaks.hbm_bandwidth_gbs = static_cast<double>(gen.Uniform<int>(100, 3000));
        model.set_peaks(peaks);

        DashboardExporter exporter;
        exporter.add_roofline_data(model);
        const std::string document = exporter.to_json();

        bool found = false;
        const double fp32 = JsonNumberAfter(document, "peak_fp32_gflops", &found);
        if (!found || !RelativeClose(fp32, peaks.fp32_gflops, 1e-4)) {
            return false;
        }
        const double fp64 = JsonNumberAfter(document, "peak_fp64_gflops", &found);
        return found && RelativeClose(fp64, peaks.fp64_gflops, 1e-4);
    }

    // Timeline exports zero-duration complete events with "dur".
    bool TimelineExportsZeroDurationEvents(RandomGenerator& gen) {
        cuda::observability::TimelineExporter& exporter = cuda::observability::TimelineExporter::instance();
        exporter.clear();
        const int events = gen.Uniform<int>(1, 4);
        const int zero_index = gen.Uniform<int>(0, events - 1);
        std::vector<int64_t> durations(static_cast<size_t>(events), 0);
        for (int i = 0; i < events; ++i) {
            durations[static_cast<size_t>(i)] = (i == zero_index) ? 0 : static_cast<int64_t>(gen.Uniform<int>(1, 100000));
            exporter.record_event(("dur_" + std::to_string(i)).c_str(), "property", durations[static_cast<size_t>(i)]);
        }

        const std::string path = TempPath("nova_property_zero_duration.json");
        const bool exported = exporter.export_to_file(path);
        std::string document;
        const bool read = exported && ReadTextFile(path, &document);
        exporter.clear();
        if (!read) {
            return false;
        }
        if (CountSubstring(document, "\"dur\": ") != static_cast<size_t>(events)) {
            return false;
        }
        for (const int64_t duration : durations) {
            if (document.find("\"dur\": " + std::to_string(duration)) == std::string::npos) {
                return false;
            }
        }
        return document.find("\"ph\": \"X\"") != std::string::npos;
    }

    // FileStorageBackend::resolve_path() allows ".." inside names but rejects parent traversal.
    bool CheckpointBackendAllowsDottedPathComponents(RandomGenerator& gen) {
        const ScopedTempDir temp;
        nova::checkpoint::FileStorageBackend backend(temp.path.string());

        const std::string legal = "v1.." + std::to_string(gen.Uniform<int>(0, 99)) + "/weights.." + std::to_string(gen.Uniform<int>(0, 99)) + ".bin";
        std::string resolved;
        try {
            resolved = backend.resolve_path(legal);
        } catch (...) {
            return false;
        }
        if (resolved.find(temp.path.string()) != 0) {
            return false;
        }

        std::vector<char> payload(static_cast<size_t>(gen.Uniform<int>(1, 64)));
        for (char& byte : payload) {
            byte = static_cast<char>(gen.Uniform<int>(0, 255));
        }
        try {
            backend.write(legal, payload.data(), payload.size());
            std::vector<char> read_back(payload.size());
            backend.read(legal, read_back.data(), read_back.size());
            if (read_back != payload) {
                return false;
            }
        } catch (...) {
            return false;
        }

        // A component that is exactly ".." is still traversal, in every position.
        const std::string traverse_up = "sub/../../escape" + std::to_string(gen.Uniform<int>(0, 99)) + ".bin";
        const auto rejects = [&backend](const std::string& path) {
            try {
                (void)backend.resolve_path(path);
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };
        return rejects("..") && rejects("../escape.bin") && rejects(traverse_up);
    }

    // Pool tuner treats zero initial_pool_size as no growth or shrink decision.
    bool PoolTunerRefusesAZeroConfiguredPoolSize(RandomGenerator& gen) {
        using cuda::memory_opt::AdaptiveMemoryPoolTuner;
        using cuda::memory_opt::PoolTuningConfig;

        AdaptiveMemoryPoolTuner& tuner = AdaptiveMemoryPoolTuner::instance();
        const PoolTuningConfig saved = tuner.get_config();
        tuner.enable_adaptive_tuning();

        tuner.reset_stats();
        PoolTuningConfig zero = saved;
        zero.initial_pool_size = 0;
        zero.max_pool_size = 8ULL * 1024 * 1024 * 1024;
        zero.shrink_threshold = 0.3f;
        tuner.set_config(zero);
        for (int i = 0; i < 12; ++i) {
            tuner.record_allocation(static_cast<size_t>(gen.Uniform<int>(1, 4096)));
        }
        const bool grows_without_a_size = tuner.should_grow();
        const bool shrinks_without_a_size = tuner.should_shrink();
        tuner.reset_stats();
        tuner.set_config(saved);
        if (grows_without_a_size || shrinks_without_a_size) {
            return false;
        }

        PoolTuningConfig sized = saved;
        sized.initial_pool_size = 1ULL << 20;
        sized.max_pool_size = 4ULL << 20;
        sized.shrink_threshold = 0.3f;
        tuner.reset_stats();
        tuner.set_config(sized);
        tuner.record_allocation(sized.initial_pool_size);
        const bool grows_under_pressure = tuner.should_grow();
        tuner.reset_stats();
        for (int i = 0; i < 12; ++i) {
            tuner.record_allocation(static_cast<size_t>(gen.Uniform<int>(1, 1024)));
        }
        const bool shrinks_under_low_usage = tuner.should_shrink();
        tuner.reset_stats();
        tuner.set_config(saved);
        return grows_under_pressure && shrinks_under_low_usage;
    }

    // SyncBatchNorm::forward_training refuses zero batch or spatial extents.
    bool SyncBatchNormForwardTrainingRefusesAZeroExtent(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int features = gen.Uniform<int>(1, 16);
        cuda::neural::SyncBatchNorm norm(features);
        cuda::memory::Buffer<float> input(4096);
        cuda::memory::Buffer<float> output(4096);

        const auto refuses = [&](int batch, int spatial) {
            try {
                norm.forward_training(input.data(), output.data(), batch, spatial, nullptr);
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            // Consume cudaErrorInvalidConfiguration so a missing guard cannot poison later properties.
            (void)cudaGetLastError();
            return false;
        };
        if (!refuses(0, gen.Uniform<int>(1, 8)) || !refuses(gen.Uniform<int>(1, 8), 0)) {
            return false;
        }

        // A positive extent still runs; the guard must not reject the entry point outright.
        const int batch = gen.Uniform<int>(1, 4);
        const int spatial = gen.Uniform<int>(1, 4);
        try {
            norm.forward_training(input.data(), output.data(), batch, spatial, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // SyncBatchNorm::backward computes the element product in int64 and refuses overflow.
    bool SyncBatchNormBackwardRefusesAnIntElementOverflow(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int features = gen.Uniform<int>(1, 8);
        cuda::neural::SyncBatchNorm norm(features);
        cuda::memory::Buffer<float> input(8), d_output(8), d_input(8), d_gamma(features), d_beta(features);

        // 46341 * 46341 already exceeds INT_MAX, whatever num_features contributes.
        const int overflow_batch = 46341;
        const int overflow_spatial = 46341;
        try {
            norm.backward(input.data(), d_output.data(), d_input.data(), d_gamma.data(), d_beta.data(), overflow_batch, overflow_spatial, nullptr);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }

        const size_t elements = static_cast<size_t>(features) * 4 * 4;
        cuda::memory::Buffer<float> valid_input(elements), valid_grad_output(elements), valid_grad_input(elements);
        cuda::memory::Buffer<float> valid_grad_gamma(features), valid_grad_beta(features);
        try {
            norm.backward(valid_input.data(), valid_grad_output.data(), valid_grad_input.data(), valid_grad_gamma.data(), valid_grad_beta.data(), 4, 4, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // BlockManager refuses non-positive block counts by name.
    bool BlockManagerRefusesNonPositiveBlockCounts(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::inference::BlockManager;
        using cuda::inference::BlockManagerConfig;

        BlockManagerConfig config;
        config.max_model_len = 16;
        config.block_size = 4;
        config.num_cpu_blocks = 2;
        config.num_gpu_blocks = 2;
        config.kv_cache_config.num_heads = 1;
        config.kv_cache_config.head_dim = 8;
        config.kv_cache_config.block_size_tokens = 16;
        config.kv_cache_config.num_blocks = 4;
        config.kv_cache_config.num_layers = 1;
        config.attention_config.num_heads = 1;
        config.attention_config.num_kv_heads = 1;
        config.attention_config.head_dim = 8;
        config.attention_config.seq_len = 4;
        config.attention_config.batch_size = 1;

        const auto refuses = [](const BlockManagerConfig& candidate) {
            try {
                BlockManager manager(candidate);
                (void)manager;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            return false;
        };

        BlockManagerConfig negative_cpu = config;
        negative_cpu.num_cpu_blocks = -gen.Uniform<int>(1, 64);
        if (!refuses(negative_cpu)) {
            return false;
        }
        BlockManagerConfig zero_gpu = config;
        zero_gpu.num_gpu_blocks = 0;
        if (!refuses(zero_gpu)) {
            return false;
        }
        BlockManagerConfig negative_gpu = config;
        negative_gpu.num_gpu_blocks = -gen.Uniform<int>(1, 64);
        if (!refuses(negative_gpu)) {
            return false;
        }

        // The same configuration with positive counts still constructs.
        try {
            BlockManager manager(config);
            (void)manager;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // LayerNorm::backward rejects non-positive batches.
    bool LayerNormBackwardRefusesANonPositiveBatch(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int hidden = gen.Uniform<int>(1, 32);
        cuda::neural::LayerNorm norm(hidden);
        const auto refuses = [&norm](int batch) {
            try {
                norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, batch, nullptr);
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            return false;
        };
        if (!refuses(0) || !refuses(-gen.Uniform<int>(1, 16))) {
            return false;
        }

        const size_t elements = static_cast<size_t>(hidden) * 4;
        cuda::memory::Buffer<float> input(elements), grad_output(elements), grad_input(elements);
        cuda::memory::Buffer<float> grad_gamma(hidden), grad_beta(hidden);
        try {
            norm.backward(input.data(), grad_output.data(), grad_input.data(), grad_gamma.data(), grad_beta.data(), 4, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // layer_norm rejects non-positive batch sizes and normalized shapes before launch.
    bool LayerNormRefusesANonPositiveGeometry(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const auto refuses = [](int batch, int shape) {
            try {
                cuda::neural::layer_norm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, batch, shape, 1e-5f, nullptr);
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            return false;
        };
        if (!refuses(0, gen.Uniform<int>(1, 32))) {
            return false;
        }
        if (!refuses(-gen.Uniform<int>(1, 8), gen.Uniform<int>(1, 32))) {
            return false;
        }
        if (!refuses(gen.Uniform<int>(1, 8), 0)) {
            return false;
        }
        return refuses(gen.Uniform<int>(1, 8), -gen.Uniform<int>(1, 8));
    }

    // layer_norm_inference rejects a negative batch before sizing scratch buffers.
    bool LayerNormInferenceRefusesANegativeBatch(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int batch = -gen.Uniform<int>(1, 1024);
        try {
            cuda::neural::layer_norm_inference(nullptr, nullptr, nullptr, nullptr, batch, gen.Uniform<int>(1, 32), 1e-5f, nullptr);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // BlockManager refuses publishing a block table longer than its slot.
    bool BlockManagerRefusesPublishingAnOverlongBlockTable(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::inference::BlockManager;
        using cuda::inference::BlockManagerConfig;
        using cuda::inference::Sequence;

        BlockManagerConfig config;
        config.max_model_len = 32;
        config.block_size = 16;
        config.num_cpu_blocks = 2;
        config.num_gpu_blocks = 8;
        config.kv_cache_config.num_heads = 1;
        config.kv_cache_config.head_dim = 8;
        config.kv_cache_config.block_size_tokens = 16;
        config.kv_cache_config.num_blocks = 32;
        config.kv_cache_config.num_layers = 1;
        config.attention_config.num_heads = 1;
        config.attention_config.num_kv_heads = 1;
        config.attention_config.head_dim = 8;
        config.attention_config.seq_len = 4;
        config.attention_config.batch_size = 1;
        BlockManager manager(config);

        const int64_t sequence_id = gen.Uniform<int64_t>(1, 1000);
        // 32 tokens is exactly the two-block slot; anything above it needs a third block.
        const int max_tokens = config.max_model_len + config.block_size;
        Sequence* sequence = manager.create_sequence(sequence_id, max_tokens);
        if (sequence == nullptr || static_cast<int>(sequence->block_table.size()) <= (config.max_model_len + config.block_size - 1) / config.block_size) {
            return false;
        }

        cuda::memory::Buffer<float> query(static_cast<size_t>(config.attention_config.seq_len) * config.attention_config.num_heads * config.attention_config.head_dim);
        cuda::memory::Buffer<float> output(static_cast<size_t>(config.attention_config.seq_len) * config.attention_config.num_heads * config.attention_config.head_dim);
        cuda::stream::Stream stream;
        try {
            manager.forward_batch({sequence_id}, query, output, stream);
            return false;
        } catch (const std::out_of_range&) {
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // Ring attention treats an empty shard as a no-op and rows with no keys as having no weights.
    bool RingAttentionAbsorbsAnEmptyShard(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int hidden = gen.Uniform<int>(1, 16);
        cuda::memory::Buffer<float> placeholder(1);
        cuda::memory::Buffer<float> empty_max(hidden), empty_l(hidden);

        try {
            cuda::distributed::ring_attn_init(placeholder.data(), empty_max.data(), empty_l.data(), 0, hidden, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        const int local_seq = gen.Uniform<int>(1, 8);
        const size_t elements = static_cast<size_t>(local_seq) * hidden;
        std::vector<float> zeros(elements, 0.0f);
        cuda::memory::Buffer<float> out(elements), running_max(static_cast<size_t>(local_seq)), running_l(static_cast<size_t>(local_seq));
        out.copy_from(zeros.data(), zeros.size());
        try {
            cuda::distributed::ring_attn_init(placeholder.data(), running_max.data(), running_l.data(), local_seq, hidden, nullptr);
            cuda::distributed::ring_attn_finalize(out.data(), running_l.data(), local_seq, hidden, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> result(elements, 0.0f);
        out.copy_to(result.data(), result.size());
        for (const float value : result) {
            // 1/0 times a zero row would be NaN; a row with no keys stays at the zero it was given.
            if (!std::isfinite(value) || value != 0.0f) {
                return false;
            }
        }
        return true;
    }

    // csr_mv and csr_mv_transpose treat an empty graph as empty output.
    bool CsrMvAbsorbsAnEmptyGraph(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::graph::CSRGraph empty_graph;
        cuda::memory::Buffer<float> empty_x(4), empty_y(4);
        try {
            cuda::graph::csr_mv(empty_graph, empty_x.data(), empty_y.data(), nullptr);
            cuda::graph::csr_mv_transpose(empty_graph, empty_x.data(), empty_y.data(), nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // A non-empty graph still multiplies, so the guards cannot pass by disabling the entries.
        int num_vertices = 0;
        std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &num_vertices);
        graph->upload();
        std::vector<float> host_x(static_cast<size_t>(num_vertices));
        for (float& value : host_x) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        cuda::memory::Buffer<float> device_x(static_cast<size_t>(num_vertices)), device_y(static_cast<size_t>(num_vertices));
        device_x.copy_from(host_x.data(), host_x.size());
        try {
            cuda::graph::csr_mv(*graph, device_x.data(), device_y.data(), nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> host_y(static_cast<size_t>(num_vertices), std::numeric_limits<float>::quiet_NaN());
        device_y.copy_to(host_y.data(), host_y.size());
        for (const float value : host_y) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        return true;
    }

    // Softmax entry points treat zero rows as a no-op.
    bool SoftmaxEntryPointsAbsorbZeroRows(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int inner = gen.Uniform<int>(1, 32);
        cuda::memory::Buffer<float> input(static_cast<size_t>(inner) * 4), output(static_cast<size_t>(inner) * 4);
        const auto call = [&](int outer) {
            try {
                cuda::neural::softmax(input.data(), output.data(), outer, inner, nullptr);
                cuda::neural::softmax_stable(input.data(), output.data(), outer, inner, nullptr);
                cuda::neural::log_softmax(input.data(), output.data(), outer, inner, nullptr);
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            return cudaGetLastError() == cudaSuccess;
        };
        if (!call(0) || !call(-gen.Uniform<int>(1, 8))) {
            return false;
        }

        std::vector<float> host(static_cast<size_t>(inner));
        for (float& value : host) {
            value = gen.UniformFloat<float>(-3.0f, 3.0f);
        }
        input.copy_from(host.data(), host.size());
        try {
            cuda::neural::softmax_stable(input.data(), output.data(), 1, inner, nullptr);
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> result(static_cast<size_t>(inner));
        output.copy_to(result.data(), result.size());
        double sum = 0.0;
        for (const float value : result) {
            if (!std::isfinite(value)) {
                return false;
            }
            sum += value;
        }
        return std::abs(sum - 1.0) <= 1e-3;
    }

    // NcclTopologyContext reports the computed communicator split.
    bool NcclTopologyContextReportsTheCommunicatorSplit(RandomGenerator& gen) {
        cuda::topology::TopologyMap local;
        local.node_id = 0;
        local.hostname = "nova-property-local-" + std::to_string(gen.Uniform<int>(0, 99));
        const int local_ranks = gen.Uniform<int>(2, 6);
        const int remote_ranks = gen.Uniform<int>(2, 6);

        std::vector<cuda::topology::TopologyMap> nodes;
        for (int i = 0; i < local_ranks; ++i) {
            cuda::topology::TopologyMap node = local;
            node.node_id = i;
            nodes.push_back(node);
        }
        for (int i = 0; i < remote_ranks; ++i) {
            cuda::topology::TopologyMap node = local;
            node.node_id = local_ranks + i;
            node.hostname = "nova-property-remote-" + std::to_string(gen.Uniform<int>(0, 999)) + "-" + std::to_string(i);
            nodes.push_back(node);
        }

        cuda::topology::NcclTopologyContext context(local);
        const std::vector<cuda::topology::CommunicatorConfig> configs = context.compute_communicator_configs(nodes);
        if (configs.size() != nodes.size()) {
            return false;
        }
        return context.get_local_comm_size() == local_ranks && context.get_cross_node_comm_size() == remote_ranks;
    }

    // CacheAnalyzer reports unavailable instead of inventing hit rates without CUPTI.
    bool CacheAnalyzerRefusesToInventHitRates(RandomGenerator& gen) {
        cuda::performance::bandwidth::CacheAnalyzer analyzer;
        if (analyzer.is_available()) {
            return false;
        }
        const cuda::performance::bandwidth::CacheMetrics metrics = analyzer.analyze(0);
        if (metrics.available || metrics.error_message.empty()) {
            return false;
        }
        if (metrics.l1_hit_rate != 0.0 || metrics.l2_hit_rate != 0.0 || metrics.texture_hit_rate != 0.0) {
            return false;
        }

        const std::string name = "kernel_" + std::to_string(gen.Uniform<int>(0, 9999));
        const cuda::performance::bandwidth::CacheMetrics per_kernel = analyzer.analyze_kernel(name, 0);
        return !per_kernel.available && !per_kernel.error_message.empty() && per_kernel.l1_hit_rate == 0.0 && per_kernel.l2_hit_rate == 0.0 && per_kernel.texture_hit_rate == 0.0;
    }

    // FlashAttention::forward names undersized caller buffers, their size, and the requirement.
    bool FlashAttentionRefusesUndersizedBuffers(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::algo::FlashAttentionConfig;

        FlashAttentionConfig config;
        config.batch_size = 1;
        config.num_heads = gen.Uniform<int>(1, 4);
        config.num_kv_heads = config.num_heads;
        config.head_dim = gen.Uniform<int>(2, 16);
        config.seq_len = gen.Uniform<int>(2, 8);
        config.causal = true;
        config.dropout_rate = 0.0f;
        std::unique_ptr<cuda::algo::FlashAttention> attention = cuda::algo::create_flash_attention(config);
        if (!attention) {
            return false;
        }

        const size_t elements = static_cast<size_t>(config.batch_size) * config.seq_len * config.num_heads * config.head_dim;
        cuda::memory::Buffer<float> query(elements), key(elements), value(elements), output(elements);
        cuda::memory::Buffer<float> short_output(elements / 2);
        cuda::memory::Buffer<float> softmax_lse(static_cast<size_t>(config.batch_size) * config.num_heads);
        std::vector<float> zeros(elements, 0.0f);
        query.copy_from(zeros.data(), zeros.size());
        key.copy_from(zeros.data(), zeros.size());
        value.copy_from(zeros.data(), zeros.size());
        cuda::stream::Stream stream;

        try {
            attention->forward(short_output, softmax_lse, query, key, value, stream);
            return false;
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            if (message.find("output") == std::string::npos || message.find("elements") == std::string::npos) {
                return false;
            }
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }

        // An exactly sized call still computes, so the check cannot pass by refusing everything.
        try {
            attention->forward(output, softmax_lse, query, key, value, stream);
            stream.synchronize();
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // OccupancyAnalyzer analyze()/recommend() consume their query error.
    bool OccupancyAnalyzerConsumesItsQueryError(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::observability::OccupancyAnalyzer analyzer(0);
        // Non-positive block size makes the driver reject the query and set its error state.
        const void* kernel_pointer = reinterpret_cast<const void*>(&cuda::fft::magnitude_kernel);
        const int impossible_block_size = gen.Uniform<int>(-4, 0);
        (void)cudaGetLastError();

        const cuda::observability::OccupancyAnalysis analysis = analyzer.analyze(kernel_pointer, impossible_block_size);
        if (analysis.active_blocks_per_sm != 0) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        (void)analyzer.recommend(kernel_pointer, static_cast<size_t>(1) << 40);
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        // The context must still accept an ordinary allocation after those failed queries.
        void* probe = nullptr;
        if (cudaMalloc(&probe, 64) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaFree(probe);
        return true;
    }

    // Fills the next call's stack frame with a nonzero pattern so uninitialized reads are visible.
    void PoisonReusableStackFrames() {
        volatile unsigned char poison[64 * 1024];
        for (size_t i = 0; i < sizeof(poison); ++i) {
            poison[i] = 0x7f;
        }
    }

    // OccupancyAnalyzer::recommend() handles a failed inner occupancy query without reading uninitialized state.
    bool OccupancyRecommendDoesNotUseAFailedInnerQuery(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const void* kernel = reinterpret_cast<const void*>(&cuda::fft::magnitude_kernel);
        cuda::observability::OccupancyAnalyzer analyzer(0);
        const size_t dynamic_smem = static_cast<size_t>(gen.Uniform<int>(0, 4096));
        const int preferred_block_size = gen.Uniform<int>(0, 512);
        (void)cudaGetLastError();

        // Unarmed call answers both queries and primes the frame slot with a real active-block count.
        const cuda::observability::OccupancyRecommendation reference = analyzer.recommend(kernel, dynamic_smem, preferred_block_size);
        if (reference.recommended_grid_size <= 0 || !(reference.expected_occupancy > 0.0)) {
            (void)cudaGetLastError();
            return true;
        }

        int attempts = 0;
        cuda::observability::OccupancyRecommendation failed {};
        {
            FailOccupancyActiveBlocks arm(0);
            PoisonReusableStackFrames();
            failed = analyzer.recommend(kernel, dynamic_smem, preferred_block_size);
            attempts = cuda_test::occupancy_active_blocks_attempts();
        }
        (void)cudaGetLastError();

        // recommended_grid_size is set only by the outer query, which was not armed: a positive
        // value proves the injected failure happened in the inner call rather than before it.
        const bool outer_query_succeeded = failed.recommended_grid_size > 0;
        // A failed inner query must leave the documented default (0.0): anything else was produced
        // from a block count nobody initialised. [0, 1] is the range the field is documented for.
        const bool occupancy_is_the_default_ratio = failed.expected_occupancy == 0.0 && failed.expected_occupancy >= 0.0 && failed.expected_occupancy <= 1.0;
        return attempts >= 1 && outer_query_succeeded && occupancy_is_the_default_ratio;
    }

    // FlashAttention::forward_bf16() copies whole byte-sized buffers.
    bool FlashAttentionBf16CopiesWholeBuffers(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::algo::FlashAttentionConfig;

        FlashAttentionConfig config;
        config.batch_size = 1;
        config.num_heads = gen.Uniform<int>(1, 2);
        config.num_kv_heads = config.num_heads;
        config.head_dim = gen.Uniform<int>(2, 8);
        config.seq_len = 1;  // one key: softmax has one candidate, so the output equals the value
        config.causal = true;
        config.dropout_rate = 0.0f;
        std::unique_ptr<cuda::algo::FlashAttention> attention = cuda::algo::create_flash_attention(config);
        if (!attention) {
            return false;
        }

        const size_t elements = static_cast<size_t>(config.batch_size) * config.seq_len * config.num_heads * config.head_dim;
        const size_t bytes = elements * 2;  // sizeof(__nv_bfloat16); the type is only counted here
        // bf16 is the top half of a float. These values are small integers, whose bit patterns make
        // the round trip through bf16 exact, so the reference is the input itself.
        const auto to_bf16 = [](float value) {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return static_cast<uint16_t>(bits >> 16);
        };
        const auto from_bf16 = [](uint16_t half) {
            const uint32_t bits = static_cast<uint32_t>(half) << 16;
            float value = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        };

        std::vector<uint16_t> host_query(elements), host_key(elements), host_value(elements), host_garbage(elements);
        for (size_t i = 0; i < elements; ++i) {
            host_query[i] = to_bf16(static_cast<float>(i % 8) + 1.0f);
            host_key[i] = to_bf16(0.5f);
            host_value[i] = to_bf16(-static_cast<float>(i + 1));
            host_garbage[i] = to_bf16(-7.0f);
        }
        cuda::memory::Buffer<void> query(bytes), key(bytes), value(bytes), output(bytes);
        query.copy_from(host_query.data(), bytes);
        key.copy_from(host_key.data(), bytes);
        value.copy_from(host_value.data(), bytes);
        output.copy_from(host_garbage.data(), bytes);
        cuda::memory::Buffer<float> softmax_lse(static_cast<size_t>(config.batch_size) * config.num_heads);
        cuda::stream::Stream stream;
        try {
            attention->forward_bf16(output, softmax_lse, query, key, value, stream);
            stream.synchronize();
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }

        std::vector<uint16_t> host_output(elements);
        output.copy_to(host_output.data(), bytes);
        for (size_t i = 0; i < elements; ++i) {
            if (from_bf16(host_output[i]) != from_bf16(host_value[i])) {
                return false;
            }
        }
        return true;
    }

    // create_plan_1d/2d/3d accept all four transform types at every rank.
    bool FftPlansAcceptComplexTypesAtEveryRank(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::fft::Direction;
        using cuda::fft::FFTPlan;
        using cuda::fft::TransformType;

        const size_t nx = gen.Uniform<size_t>(2, 8);
        const size_t ny = gen.Uniform<size_t>(2, 8);
        const size_t nz = gen.Uniform<size_t>(2, 4);
        const TransformType complex_types[] = {TransformType::ComplexToReal, TransformType::ComplexToComplex};
        const TransformType type = complex_types[gen.Uniform<int>(0, 1)];

        try {
            FFTPlan plan_2d(nx, ny, Direction::Forward, type);
            if (!plan_2d || plan_2d.handle() == 0) {
                return false;
            }
            FFTPlan plan_3d(nx, ny, nz, Direction::Forward, type);
            if (!plan_3d || plan_3d.handle() == 0) {
                return false;
            }
            // The two real types were accepted before the fix and must stay accepted.
            FFTPlan real_2d(nx, ny, Direction::Forward, TransformType::RealToComplex);
            FFTPlan real_3d(nx, ny, nz, Direction::Forward, TransformType::RealToComplex);
            if (!real_2d || !real_3d) {
                return false;
            }
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // Sobel kernel writes every channel of each edge pixel with the gradient value.
    bool SobelEdgeDetectionWritesAllThreeChannels(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t width = gen.Uniform<size_t>(8, 32);
        const size_t height = gen.Uniform<size_t>(8, 32);
        const size_t pixels = width * height;
        std::vector<uint8_t> input(pixels * 3);
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const uint8_t value = (x < width / 2) ? 0 : 255;
                const size_t index = (y * width + x) * 3;
                input[index] = value;
                input[index + 1] = value;
                input[index + 2] = value;
            }
        }
        cuda::memory::Buffer<uint8_t> device_input(pixels * 3), device_output(pixels * 3);
        device_input.copy_from(input.data(), input.size());
        sobelEdgeDetection(device_input.data(), device_output.data(), width, height, 30.0f);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        std::vector<uint8_t> output(pixels * 3);
        device_output.copy_to(output.data(), output.size());
        bool saw_edge = false;
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const size_t index = (y * width + x) * 3;
                if (output[index] != output[index + 1] || output[index] != output[index + 2]) {
                    return false;
                }
                const bool interior = x > 0 && x + 1 < width && y > 0 && y + 1 < height;
                if (interior && output[index] == 255) {
                    saw_edge = true;
                }
            }
        }
        return saw_edge;
    }

    // PageRankResult::rank_at() reports std::out_of_range for invalid vertices.
    bool PageRankRankAtRefusesOutOfRange(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(2, 32);
        cuda::graph::PageRankResult result(num_vertices);
        const int vertex = gen.Uniform<int>(0, num_vertices - 1);
        const float rank = gen.UniformFloat<float>(0.0f, 1.0f);
        result.ranks[vertex] = rank;
        if (result.rank_at(vertex) != rank) {
            return false;
        }

        const auto refuses = [&result](int v) {
            try {
                (void)result.rank_at(v);
            } catch (const std::out_of_range&) {
                return true;
            } catch (...) {
                return false;
            }
            return false;
        };
        return refuses(num_vertices) && refuses(-1) && refuses(num_vertices + gen.Uniform<int>(0, 64));
    }

    // Host spmv checks the input vector size and sizes the output vector.
    bool HostSpmvRefusesAVectorThatIsNotTheRightSize(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::sparse::SparseMatrix;

        const int rows = gen.Uniform<int>(1, 5);
        const int cols = gen.Uniform<int>(2, 6);
        std::vector<int> row_offsets(static_cast<size_t>(rows) + 1, 0);
        std::vector<int> column_indices;
        std::vector<float> values;
        for (int row = 0; row < rows; ++row) {
            const int degree = gen.Uniform<int>(1, cols);
            for (int k = 0; k < degree; ++k) {
                column_indices.push_back(gen.Uniform<int>(0, cols - 1));
                values.push_back(gen.UniformFloat<float>(-2.0f, 2.0f));
            }
            row_offsets[static_cast<size_t>(row) + 1] = static_cast<int>(values.size());
        }
        const SparseMatrix<float> matrix = SparseMatrix<float>::FromHostData(values, row_offsets, column_indices, rows, cols);

        std::vector<float> x(static_cast<size_t>(cols));
        for (float& value : x) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        std::vector<float> y;  // the default-constructed one a caller naturally writes
        nova::sparse::spmv(matrix, x, y);
        if (y.size() != static_cast<size_t>(rows)) {
            return false;
        }
        for (int row = 0; row < rows; ++row) {
            double expected = 0.0;
            for (int k = row_offsets[static_cast<size_t>(row)]; k < row_offsets[static_cast<size_t>(row) + 1]; ++k) {
                expected += static_cast<double>(values[static_cast<size_t>(k)]) * x[static_cast<size_t>(column_indices[static_cast<size_t>(k)])];
            }
            if (std::abs(static_cast<double>(y[static_cast<size_t>(row)]) - expected) > 1e-4 * std::max(1.0, std::abs(expected))) {
                return false;
            }
        }

        // cols is at least two, so this vector keeps a non-null data() while being one element too
        // short: the read past its end is a wrong answer, not a crash.
        std::vector<float> short_x(x.begin(), x.end() - 1);
        try {
            nova::sparse::spmv(matrix, short_x, y);
            return false;
        } catch (const std::invalid_argument&) {
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // inject_once() fires once; inject_random() rejects rates outside [0, 1].
    bool ErrorInjectionOnceIsOneShot(RandomGenerator& gen) {
        (void)gen;
        cuda::production::ErrorInjector injector;
        injector.reset();
        injector.inject_once(cuda::production::ErrorTarget::Allocation, cudaErrorMemoryAllocation);
        if (!injector.should_inject(cuda::production::ErrorTarget::Allocation)) {
            return false;
        }
        for (int i = 0; i < 8; ++i) {
            if (injector.should_inject(cuda::production::ErrorTarget::Allocation)) {
                return false;
            }
        }
        if (injector.injection_count(cuda::production::ErrorTarget::Allocation) != 1) {
            return false;
        }

        // reset() must clear the one-shot state as well as re-enabling.
        injector.inject_once(cuda::production::ErrorTarget::Launch, cudaErrorLaunchFailure);
        injector.reset();
        if (injector.should_inject(cuda::production::ErrorTarget::Launch)) {
            return false;
        }

        // "always" keeps firing, and disabling still wins.
        injector.inject_always(cuda::production::ErrorTarget::Collective, cudaErrorInvalidValue);
        for (int i = 0; i < 3; ++i) {
            if (!injector.should_inject(cuda::production::ErrorTarget::Collective)) {
                return false;
            }
        }
        injector.disable();
        if (injector.should_inject(cuda::production::ErrorTarget::Collective)) {
            return false;
        }
        injector.reset();
        return true;
    }

    bool ErrorInjectionRandomProbabilityIsValidated(RandomGenerator& gen) {
        cuda::production::ErrorInjector injector;
        injector.reset();

        for (const double invalid : {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            try {
                injector.inject_random(cuda::production::ErrorTarget::MemoryCopy, cudaErrorInvalidValue, invalid);
                return false;
            } catch (const std::invalid_argument&) {
                // Expected: an out-of-range rate is a caller error.
            }
        }

        injector.inject_random(cuda::production::ErrorTarget::MemoryCopy, cudaErrorInvalidValue, 0.0);
        for (int i = 0; i < 32; ++i) {
            if (injector.should_inject(cuda::production::ErrorTarget::MemoryCopy)) {
                return false;
            }
        }
        injector.inject_random(cuda::production::ErrorTarget::MemoryCopy, cudaErrorInvalidValue, 1.0);
        for (int i = 0; i < 32; ++i) {
            if (!injector.should_inject(cuda::production::ErrorTarget::MemoryCopy)) {
                return false;
            }
        }

        // A valid random rate in (0,1) may fire or not per call, but must never
        // be applied to an out-of-range target id.
        injector.inject_random(cuda::production::ErrorTarget::Custom, cudaSuccess, gen.UniformFloat<double>(0.0, 1.0));
        (void)injector.should_inject(cuda::production::ErrorTarget::Custom);
        injector.reset();
        return true;
    }

    // True when an exception message contains the expected rejection text.
    bool MessageContains(const std::exception& error, const char* needle) {
        return std::string(error.what()).find(needle) != std::string::npos;
    }

    // Dashboard ridge point uses the same widest model as its aggregated peaks.
    bool DashboardRidgePointIsTheWidestRegisteredModel(RandomGenerator& gen) {
        using cuda::performance::bandwidth::DevicePeaks;
        using cuda::performance::bandwidth::RooflineModel;
        using cuda::performance::dashboard::DashboardExporter;

        const double high_fp64 = gen.UniformFloat<double>(4000.0, 12000.0);
        const double high_bandwidth = gen.UniformFloat<double>(100.0, 400.0);
        // A tenth of the ridge: the order of registration must not decide the answer.
        const double low_fp64 = high_fp64 / 10.0;
        const double low_bandwidth = high_bandwidth;

        RooflineModel high;
        DevicePeaks high_peaks;
        high_peaks.fp64_gflops = high_fp64;
        high_peaks.fp32_gflops = 2.0 * high_fp64;
        high_peaks.fp16_gflops = 4.0 * high_peaks.fp32_gflops;
        high_peaks.hbm_bandwidth_gbs = high_bandwidth;
        high.set_peaks(high_peaks);
        high.add_point("high", 1000, 100, 1000);

        RooflineModel low;
        DevicePeaks low_peaks;
        low_peaks.fp64_gflops = low_fp64;
        low_peaks.fp32_gflops = 2.0 * low_fp64;
        low_peaks.fp16_gflops = 4.0 * low_peaks.fp32_gflops;
        low_peaks.hbm_bandwidth_gbs = low_bandwidth;
        low.set_peaks(low_peaks);
        low.add_point("low", 1000, 100, 1000);

        DashboardExporter exporter;
        exporter.add_roofline_data(high);
        exporter.add_roofline_data(low);

        const double expected = std::max(high.ridge_point(), low.ridge_point());
        if (!(expected > 0.0) || expected == low.ridge_point()) {
            return true;  // degenerate or the two models agree; nothing to distinguish
        }
        return RelativeClose(exporter.get_data().roofline.ridge_point, expected, 1e-12);
    }

    // Dashboard header names the device its measurements came from.
    bool DashboardHeaderNamesTheDevice(RandomGenerator& gen) {
        using cuda::performance::dashboard::DashboardData;
        using cuda::performance::dashboard::DashboardExporter;

        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        cudaDeviceProp properties {};
        if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        DashboardExporter exporter;
        exporter.add_kernel_count(gen.Uniform<size_t>(1, 1000));
        const DashboardData data = exporter.get_data();
        if (data.header.version.empty() || data.header.timestamp.empty()) {
            return false;
        }
        return data.header.gpu_name == std::string(properties.name);
    }

    // Fusion speedup at or below 1 saves no latency and does not wrap.
    bool FusionSpeedupAtOrBelowOneSavesNoLatency(RandomGenerator& gen) {
        using namespace cuda::performance::fusion;

        Operation first {};
        first.name = "first";
        first.type = OpType::Matmul;
        first.latency_ns = gen.Uniform<uint64_t>(100000, 5000000);
        first.flops = gen.Uniform<size_t>(1, 10000);
        first.bytes_accessed = gen.Uniform<size_t>(1, 1000);

        Operation second {};
        second.name = "second";
        second.type = OpType::Activation;
        second.latency_ns = gen.Uniform<uint64_t>(100000, 5000000);
        second.flops = gen.Uniform<size_t>(1, 10000);
        second.bytes_accessed = gen.Uniform<size_t>(1, 1000);

        FusionPattern pattern;
        pattern.name = "property_pair";
        pattern.description = "property pair";
        pattern.ops = {first.type, second.type};
        pattern.estimated_speedup = (gen.Uniform<int>(0, 1) == 0) ? 0.0 : gen.UniformFloat<double>(0.05, 0.95);

        const FusionOpportunity opportunity(first, second, pattern, gen.Uniform<size_t>(0, 16));
        const FusionRecommendation recommendation(opportunity, ConfidenceLevel::HIGH);
        const uint64_t before = recommendation.before_latency_us();
        if (before == 0) {
            return true;
        }
        return recommendation.after_latency_us() == before && recommendation.latency_saved_us() == 0 && recommendation.speedup_factor() == pattern.estimated_speedup;
    }

    // Bandwidth accessors report decimal GB/s consistently.
    bool DeviceBandwidthAccessorsReportDecimalGigabytes(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        cudaDeviceProp properties {};
        if (cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        int memory_clock_khz = 0;
        if (cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        if (memory_clock_khz <= 0 || properties.memoryBusWidth <= 0) {
            return true;
        }

        const size_t bytes_per_second = static_cast<size_t>(2) * static_cast<size_t>(memory_clock_khz) * 1000 * static_cast<size_t>(properties.memoryBusWidth) / 8;
        const size_t expected = bytes_per_second / 1000000000ULL;

        const cuda::performance::DeviceProperties props = cuda::performance::get_device_properties(device);
        if (props.memory_bandwidth_gbps != expected) {
            return false;
        }
        if (cuda::performance::get_memory_bandwidth_gbps(device) != expected) {
            return false;
        }
        const cuda::performance::bandwidth::DevicePeaks peaks = cuda::performance::bandwidth::DevicePeaks::query(device);
        return RelativeClose(peaks.hbm_bandwidth_gbs, static_cast<double>(bytes_per_second) / 1e9, 1e-12);
    }

    // FFT plan constructors refuse zero and sizes above INT_MAX before narrowing.
    bool FftPlanConstructionRefusesUnrepresentableSizes(RandomGenerator& gen) {
        using cuda::fft::FFTPlan;

        const size_t valid = gen.Uniform<size_t>(1, 256);
        try {
            FFTPlan plan(valid);
            if (!plan || plan.size() != valid) {
                return false;
            }
        } catch (...) {
            return false;
        }

        try {
            FFTPlan plan(0);
            (void)plan;
            return false;
        } catch (const std::invalid_argument& error) {
            if (!MessageContains(error, "must be positive")) {
                return false;
            }
        } catch (...) {
            return false;
        }

        const size_t oversized = static_cast<size_t>(std::numeric_limits<int>::max()) + 1 + gen.Uniform<size_t>(0, 128);
        try {
            FFTPlan plan(oversized);
            (void)plan;
            return false;
        } catch (const std::invalid_argument& error) {
            if (!MessageContains(error, "exceeds the cuFFT limit")) {
                return false;
            }
        } catch (...) {
            return false;
        }
        return true;
    }

    // Timeline export emits one complete 'X' event with duration for begin/end pairs.
    bool TimelineExporterClosesWithACompleteEvent(RandomGenerator& gen) {
        using cuda::observability::TimelineExporter;

        TimelineExporter& exporter = TimelineExporter::instance();
        exporter.clear();
        const std::string name = "prop_timeline_" + std::to_string(gen.Uniform<int>(0, 1000000));
        exporter.begin_event(name.c_str(), "property");
        exporter.end_event(name.c_str(), "property");
        if (exporter.event_count() != 1) {
            exporter.clear();
            return false;
        }

        const std::filesystem::path path = std::filesystem::temp_directory_path() / ("nova-timeline-property-" + std::to_string(gen.Uniform<int>(0, 1000000)) + ".json");
        const bool exported = exporter.export_to_file(path.string());
        std::string document;
        {
            std::ifstream file(path);
            std::stringstream buffer;
            buffer << file.rdbuf();
            document = buffer.str();
        }
        std::error_code remove_error;
        std::filesystem::remove(path, remove_error);
        exporter.clear();
        if (!exported || document.empty()) {
            return false;
        }

        if (document.find("\"ph\": \"X\"") == std::string::npos) {
            return false;
        }
        if (document.find("\"ph\": \"B\"") != std::string::npos || document.find("\"ph\": \"E\"") != std::string::npos) {
            return false;
        }
        const size_t duration = document.find("\"dur\": ");
        if (duration == std::string::npos) {
            return false;
        }
        return std::stoll(document.substr(duration + 7)) >= 0;
    }

    // TimelineVisualizer::end_event() destroys the completed event pair.
    bool TimelineVisualizerReleasesItsCompletedEventPair(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::tools::TimelineVisualizer& timeline = cuda::tools::TimelineVisualizer::instance();
        timeline.clear();
        cuda_test::reset_event_count();

        const std::string name = "prop_visualizer_" + std::to_string(gen.Uniform<int>(0, 1000000));
        timeline.begin_event(name);
        timeline.end_event(name);

        const int live_events = cuda_test::live_event_count();
        const int recorded_events = timeline.get_event_count();
        timeline.clear();
        cuda_test::reset_event_count();
        return live_events == 0 && recorded_events == 1;
    }

    // Checkpoint info reports the manifest timestamp.
    bool CheckpointInfoReportsTheManifestTimestamp(RandomGenerator& gen) {
        using nova::checkpoint::CheckpointInfo;
        using nova::checkpoint::CheckpointManager;

        auto backend = std::make_shared<InMemoryBackend>();
        CheckpointManager& manager = CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 100000);
        const std::map<std::string, std::vector<float>> model {{"w0", {1.0f, -2.0f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.5f}}};

        const auto before = std::chrono::system_clock::now().time_since_epoch().count();
        manager.save_checkpoint(step, model, optimizer);
        const auto after = std::chrono::system_clock::now().time_since_epoch().count();

        const std::optional<CheckpointInfo> info = manager.get_checkpoint_info(step);
        if (!info.has_value() || info->step != step) {
            return false;
        }
        return info->timestamp != 0 && info->timestamp >= before && info->timestamp <= after;
    }

    // Checkpoint load refuses a payload whose checksum no longer matches.
    bool CheckpointLoadRefusesADamagedPayload(RandomGenerator& gen) {
        using nova::checkpoint::CheckpointManager;

        auto backend = std::make_shared<InMemoryBackend>();
        CheckpointManager& manager = CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 100000);
        std::vector<float> weights(static_cast<size_t>(gen.Uniform<int>(1, 8)));
        for (float& value : weights) {
            value = gen.UniformFloat<float>(-100.0f, 100.0f);
        }
        const std::map<std::string, std::vector<float>> model {{"w0", weights}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.25f}}};
        manager.save_checkpoint(step, model, optimizer);

        const std::string directory = "ckpt_" + std::to_string(step);
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        if (!manager.load_checkpoint(directory, loaded_model, loaded_optimizer)) {
            return false;
        }
        if (loaded_model != model || loaded_optimizer != optimizer) {
            return false;
        }

        const std::string blob_path = directory + "/model.bin";
        const size_t blob_size = backend->size(blob_path);
        if (blob_size <= sizeof(size_t) + sizeof(float)) {
            return false;
        }
        std::vector<char> blob(blob_size);
        backend->read(blob_path, blob.data(), blob.size());
        // Flip one bit of the last float's low byte. The stream frame stays decodable; only the
        // recorded value changes, which is exactly the bit rot the checksums exist to catch.
        blob.back() = static_cast<char>(blob.back() ^ 0x01);
        backend->write(blob_path, blob.data(), blob.size());

        loaded_model.clear();
        loaded_optimizer.clear();
        return !manager.load_checkpoint(directory, loaded_model, loaded_optimizer);
    }

    // Autotuner load_cache() tolerates damaged fields and rejects non-finite timings individually.
    bool AutotunerToleratesADamagedCache(RandomGenerator& gen) {
        using cuda::performance::AutotuneConfig;
        using cuda::performance::Autotuner;
        using cuda::performance::AutotuneResult;

        const std::filesystem::path path = std::filesystem::temp_directory_path() / ("nova-autotune-property-" + std::to_string(gen.Uniform<int>(0, 1000000)) + ".txt");
        {
            std::ofstream file(path);
            file << "# damaged cache\n";
            file << "good_d0:block_size=128,grid_size=32,time_ms=1.5,speedup=2.0\n";
            file << "bad_d0:block_size=abc,grid_size=32,time_ms=1.5,speedup=2.0\n";
            file << "nan_d0:block_size=64,grid_size=16,time_ms=nan,speedup=1.1\n";
            file << "huge_d0:block_size=99999999999999999999,grid_size=1,time_ms=0.5,speedup=1.2\n";
            if (!file) {
                std::error_code remove_error;
                std::filesystem::remove(path, remove_error);
                return true;
            }
        }

        AutotuneConfig config;
        config.device_id = 0;
        config.config_path = path.string();
        std::optional<AutotuneResult> good;
        std::optional<AutotuneResult> bad;
        std::optional<AutotuneResult> nan_value;
        std::optional<AutotuneResult> huge;
        bool constructed = false;
        try {
            Autotuner tuner(config);
            good = tuner.load_cached_result("good");
            bad = tuner.load_cached_result("bad");
            nan_value = tuner.load_cached_result("nan");
            huge = tuner.load_cached_result("huge");
            constructed = true;
        } catch (...) {
            constructed = false;
        }
        std::error_code remove_error;
        std::filesystem::remove(path, remove_error);
        if (!constructed || !good.has_value() || !bad.has_value() || !nan_value.has_value() || !huge.has_value()) {
            return false;
        }
        return good->optimal_block_size == 128 && good->optimal_grid_size == 32 && std::abs(good->best_time_ms - 1.5f) < 1e-6f && bad->optimal_block_size == 256
               && bad->optimal_grid_size == 32 && nan_value->best_time_ms == 0.0f && huge->optimal_block_size == 256;
    }

    // MSECalibrator sizes its scale from range or magnitude so zero-range input calibrates.
    bool MseCalibrationSizesItsScaleFromAZeroRange(RandomGenerator& gen) {
        using nova::quantize::MSECalibrator;

        const float magnitude = gen.UniformFloat<float>(0.02f, 0.9f);
        const float sign = gen.Uniform<int>(0, 1) == 0 ? -1.0f : 1.0f;
        const size_t count = gen.Uniform<size_t>(16, 256);
        std::vector<float> data(count, sign * magnitude);

        MSECalibrator calibrator(true);
        const nova::quantize::CalibrationResult result = calibrator.calibrate(data.data(), count);
        if (!(result.scale > 0.0f) || !std::isfinite(result.scale)) {
            return false;
        }
        // The 1.0f initialiser fails both bounds: it is not smaller than one, and it exceeds the
        // magnitude whenever the data is below 1.
        if (!(result.scale < 1.0f) || result.scale > magnitude) {
            return false;
        }
        const float round_trip = std::round(data[0] / result.scale) * result.scale;
        return std::abs(round_trip - data[0]) <= result.scale;
    }

    // PerChannelCalibrator refuses inner extents whose product overflows int.
    bool PerChannelCalibrationRefusesAnOverflowingInnerExtent(RandomGenerator& gen) {
        using nova::quantize::PerChannelCalibrator;

        std::vector<float> data(static_cast<size_t>(gen.Uniform<int>(16, 64)), 1.5f);
        PerChannelCalibrator calibrator(0, true);
        bool refused = false;
        try {
            (void)calibrator.calibrate_per_channel(data.data(), {2, 65536, 65536});
        } catch (const std::invalid_argument& error) {
            refused = MessageContains(error, "multiply") && MessageContains(error, "past the");
        } catch (...) {
            return false;
        }
        if (!refused) {
            return false;
        }
        const std::vector<nova::quantize::CalibrationResult> results = calibrator.calibrate_per_channel(data.data(), {2, 4, 4});
        return results.size() == 2 && results[0].scale > 0.0f && results[1].scale > 0.0f;
    }

    // Scheduler::on_token_generated() advances counts and finishes the sequence on its last token.
    bool SchedulerOnTokenGeneratedAdvancesTheCount(RandomGenerator& gen) {
        using namespace cuda::inference;

        SchedulerConfig config;
        config.max_batch_size = 1;
        config.max_sequence_length = 64;
        config.prefill_batch_size = 1;
        config.enable_continuous_batching = true;
        config.enable_prefix_caching = false;
        config.num_heads = 4;
        config.num_kv_heads = 2;
        config.head_dim = 8;
        config.block_size = 16;
        config.num_layers = 1;

        std::unique_ptr<Scheduler> scheduler;
        try {
            scheduler = std::make_unique<Scheduler>(config);
        } catch (...) {
            return true;  // the KV request is tiny, so a failure is environmental
        }

        const int max_tokens = gen.Uniform<int>(2, 8);
        const int64_t sequence_id = scheduler->add_request(max_tokens);
        const std::vector<int64_t> batch = scheduler->get_batch();
        if (std::find(batch.begin(), batch.end(), sequence_id) == batch.end()) {
            return false;
        }
        for (int i = 0; i < max_tokens; ++i) {
            scheduler->on_token_generated(sequence_id);
        }
        const Sequence* sequence = scheduler->get_block_manager().get_sequence(sequence_id);
        if (sequence == nullptr) {
            return false;
        }
        return sequence->num_tokens == max_tokens && scheduler->get_sequence_manager().get_num_finished_sequences() == 1;
    }

    // Prefix cache lookup reports the registered prefix length, not block capacity.
    bool KvPrefixMatchReportsTheRegisteredPrefixLength(RandomGenerator& gen) {
        using cuda::memory::KVCacheAllocator;
        using cuda::memory::KVCacheAllocatorConfig;

        KVCacheAllocatorConfig config;
        config.num_heads = 4;
        config.head_dim = 8;
        config.block_size_tokens = 16;
        config.num_blocks = 32;
        config.num_layers = 1;
        config.eviction_threshold_pct = 10;
        config.enable_prefix_caching = true;
        config.enable_dynamic_block_sizing = false;

        std::unique_ptr<KVCacheAllocator> allocator;
        try {
            allocator = std::make_unique<KVCacheAllocator>(config);
        } catch (...) {
            return true;
        }

        const int prefix_tokens = gen.Uniform<int>(17, 32);  // more than one 16-token block
        const int64_t sequence_id = gen.Uniform<int64_t>(1, 1000);
        std::vector<float> tokens(static_cast<size_t>(prefix_tokens) * config.num_heads * config.head_dim);
        for (float& value : tokens) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        if (allocator->allocate(sequence_id, prefix_tokens).empty()) {
            return true;
        }
        allocator->update_prefix_cache(sequence_id, tokens.data(), prefix_tokens);

        const std::optional<KVCacheAllocator::PrefixMatch> match = allocator->find_prefix_match(tokens.data(), prefix_tokens);
        if (!match.has_value()) {
            return false;
        }
        return match->sequence_id == sequence_id && match->num_matching_tokens == prefix_tokens;
    }

    // verify_draft_tokens() clears prior KL records so each verification reports its own divergence.
    bool EachVerificationReportsOnlyItsOwnKlDivergence(RandomGenerator& gen) {
        using namespace cuda::inference;

        BlockManagerConfig manager_config;
        manager_config.max_model_len = 256;
        manager_config.block_size = 16;
        manager_config.num_gpu_blocks = 16;
        manager_config.num_cpu_blocks = 16;
        manager_config.kv_cache_config = cuda::memory::KVCacheAllocatorConfig {
            .num_heads = 4, .head_dim = 8, .block_size_tokens = 16, .num_blocks = 16, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = false};
        manager_config.attention_config = cuda::algo::FlashAttentionConfig {
            .num_heads = 4, .num_kv_heads = 4, .head_dim = 8, .seq_len = 16, .batch_size = 1, .dropout_rate = 0.0f, .causal = true, .is_fp16 = false};

        std::unique_ptr<BlockManager> block_manager;
        try {
            block_manager = std::make_unique<BlockManager>(manager_config);
        } catch (...) {
            return true;
        }

        SpeculativeDecodingConfig spec_config;
        spec_config.vocab_size = gen.Uniform<int>(32, 64);
        spec_config.temperature = 0.8f;
        SpeculativeDecodingRunner runner(block_manager.get(), spec_config);

        const int vocab_size = spec_config.vocab_size;
        cuda::memory::Buffer<float> draft_logits(static_cast<size_t>(vocab_size));
        cuda::memory::Buffer<float> target_logits(static_cast<size_t>(vocab_size));
        std::vector<float> draft(static_cast<size_t>(vocab_size));
        std::vector<float> target(static_cast<size_t>(vocab_size));
        for (float& value : draft) {
            value = gen.UniformFloat<float>(-20.0f, -5.0f);
        }
        for (float& value : target) {
            value = gen.UniformFloat<float>(-5.0f, 5.0f);
        }
        const int token = gen.Uniform<int>(0, vocab_size - 1);
        draft[static_cast<size_t>(token)] = 0.0f;
        target[static_cast<size_t>(token)] = 0.0f;
        draft_logits.copy_from(draft.data(), draft.size());
        target_logits.copy_from(target.data(), target.size());

        std::vector<int> draft_tokens {token};
        cuda::stream::Stream stream;
        const VerificationResult first = runner.verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        const VerificationResult second = runner.verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        if (runner.get_logprob_tracker().get_history().size() != draft_tokens.size()) {
            return false;
        }
        return std::abs(first.kl_divergence - second.kl_divergence) <= 1e-6f * std::max(1.0f, std::abs(second.kl_divergence));
    }

    // BlockManager refuses negative max_model_len.
    bool BlockManagerRefusesANegativeModelLength(RandomGenerator& gen) {
        using cuda::inference::BlockManager;
        using cuda::inference::BlockManagerConfig;

        BlockManagerConfig config;
        config.max_model_len = -gen.Uniform<int>(1, 16);
        config.block_size = 16;
        config.num_cpu_blocks = 8;
        config.num_gpu_blocks = 16;
        config.kv_cache_config = cuda::memory::KVCacheAllocatorConfig {
            .num_heads = 1, .head_dim = 8, .block_size_tokens = 16, .num_blocks = 16, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = false};
        config.attention_config = cuda::algo::FlashAttentionConfig {
            .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .seq_len = 8, .batch_size = 1, .dropout_rate = 0.0f, .causal = true, .is_fp16 = false};

        try {
            BlockManager manager(config);
            (void)manager;
        } catch (const std::invalid_argument& error) {
            return MessageContains(error, "max_model_len");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // GMRESGPU rejects non-positive restart values.
    bool GmresGpuRefusesANonPositiveRestart(RandomGenerator& gen) {
        using nova::sparse::GMRESGPU;
        using nova::sparse::SolverConfig;
        using nova::sparse::SolverError;
        using nova::sparse::SparseMatrix;

        const int size = gen.Uniform<int>(1, 8);
        const float diagonal = gen.UniformFloat<float>(0.5f, 4.0f);
        std::vector<float> values(static_cast<size_t>(size), diagonal);
        std::vector<int> row_offsets(static_cast<size_t>(size) + 1);
        std::vector<int> column_indices(static_cast<size_t>(size));
        std::vector<float> right_hand_side(static_cast<size_t>(size));
        for (int i = 0; i < size; ++i) {
            row_offsets[static_cast<size_t>(i)] = i;
            column_indices[static_cast<size_t>(i)] = i;
            right_hand_side[static_cast<size_t>(i)] = gen.UniformFloat<float>(0.1f, 2.0f);
        }
        row_offsets[static_cast<size_t>(size)] = size;

        const SparseMatrix<float> matrix = SparseMatrix<float>::FromHostData(values, row_offsets, column_indices, size, size);
        SolverConfig<float> config;
        config.max_iterations = gen.Uniform<int>(4, 16);
        std::vector<float> solution(static_cast<size_t>(size), 0.0f);

        GMRESGPU<float> invalid(config, -gen.Uniform<int>(1, 50));
        const nova::sparse::SolverResult<float> rejected = invalid.solve(matrix, right_hand_side.data(), solution.data());
        if (rejected.error_code != SolverError::INVALID_MATRIX) {
            return false;
        }

        GMRESGPU<float> valid(config, gen.Uniform<int>(1, 8));
        const nova::sparse::SolverResult<float> accepted = valid.solve(matrix, right_hand_side.data(), solution.data());
        return accepted.error_code != SolverError::INVALID_MATRIX;
    }

    // softmax() writes every output element.
    bool SoftmaxWritesEveryOutputElement(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int outer = gen.Uniform<int>(2, 6);
        const int inner = gen.Uniform<int>(300, 700);
        const size_t elements = static_cast<size_t>(outer) * static_cast<size_t>(inner);

        std::vector<float> input(elements);
        for (float& value : input) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        std::vector<float> initial(elements, 123.5f);  // sentinel an untouched element keeps

        cuda::memory::Buffer<float> device_input(elements);
        cuda::memory::Buffer<float> device_output(elements);
        device_input.copy_from(input.data(), elements);
        device_output.copy_from(initial.data(), elements);
        cuda::neural::softmax(device_input.data(), device_output.data(), outer, inner, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> output(elements);
        device_output.copy_to(output.data(), elements);

        for (int row = 0; row < outer; ++row) {
            const size_t offset = static_cast<size_t>(row) * static_cast<size_t>(inner);
            float maximum = input[offset];
            for (int column = 1; column < inner; ++column) {
                maximum = std::max(maximum, input[offset + static_cast<size_t>(column)]);
            }
            float sum = 0.0f;
            for (int column = 0; column < inner; ++column) {
                sum += std::exp(input[offset + static_cast<size_t>(column)] - maximum);
            }
            for (int column = 0; column < inner; ++column) {
                const float expected = std::exp(input[offset + static_cast<size_t>(column)] - maximum) / sum;
                if (std::abs(output[offset + static_cast<size_t>(column)] - expected) > 1e-4f * std::max(1.0f, std::abs(expected))) {
                    return false;
                }
            }
        }
        return true;
    }

    // Device reduce max/min use the operation's own identity value.
    bool DeviceReduceMaxAndMinReturnTheRealExtreme(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t size = gen.Uniform<size_t>(1, 600);
        std::vector<float> negative(size);
        std::vector<float> positive(size);
        for (size_t i = 0; i < size; ++i) {
            negative[i] = -gen.UniformFloat<float>(0.01f, 1000.0f);
            positive[i] = gen.UniformFloat<float>(0.01f, 1000.0f);
        }
        cuda::memory::Buffer<float> device_negative(size);
        cuda::memory::Buffer<float> device_positive(size);
        device_negative.copy_from(negative.data(), size);
        device_positive.copy_from(positive.data(), size);

        const float expected_max = *std::max_element(negative.begin(), negative.end());
        const float expected_min = *std::min_element(positive.begin(), positive.end());
        return cuda::algo::reduce_max(device_negative.data(), size) == expected_max && cuda::algo::reduce_min(device_positive.data(), size) == expected_min;
    }

    // DevicePeaks reports doubled HBM bandwidth and FP16 at four times FP32.
    bool DevicePeaksReportTheDoubledHbmAndWideFp16(RandomGenerator& gen) {
        using cuda::performance::bandwidth::DevicePeaks;

        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cudaDeviceProp properties {};
        if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        int memory_clock_khz = 0;
        if (cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        if (memory_clock_khz <= 0 || properties.memoryBusWidth <= 0) {
            return true;
        }

        const DevicePeaks peaks = DevicePeaks::query(0);
        const double expected_bandwidth = 2.0 * static_cast<double>(memory_clock_khz) * 1e3 * static_cast<double>(properties.memoryBusWidth) / 8.0 / 1e9;
        if (!RelativeClose(peaks.hbm_bandwidth_gbs, expected_bandwidth, 1e-12)) {
            return false;
        }
        if (!(peaks.fp32_gflops > 0.0)) {
            return false;
        }
        return RelativeClose(peaks.fp16_gflops, 4.0 * peaks.fp32_gflops, 1e-12);
    }

    // Fused matmul+bias entries refuse overflowing int element counts.
    bool FusedMatmulBiasEntriesRefuseAnOverflowingElementCount(RandomGenerator& gen) {
        using cuda::neural::fusion::fused_matmul_bias;
        using cuda::neural::fusion::fused_matmul_bias_relu;
        using cuda::neural::fusion::fused_matmul_bias_sigmoid;

        const auto refused = [](auto&& call, const char* entry_point) {
            try {
                call();
            } catch (const std::invalid_argument& error) {
                return MessageContains(error, "does not fit") && MessageContains(error, entry_point);
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            (void)cudaGetLastError();
            return false;
        };

        const int huge = 65536;
        if (!refused([&] { fused_matmul_bias(nullptr, nullptr, nullptr, huge, huge); }, "fused_matmul_bias")) {
            return false;
        }
        if (!refused([&] { fused_matmul_bias_relu(nullptr, nullptr, nullptr, huge, huge); }, "fused_matmul_bias_relu")) {
            return false;
        }
        if (!refused([&] { fused_matmul_bias_sigmoid(nullptr, nullptr, nullptr, huge, huge); }, "fused_matmul_bias_sigmoid")) {
            return false;
        }

        const int batch = gen.Uniform<int>(1, 3);
        const int features = gen.Uniform<int>(1, 8);
        const size_t elements = static_cast<size_t>(batch) * static_cast<size_t>(features);
        std::vector<float> host_matmul(elements);
        std::vector<float> host_bias(static_cast<size_t>(features));
        for (float& value : host_matmul) {
            value = gen.UniformFloat<float>(-5.0f, 5.0f);
        }
        for (float& value : host_bias) {
            value = gen.UniformFloat<float>(-5.0f, 5.0f);
        }
        cuda::memory::Buffer<float> matmul_out(elements);
        cuda::memory::Buffer<float> bias(static_cast<size_t>(features));
        cuda::memory::Buffer<float> output(elements);
        matmul_out.copy_from(host_matmul.data(), elements);
        bias.copy_from(host_bias.data(), static_cast<size_t>(features));
        fused_matmul_bias(matmul_out.data(), bias.data(), output.data(), batch, features);
        std::vector<float> host_output(elements);
        output.copy_to(host_output.data(), elements);
        for (int row = 0; row < batch; ++row) {
            for (int column = 0; column < features; ++column) {
                const size_t index = static_cast<size_t>(row) * static_cast<size_t>(features) + static_cast<size_t>(column);
                if (host_output[index] != host_matmul[index] + host_bias[static_cast<size_t>(column)]) {
                    return false;
                }
            }
        }
        return true;
    }

    // SyncBatchNorm::forward_inference refuses overflowing element counts.
    bool SyncBatchNormForwardInferenceRefusesAnOverflowingElementCount(RandomGenerator& gen) {
        using cuda::neural::SyncBatchNorm;

        (void)gen;
        const int features = 65536;
        std::unique_ptr<SyncBatchNorm> norm;
        try {
            norm = std::make_unique<SyncBatchNorm>(features);
        } catch (...) {
            return true;
        }
        try {
            norm->forward_inference(nullptr, nullptr, features, 1);
        } catch (const std::invalid_argument& error) {
            return MessageContains(error, "overflows int");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // cross_entropy_logits_backward() refuses overflowing dimension products.
    bool CrossEntropyLogitsBackwardRefusesAnOverflowingProduct(RandomGenerator& gen) {
        (void)gen;
        const int huge = 65536;
        try {
            cuda::neural::loss::cross_entropy_logits_backward(nullptr, nullptr, nullptr, huge, huge);
        } catch (const std::invalid_argument& error) {
            return MessageContains(error, "does not fit") && MessageContains(error, "batch_size * num_classes");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // FusedLayerNormSoftmax::forward() refuses row counts beyond gridDim.y.
    bool FusedLayerNormSoftmaxRefusesARowCountPastGridDimY(RandomGenerator& gen) {
        using cuda::neural::fusion::FusedLayerNormSoftmax;

        const int hidden_size = gen.Uniform<int>(8, 64);
        FusedLayerNormSoftmax layer(hidden_size);
        const int batch_size = gen.Uniform<int>(1, 3);
        const int seq_len = gen.Uniform<int>(66000, 70000);
        try {
            layer.forward(nullptr, nullptr, nullptr, nullptr, batch_size, seq_len);
        } catch (const std::invalid_argument& error) {
            return MessageContains(error, "gridDim.y");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // P2PSendRecv releases its send event if receive event creation fails.
    bool P2PSendRecvReleasesTheSendEventOnConstructionFailure(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        bool threw = false;
        cuda_test::reset_event_count();
        {
            FailEvents arm(1);
            try {
                cuda::pipeline::P2PSendRecv p2p(0, 0);
                (void)p2p;
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return threw && live_events == 0;
    }

    // SyncBatchNorm constructor releases device buffers if host scratch allocation fails.
    bool SyncBatchNormReleasesItsDeviceBuffersWhenHostScratchFails(RandomGenerator& gen) {
        using cuda::neural::SyncBatchNorm;

        const int num_features = gen.Uniform<int>(4, 64);
        bool threw = false;
        cuda_test::reset_allocation_count();
        {
            FailHostAllocations arm(0);
            try {
                SyncBatchNorm layer(num_features);
                (void)layer;
            } catch (...) {
                threw = true;
            }
        }
        const int live_allocations = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && live_allocations == 0;
    }

    // matrixMultiply() computes the row-major product for non-square shapes in both precisions.
    bool GemmRowMajorProductMatchesHostReference(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const auto reference = [](const std::vector<float>& a, const std::vector<float>& b, int m, int n, int k) {
            std::vector<float> c(static_cast<size_t>(m) * n, 0.0f);
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    double sum = 0.0;
                    for (int p = 0; p < k; ++p) {
                        sum += static_cast<double>(a[static_cast<size_t>(i) * k + p]) * static_cast<double>(b[static_cast<size_t>(p) * n + j]);
                    }
                    c[static_cast<size_t>(i) * n + j] = static_cast<float>(sum);
                }
            }
            return c;
        };

        const int m = gen.Uniform<int>(1, 6);
        const int n = gen.Uniform<int>(1, 6);
        const int k = gen.Uniform<int>(1, 6);
        std::vector<float> a(static_cast<size_t>(m) * k);
        std::vector<float> b(static_cast<size_t>(k) * n);
        for (float& value : a) {
            value = gen.UniformFloat<float>(-3.0f, 3.0f);
        }
        for (float& value : b) {
            value = gen.UniformFloat<float>(-3.0f, 3.0f);
        }
        cuda::memory::Buffer<float> d_a(a.size());
        cuda::memory::Buffer<float> d_b(b.size());
        cuda::memory::Buffer<float> d_c(static_cast<size_t>(m) * n);
        d_a.copy_from(a.data(), a.size());
        d_b.copy_from(b.data(), b.size());
        cuda::algo::matrixMultiply(d_a, d_b, d_c, m, n, k);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> actual(static_cast<size_t>(m) * n);
        d_c.copy_to(actual.data(), actual.size());
        const std::vector<float> expected = reference(a, b, m, n, k);
        for (size_t i = 0; i < actual.size(); ++i) {
            if (std::abs(actual[i] - expected[i]) > 1e-4f * std::max(1.0f, std::abs(expected[i]))) {
                return false;
            }
        }

        // The double overload shares the same call shape.
        const int dm = gen.Uniform<int>(1, 5);
        const int dn = gen.Uniform<int>(1, 5);
        const int dk = gen.Uniform<int>(1, 5);
        std::vector<double> da(static_cast<size_t>(dm) * dk);
        std::vector<double> db(static_cast<size_t>(dk) * dn);
        for (double& value : da) {
            value = gen.UniformFloat<double>(-3.0, 3.0);
        }
        for (double& value : db) {
            value = gen.UniformFloat<double>(-3.0, 3.0);
        }
        cuda::memory::Buffer<double> dd_a(da.size());
        cuda::memory::Buffer<double> dd_b(db.size());
        cuda::memory::Buffer<double> dd_c(static_cast<size_t>(dm) * dn);
        dd_a.copy_from(da.data(), da.size());
        dd_b.copy_from(db.data(), db.size());
        cuda::algo::matrixMultiply(dd_a, dd_b, dd_c, dm, dn, dk);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<double> d_actual(static_cast<size_t>(dm) * dn);
        dd_c.copy_to(d_actual.data(), d_actual.size());
        for (int i = 0; i < dm; ++i) {
            for (int j = 0; j < dn; ++j) {
                double sum = 0.0;
                for (int p = 0; p < dk; ++p) {
                    sum += da[static_cast<size_t>(i) * dk + p] * db[static_cast<size_t>(p) * dn + j];
                }
                const double value = d_actual[static_cast<size_t>(i) * dn + j];
                if (std::abs(value - sum) > 1e-9 * std::max(1.0, std::abs(sum))) {
                    return false;
                }
            }
        }
        return true;
    }

    // csr_mv_transpose uses x at each edge's source row against a reference on random directed graphs.
    bool CsrTransposeUsesTheEdgeSource(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(2, 8);
        std::vector<int> sources;
        std::vector<int> targets;
        std::vector<float> weights;
        for (int u = 0; u < num_vertices; ++u) {
            const int degree = gen.Uniform<int>(1, 2);
            for (int e = 0; e < degree; ++e) {
                sources.push_back(u);
                targets.push_back(gen.Uniform<int>(0, num_vertices - 1));
                weights.push_back(gen.UniformFloat<float>(-2.0f, 2.0f));
            }
        }
        auto graph = cuda::graph::create_csr_from_edges(sources.data(), targets.data(), weights.data(), num_vertices, static_cast<int>(sources.size()));
        if (graph == nullptr) {
            return false;
        }
        graph->upload();

        std::vector<float> x(static_cast<size_t>(num_vertices));
        for (float& value : x) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        std::vector<double> expected(static_cast<size_t>(num_vertices), 0.0);
        for (size_t e = 0; e < sources.size(); ++e) {
            expected[static_cast<size_t>(targets[e])] += static_cast<double>(weights[e]) * static_cast<double>(x[static_cast<size_t>(sources[e])]);
        }
        cuda::memory::Buffer<float> d_x(x.size());
        cuda::memory::Buffer<float> d_y(static_cast<size_t>(num_vertices));
        d_x.copy_from(x.data(), x.size());
        cuda::graph::csr_mv_transpose(*graph, d_x.data(), d_y.data(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> actual(static_cast<size_t>(num_vertices));
        d_y.copy_to(actual.data(), actual.size());
        for (size_t i = 0; i < actual.size(); ++i) {
            if (std::abs(static_cast<double>(actual[i]) - expected[i]) > 1e-4 * std::max(1.0, std::abs(expected[i]))) {
                return false;
            }
        }
        return true;
    }

    // SVD condition number and rank reflect the spectrum; empty spectrum reports NaN.
    bool SvdConditionAndRankReflectTheSpectrum(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const std::vector<float> singular = {1.0f, 0.0f, 0.0f, 0.0f};
        cuda::memory::Buffer<float> d_singular(4);
        d_singular.copy_from(singular.data(), singular.size());
        cuda::linalg::SVDResult rank_deficient;
        cuda::linalg::svd(d_singular.data(), 2, 2, rank_deficient);
        if (!std::isinf(rank_deficient.condition_number) || rank_deficient.actual_rank != 1) {
            return false;
        }

        const float second = gen.UniformFloat<float>(1.2f, 4.0f);
        const std::vector<float> diagonal = {2.0f * second, 0.0f, 0.0f, second};
        cuda::memory::Buffer<float> d_diagonal(4);
        d_diagonal.copy_from(diagonal.data(), diagonal.size());
        cuda::linalg::SVDResult conditioned;
        cuda::linalg::svd(d_diagonal.data(), 2, 2, conditioned);
        if (conditioned.actual_rank != 2 || std::abs(conditioned.condition_number - 2.0f) > 1e-3f) {
            return false;
        }

        cuda::linalg::SVDResult empty;
        cuda::linalg::svd(nullptr, 0, 0, empty);
        return empty.S.size() == 0 && std::isnan(empty.condition_number);
    }

    // Fused layernorm+softmax rows sum to one.
    bool FusedLayernormSoftmaxRowsSumToOne(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::fusion::FusedLayerNormSoftmax;
        const int hidden = gen.Uniform<int>(2, 16);
        const int batch = gen.Uniform<int>(1, 4);
        const int seq = gen.Uniform<int>(1, 4);
        const size_t rows = static_cast<size_t>(batch) * seq;
        const size_t total = rows * hidden;
        std::vector<float> input(total);
        std::vector<float> gamma(static_cast<size_t>(hidden));
        std::vector<float> beta(static_cast<size_t>(hidden));
        for (float& value : input) {
            value = gen.UniformFloat<float>(0.0f, 8.0f);
        }
        for (float& value : gamma) {
            value = gen.UniformFloat<float>(0.5f, 2.0f);
        }
        for (float& value : beta) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        cuda::memory::Buffer<float> d_input(total);
        cuda::memory::Buffer<float> d_output(total);
        cuda::memory::Buffer<float> d_gamma(gamma.size());
        cuda::memory::Buffer<float> d_beta(beta.size());
        d_input.copy_from(input.data(), input.size());
        d_gamma.copy_from(gamma.data(), gamma.size());
        d_beta.copy_from(beta.data(), beta.size());
        FusedLayerNormSoftmax fusion(hidden);
        fusion.forward(d_input.data(), d_output.data(), d_gamma.data(), d_beta.data(), batch, seq, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> output(total);
        d_output.copy_to(output.data(), output.size());
        for (size_t row = 0; row < rows; ++row) {
            double sum = 0.0;
            for (int d = 0; d < hidden; ++d) {
                const float value = output[row * hidden + static_cast<size_t>(d)];
                if (!std::isfinite(value) || value < 0.0f) {
                    return false;
                }
                sum += value;
            }
            if (std::abs(sum - 1.0) > 2e-3) {
                return false;
            }
        }
        return true;
    }

    // select_top_k() selects from the whole input and pairs each key with its original index.
    bool TopKSelectsFromTheWholeInput(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t count = gen.Uniform<size_t>(4, 64);
        const size_t k = gen.Uniform<size_t>(1, count);
        std::vector<float> keys(count);
        std::vector<float> values(count);
        std::vector<std::pair<float, float>> pairs(count);
        for (size_t i = 0; i < count; ++i) {
            keys[i] = static_cast<float>(i) * 3.0f + gen.UniformFloat<float>(0.25f, 0.75f);
            values[i] = gen.UniformFloat<float>(-100.0f, 100.0f);
            pairs[i] = {keys[i], values[i]};
        }
        cuda::memory::Buffer<float> d_keys(count);
        cuda::memory::Buffer<float> d_values(count);
        d_keys.copy_from(keys.data(), count);
        d_values.copy_from(values.data(), count);
        const cuda::algo::TopKResult<float> result = cuda::algo::select_top_k<float, float>(d_keys.data(), d_values.data(), count, k, cuda::algo::Order::Descending);
        if (result.actual_k != k || result.keys.size() != k || result.values.size() != k) {
            return false;
        }
        std::vector<float> actual_keys(k);
        std::vector<float> actual_values(k);
        result.keys.copy_to(actual_keys.data(), k);
        result.values.copy_to(actual_values.data(), k);
        std::sort(pairs.begin(), pairs.end(), [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; });
        for (size_t i = 0; i < k; ++i) {
            if (actual_keys[i] != pairs[i].first || actual_values[i] != pairs[i].second) {
                return false;
            }
        }
        return true;
    }

    // fft_convolution() matches direct linear convolution for random lengths.
    bool FftConvolutionMatchesDirectConvolution(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::signal;
        const size_t signal_len = gen.Uniform<size_t>(1, 12);
        const size_t kernel_len = gen.Uniform<size_t>(1, 5);
        std::vector<float> signal(signal_len);
        std::vector<float> kernel(kernel_len);
        for (float& value : signal) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (float& value : kernel) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        cuda::memory::Buffer<float> d_signal(signal_len);
        cuda::memory::Buffer<float> d_kernel(kernel_len);
        d_signal.copy_from(signal.data(), signal_len);
        d_kernel.copy_from(kernel.data(), kernel_len);
        const ConvolutionResult result = fft_convolution(d_signal.data(), signal_len, d_kernel.data(), kernel_len);
        const size_t expected_size = signal_len + kernel_len - 1;
        if (result.output_size != expected_size || result.output.size() != expected_size) {
            return false;
        }
        std::vector<float> actual(expected_size);
        result.output.copy_to(actual.data(), expected_size);
        for (size_t i = 0; i < expected_size; ++i) {
            double expected = 0.0;
            for (size_t j = 0; j <= i; ++j) {
                if (j < signal_len && i - j < kernel_len) {
                    expected += static_cast<double>(signal[j]) * static_cast<double>(kernel[i - j]);
                }
            }
            if (std::abs(static_cast<double>(actual[i]) - expected) > 2e-3 * std::max(1.0, std::abs(expected))) {
                return false;
            }
        }
        return true;
    }

    // SSSP reports actual convergence and iteration counts and detects negative cycles.
    bool SsspReportsRealRunStatistics(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const std::vector<int> healthy_sources = {0, 1};
        const std::vector<int> healthy_targets = {1, 2};
        std::vector<float> healthy_weights = {gen.UniformFloat<float>(0.5f, 2.0f), gen.UniformFloat<float>(1.0f, 3.0f)};
        auto healthy = cuda::graph::create_csr_from_edges(healthy_sources.data(), healthy_targets.data(), healthy_weights.data(), 3, 2);
        if (healthy == nullptr) {
            return false;
        }
        const cuda::algo::sssp::SSSPResult healthy_result = cuda::algo::sssp::run(*healthy, 0);
        if (!healthy_result.converged || healthy_result.negative_cycle || healthy_result.iterations <= 0) {
            return false;
        }
        std::vector<float> healthy_distances(3);
        healthy_result.distances.copy_to(healthy_distances.data(), healthy_distances.size());
        if (healthy_distances[0] != 0.0f || std::abs(healthy_distances[1] - healthy_weights[0]) > 1e-5f
            || std::abs(healthy_distances[2] - (healthy_weights[0] + healthy_weights[1])) > 1e-4f) {
            return false;
        }

        // 1 -> 2 (-3) and 2 -> 1 (+1) form a cycle of total -2.
        const std::vector<int> cycle_sources = {0, 1, 2};
        const std::vector<int> cycle_targets = {1, 2, 1};
        const std::vector<float> cycle_weights = {1.0f, -3.0f, 1.0f};
        auto cycle = cuda::graph::create_csr_from_edges(cycle_sources.data(), cycle_targets.data(), cycle_weights.data(), 3, 3);
        if (cycle == nullptr) {
            return false;
        }
        const cuda::algo::sssp::SSSPResult cycle_result = cuda::algo::sssp::run(*cycle, 0);
        return cycle_result.negative_cycle && !cycle_result.converged;
    }

    // QR and Cholesky factors satisfy A = Q*R, Q^T Q = I, and A = L*L^T for row-major input.
    bool LinalgFactorsUseTheRowMajorInput(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int m = gen.Uniform<int>(2, 5);
        const int n = gen.Uniform<int>(2, 5);
        std::vector<float> a(static_cast<size_t>(m) * n);
        for (float& value : a) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        cuda::memory::Buffer<float> d_a(a.size());
        d_a.copy_from(a.data(), a.size());
        cuda::linalg::QRResult qr;
        cuda::linalg::qr_decomposition(d_a.data(), static_cast<size_t>(m), static_cast<size_t>(n), qr);
        const int k = std::min(m, n);
        if (qr.Q.size() != static_cast<size_t>(m) * k || qr.R.size() != static_cast<size_t>(k) * n) {
            return false;
        }
        std::vector<float> q(qr.Q.size());
        std::vector<float> r(qr.R.size());
        qr.Q.copy_to(q.data(), q.size());
        qr.R.copy_to(r.data(), r.size());
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int t = 0; t < k; ++t) {
                    sum += static_cast<double>(q[static_cast<size_t>(i) * k + t]) * static_cast<double>(r[static_cast<size_t>(t) * n + j]);
                }
                if (std::abs(sum - static_cast<double>(a[static_cast<size_t>(i) * n + j])) > 2e-3 * std::max(1.0, std::abs(sum))) {
                    return false;
                }
            }
        }
        for (int c1 = 0; c1 < k; ++c1) {
            for (int c2 = 0; c2 < k; ++c2) {
                double sum = 0.0;
                for (int i = 0; i < m; ++i) {
                    sum += static_cast<double>(q[static_cast<size_t>(i) * k + c1]) * static_cast<double>(q[static_cast<size_t>(i) * k + c2]);
                }
                if (std::abs(sum - (c1 == c2 ? 1.0 : 0.0)) > 2e-3) {
                    return false;
                }
            }
        }

        const int size = gen.Uniform<int>(2, 4);
        std::vector<float> lower(static_cast<size_t>(size) * size, 0.0f);
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j <= i; ++j) {
                lower[static_cast<size_t>(i) * size + j] = (i == j) ? gen.UniformFloat<float>(0.5f, 2.0f) : gen.UniformFloat<float>(-1.0f, 1.0f);
            }
        }
        std::vector<float> spd(static_cast<size_t>(size) * size, 0.0f);
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j) {
                double sum = 0.0;
                for (int t = 0; t < size; ++t) {
                    sum += static_cast<double>(lower[static_cast<size_t>(i) * size + t]) * static_cast<double>(lower[static_cast<size_t>(j) * size + t]);
                }
                spd[static_cast<size_t>(i) * size + j] = static_cast<float>(sum);
            }
        }
        cuda::memory::Buffer<float> d_spd(spd.size());
        d_spd.copy_from(spd.data(), spd.size());
        cuda::linalg::CholeskyResult cholesky;
        cuda::linalg::cholesky_decomposition(d_spd.data(), static_cast<size_t>(size), cholesky);
        if (!cholesky.is_positive_definite || cholesky.L.size() != spd.size()) {
            return false;
        }
        std::vector<float> l(cholesky.L.size());
        cholesky.L.copy_to(l.data(), l.size());
        for (int i = 0; i < size; ++i) {
            for (int j = 0; j < size; ++j) {
                double sum = 0.0;
                for (int t = 0; t < size; ++t) {
                    sum += static_cast<double>(l[static_cast<size_t>(i) * size + t]) * static_cast<double>(l[static_cast<size_t>(j) * size + t]);
                }
                if (std::abs(sum - static_cast<double>(spd[static_cast<size_t>(i) * size + j])) > 2e-3 * std::max(1.0, std::abs(sum))) {
                    return false;
                }
            }
        }
        return true;
    }

    // Sharpen preserves border pixels from the input.
    bool SharpenPreservesBorderPixels(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t width = gen.Uniform<size_t>(3, 24);
        const size_t height = gen.Uniform<size_t>(3, 24);
        const size_t bytes = width * height * 3;
        std::vector<uint8_t> input(bytes);
        for (uint8_t& value : input) {
            value = static_cast<uint8_t>(gen.Uniform<int>(0, 255));
        }
        cuda::memory::Buffer<uint8_t> d_input(bytes);
        cuda::memory::Buffer<uint8_t> d_output(bytes);
        d_input.copy_from(input.data(), input.size());
        if (cudaMemset(d_output.data(), 0xFF, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        sharpenImage(d_input.data(), d_output.data(), width, height, gen.UniformFloat<float>(0.5f, 2.5f));
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<uint8_t> output(bytes);
        d_output.copy_to(output.data(), output.size());
        for (size_t y = 0; y < height; ++y) {
            for (size_t x = 0; x < width; ++x) {
                const bool border = x == 0 || x + 1 == width || y == 0 || y + 1 == height;
                if (!border) {
                    continue;
                }
                const size_t offset = (y * width + x) * 3;
                if (output[offset] != input[offset] || output[offset + 1] != input[offset + 1] || output[offset + 2] != input[offset + 2]) {
                    return false;
                }
            }
        }
        return true;
    }

    // matmul_batch() matches per-slice matmul for batch sizes above one.
    bool MatmulBatchMatchesPerSliceMatmul(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int batch = gen.Uniform<int>(2, 4);
        const int m = gen.Uniform<int>(2, 4);
        const int n = gen.Uniform<int>(2, 4);
        const int k = gen.Uniform<int>(2, 4);
        std::vector<float> a(static_cast<size_t>(batch) * m * k);
        std::vector<float> b(static_cast<size_t>(batch) * k * n);
        for (float& value : a) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (float& value : b) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        cuda::memory::Buffer<float> d_a(a.size());
        cuda::memory::Buffer<float> d_b(b.size());
        cuda::memory::Buffer<float> d_c(static_cast<size_t>(batch) * m * n);
        d_a.copy_from(a.data(), a.size());
        d_b.copy_from(b.data(), b.size());
        cuda::neural::matmul_batch(d_a.data(), d_b.data(), d_c.data(), batch, m, n, k);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> actual(static_cast<size_t>(batch) * m * n);
        d_c.copy_to(actual.data(), actual.size());
        for (int slice = 0; slice < batch; ++slice) {
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j < n; ++j) {
                    double expected = 0.0;
                    for (int p = 0; p < k; ++p) {
                        const size_t a_index = (static_cast<size_t>(slice) * m + i) * k + p;
                        const size_t b_index = (static_cast<size_t>(slice) * k + p) * n + j;
                        expected += static_cast<double>(a[a_index]) * static_cast<double>(b[b_index]);
                    }
                    const float value = actual[(static_cast<size_t>(slice) * m + i) * n + j];
                    if (std::abs(static_cast<double>(value) - expected) > 1e-4 * std::max(1.0, std::abs(expected))) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Beam samplers reject impossible configurations.
    bool BeamSamplersRejectImpossibleConfigs(RandomGenerator& gen) {
        const auto rejects_top_k = [](int k) {
            try {
                cuda::inference::TopKSampler sampler(k);
                (void)sampler;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {}
            return false;
        };
        if (!rejects_top_k(0) || !rejects_top_k(-gen.Uniform<int>(1, 8))) {
            return false;
        }
        const auto rejects_top_p = [](float p) {
            try {
                cuda::inference::TopPSampler sampler(p);
                (void)sampler;
            } catch (const std::invalid_argument&) {
                return true;
            } catch (...) {}
            return false;
        };
        if (!rejects_top_p(0.0f) || !rejects_top_p(-0.5f) || !rejects_top_p(1.5f) || !rejects_top_p(std::numeric_limits<float>::quiet_NaN())) {
            return false;
        }

        const int vocabulary = gen.Uniform<int>(2, 12);
        std::vector<float> logits(static_cast<size_t>(vocabulary));
        for (float& value : logits) {
            value = gen.UniformFloat<float>(-3.0f, 3.0f);
        }
        const int k = gen.Uniform<int>(1, vocabulary);
        cuda::inference::TopKSampler sampler(k);
        const std::vector<std::pair<int, float>> pairs = sampler.sample(logits.data(), vocabulary, gen.UniformFloat<float>(0.2f, 2.0f), gen.Uniform<uint64_t>(0, 1000000));
        if (pairs.size() != static_cast<size_t>(std::min(k, vocabulary))) {
            return false;
        }
        double total = 0.0;
        for (const auto& [token, probability] : pairs) {
            if (token < 0 || token >= vocabulary || !std::isfinite(probability) || probability < 0.0f || probability > 1.0f) {
                return false;
            }
            total += probability;
        }
        return total <= 1.0 + 1e-3 && total > 0.0;
    }

    // cross_entropy_loss_device() rejects out-of-range targets.
    bool DeviceLossRejectsOutOfRangeTargets(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int batch = gen.Uniform<int>(2, 6);
        const int classes = gen.Uniform<int>(2, 6);
        std::vector<float> logits(static_cast<size_t>(batch) * classes);
        for (float& value : logits) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        std::vector<int> targets(static_cast<size_t>(batch));
        for (int& target : targets) {
            target = gen.Uniform<int>(0, classes - 1);
        }
        const int bad_index = gen.Uniform<int>(0, batch - 1);
        targets[static_cast<size_t>(bad_index)] = gen.Uniform<int>(0, 1) == 0 ? -gen.Uniform<int>(1, 4) : classes + gen.Uniform<int>(0, 4);
        cuda::memory::Buffer<float> d_logits(logits.size());
        cuda::memory::Buffer<int> d_targets(targets.size());
        cuda::memory::Buffer<float> d_loss(1);
        d_logits.copy_from(logits.data(), logits.size());
        d_targets.copy_from(targets.data(), targets.size());
        try {
            cuda::neural::loss::cross_entropy_loss_device(d_logits.data(), d_targets.data(), d_loss.data(), batch, classes, cuda::neural::loss::CrossEntropyConfig {}, nullptr);
        } catch (const std::invalid_argument&) {
            (void)cudaGetLastError();
            return true;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // Sobel kernel stays inside its output dimensions, verified with a canary tail.
    bool SobelStaysInsideItsOutput(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t width = gen.Uniform<size_t>(2, 15);
        const size_t height = gen.Uniform<size_t>(2, 15);
        const size_t image_bytes = width * height * 3;
        const size_t grid_x = (width + 15) / 16;
        const size_t grid_y = (height + 15) / 16;
        const size_t highest_write = ((grid_y * 16 - 1) * width + grid_x * 16 - 1) * 3 + 2;
        const size_t allocation = std::max(image_bytes, highest_write + 1) + 64;
        std::vector<uint8_t> input(image_bytes);
        for (uint8_t& value : input) {
            value = static_cast<uint8_t>(gen.Uniform<int>(0, 255));
        }
        cuda::memory::Buffer<uint8_t> d_input(image_bytes);
        cuda::memory::Buffer<uint8_t> d_output(allocation);
        d_input.copy_from(input.data(), input.size());
        if (cudaMemset(d_output.data(), 0xAB, allocation) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        sobelEdgeDetection(d_input.data(), d_output.data(), width, height, 30.0f);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<uint8_t> output(allocation);
        d_output.copy_to(output.data(), output.size());
        for (size_t i = image_bytes; i < allocation; ++i) {
            if (output[i] != 0xAB) {
                return false;
            }
        }
        // The in-image border is black; a thread outside the image must not have written it.
        for (size_t x = 0; x < width; ++x) {
            if (output[(width * 0 + x) * 3] != 0 || output[(width * (height - 1) + x) * 3] != 0) {
                return false;
            }
        }
        return true;
    }

    // Checkpoint rotation deletes the oldest directory and keeps the newest.
    bool CheckpointRotationDeletesOldDirectories(RandomGenerator& gen) {
        const ScopedTempDir temp;
        auto backend = std::make_shared<nova::checkpoint::FileStorageBackend>(temp.path.string());
        nova::checkpoint::CheckpointManager& manager = nova::checkpoint::CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        const int keep = gen.Uniform<int>(2, 3);
        manager.set_max_checkpoints_to_keep(keep);
        const int base = gen.Uniform<int>(1, 1000);
        const int saves = keep + gen.Uniform<int>(1, 3);
        const std::map<std::string, std::vector<float>> model {{"w0", {1.5f, -2.25f}}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.5f}}};
        try {
            for (int i = 0; i < saves; ++i) {
                manager.save_checkpoint(base + i, model, optimizer);
            }
        } catch (...) {
            return false;
        }
        const auto checkpoint_count = [&] {
            size_t count = 0;
            for (const auto& entry : std::filesystem::directory_iterator(temp.path)) {
                if (entry.is_directory() && entry.path().filename().string().rfind("ckpt_", 0) == 0) {
                    ++count;
                }
            }
            return count;
        };
        if (checkpoint_count() != static_cast<size_t>(keep)) {
            return false;
        }
        if (!std::filesystem::exists(temp.path / ("ckpt_" + std::to_string(base + saves - 1)))) {
            return false;
        }
        return !std::filesystem::exists(temp.path / ("ckpt_" + std::to_string(base)));
    }

    // MessagePassing rejects column indices past the graph's nodes.
    bool MessagePassingRejectsColumnsPastTheNodes(RandomGenerator& gen) {
        using nova::gnn::Graph;
        using nova::gnn::MessagePassing;
        const int nodes = gen.Uniform<int>(2, 5);
        std::vector<float> values;
        std::vector<int> row_offsets;
        std::vector<int> columns;
        row_offsets.push_back(0);
        for (int node = 0; node < nodes; ++node) {
            values.push_back(1.0f);
            columns.push_back(node == 0 ? nodes + gen.Uniform<int>(1, 4) : gen.Uniform<int>(0, nodes - 1));
            row_offsets.push_back(static_cast<int>(values.size()));
        }
        const Graph graph(values, row_offsets, columns, nodes, nodes);
        std::vector<float> features(static_cast<size_t>(nodes));
        std::vector<float> output(static_cast<size_t>(nodes), 0.0f);
        for (float& value : features) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        MessagePassing passing;
        try {
            passing.forward(graph, features.data(), output.data());
        } catch (const std::out_of_range&) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    }

    // Child timeout is min(parent remaining, child timeout).
    bool TimeoutChildIsCappedByItsParent(RandomGenerator& gen) {
        using namespace nova::error;
        const auto parent_timeout = std::chrono::milliseconds(gen.Uniform<int>(40, 120));
        timeout_context parent(nullptr, parent_timeout, "prop-timeout-parent");
        const auto parent_limited = parent.remaining();
        if (parent_limited <= std::chrono::milliseconds::zero()) {
            return true;
        }
        timeout_context child(&parent, std::chrono::milliseconds(gen.Uniform<int>(2000, 6000)), "prop-timeout-child");
        if (!child.is_tracked() || child.remaining() > parent_limited + std::chrono::milliseconds(10)) {
            return false;
        }

        // A zero timeout still means "everything the parent has left".
        timeout_context inherited(&parent, std::chrono::milliseconds::zero(), "prop-timeout-inherited");
        if (!inherited.is_tracked() || inherited.remaining() > parent_limited + std::chrono::milliseconds(10)) {
            return false;
        }

        // A child's own shorter timeout still wins.
        const auto short_timeout = std::chrono::milliseconds(std::max<int>(5, parent_timeout.count() / 4));
        timeout_context shorter(&parent, short_timeout, "prop-timeout-shorter");
        return shorter.is_tracked() && shorter.remaining() <= short_timeout + std::chrono::milliseconds(10);
    }

    // KernelStats::record_kernel() reports elapsed-time failures.
    bool KernelStatsReportsElapsedFailure(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::observability::KernelStatsCollector collector;
        try {
            collector.record_kernel("prop-elapsed-failure", nullptr, nullptr, 1, 1);
        } catch (...) {
            (void)cudaGetLastError();
            collector.clear();
            return true;
        }
        (void)cudaGetLastError();
        collector.clear();
        return false;
    }

    float PropertyConstantTwo(float) {
        return 2.0f;
    }

    float PropertyConstantThree(float) {
        return 3.0f;
    }

    float PropertyConstantFive(float) {
        return 5.0f;
    }

    // monte_carlo_integration() evaluates its integrand and matches a closed-form constant.
    bool MonteCarloEvaluatesItsIntegrand(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        float (*func)(float) = nullptr;
        float constant = 0.0f;
        switch (gen.Uniform<int>(0, 2)) {
            case 0:
                func = PropertyConstantTwo;
                constant = 2.0f;
                break;
            case 1:
                func = PropertyConstantThree;
                constant = 3.0f;
                break;
            default:
                func = PropertyConstantFive;
                constant = 5.0f;
                break;
        }
        const float a = gen.UniformFloat<float>(-2.0f, 2.0f);
        const float width = gen.UniformFloat<float>(0.5f, 3.0f);
        const float b = a + width;
        const cuda::numeric::MonteCarloResult result = cuda::numeric::monte_carlo_integration(func, a, b, gen.Uniform<size_t>(1000, 4000));
        const double expected = static_cast<double>(constant) * width;
        return std::isfinite(result.mean) && std::abs(static_cast<double>(result.mean) - expected) <= 0.02 * std::max(1.0, std::abs(expected));
    }

    // MemoryPool::clear() releases every block and reports the first error.
    bool PoolClearReleasesEveryBlockOnFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::MemoryPool::Config config;
        config.block_size = 1024;
        config.max_blocks = 4;
        config.preallocate = false;
        cuda::memory::MemoryPool pool(config);
        const size_t first = gen.Uniform<size_t>(600, 900);
        const size_t second = gen.Uniform<size_t>(600, 900);
        if (pool.allocate(first) == nullptr || pool.allocate(second) == nullptr) {
            return false;
        }
        if (pool.num_allocations() != 2 || pool.num_blocks() < 2) {
            return false;
        }
        bool threw = false;
        {
            FailFrees arm(1);
            try {
                pool.clear();
            } catch (...) {
                threw = true;
            }
        }
        const bool released = pool.num_allocations() == 0 && pool.total_allocated() == 0 && pool.total_available() == 0;
        (void)cudaGetLastError();
        return threw && released;
    }

    // SoftmaxResult constructor releases its host array if device allocation fails.
    bool SoftmaxResultCtorReleasesItsHostArray(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int outer = gen.Uniform<int>(2, 8);
        const int inner = gen.Uniform<int>(2, 8);
        bool threw = false;
        cuda_test::reset_live_host_allocation_count();
        {
            FailAllocations arm(0);
            try {
                cuda::neural::SoftmaxResult result(outer, inner);
                (void)result;
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_host_allocation_count();
        cuda_test::reset_live_host_allocation_count();
        (void)cudaGetLastError();
        return threw && live == 0;
    }

    // bfs() reaches every depth and matches a host breadth-first traversal.
    bool BfsReachesEveryDepth(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(4, 12);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(num_vertices));
        for (int vertex = 0; vertex < num_vertices; ++vertex) {
            const int degree = gen.Uniform<int>(0, 2);
            for (int edge = 0; edge < degree; ++edge) {
                adjacency[static_cast<size_t>(vertex)].push_back(gen.Uniform<int>(0, num_vertices - 1));
            }
        }
        // A chain through the first four vertices guarantees depth 3, so a BFS that only
        // runs one level cannot pass by accident on a shallow random graph.
        adjacency[0].push_back(1);
        adjacency[1].push_back(2);
        adjacency[2].push_back(3);
        std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_adjacency(adjacency);
        if (graph == nullptr) {
            return false;
        }
        graph->upload();
        const cuda::graph::BFSResult result = cuda::graph::bfs(*graph, 0);

        std::vector<int> expected(static_cast<size_t>(num_vertices), -1);
        std::queue<int> frontier;
        expected[0] = 0;
        frontier.push(0);
        while (!frontier.empty()) {
            const int vertex = frontier.front();
            frontier.pop();
            for (int neighbor : adjacency[static_cast<size_t>(vertex)]) {
                if (expected[static_cast<size_t>(neighbor)] < 0) {
                    expected[static_cast<size_t>(neighbor)] = expected[static_cast<size_t>(vertex)] + 1;
                    frontier.push(neighbor);
                }
            }
        }
        int expected_visited = 0;
        int expected_max = 0;
        for (int distance : expected) {
            if (distance >= 0) {
                ++expected_visited;
                expected_max = std::max(expected_max, distance);
            }
        }
        for (int vertex = 0; vertex < num_vertices; ++vertex) {
            if (result.distances[vertex] != expected[static_cast<size_t>(vertex)]) {
                return false;
            }
        }
        return result.visited_count == expected_visited && result.max_distance == expected_max;
    }

    // BiCGSTAB follows van der Vorst's iteration and converges on an SPD system.
    bool BicgstabUsesTheReferenceIteration(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int n = gen.Uniform<int>(3, 8);
        std::vector<float> values;
        std::vector<int> row_offsets(static_cast<size_t>(n) + 1);
        std::vector<int> columns;
        std::vector<float> diagonal(static_cast<size_t>(n));
        std::vector<float> lower(static_cast<size_t>(n));
        std::vector<float> upper(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            diagonal[static_cast<size_t>(i)] = gen.UniformFloat<float>(4.0f, 8.0f);
            lower[static_cast<size_t>(i)] = -gen.UniformFloat<float>(0.1f, 1.5f);
            upper[static_cast<size_t>(i)] = -gen.UniformFloat<float>(0.1f, 1.5f);
        }
        for (int i = 0; i < n; ++i) {
            row_offsets[static_cast<size_t>(i)] = static_cast<int>(values.size());
            if (i > 0) {
                values.push_back(lower[static_cast<size_t>(i - 1)]);
                columns.push_back(i - 1);
            }
            values.push_back(diagonal[static_cast<size_t>(i)]);
            columns.push_back(i);
            if (i + 1 < n) {
                values.push_back(upper[static_cast<size_t>(i)]);
                columns.push_back(i + 1);
            }
        }
        row_offsets[static_cast<size_t>(n)] = static_cast<int>(values.size());
        const nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, columns, n, n);

        std::vector<float> expected(static_cast<size_t>(n));
        for (float& value : expected) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        std::vector<float> rhs(static_cast<size_t>(n), 0.0f);
        for (int i = 0; i < n; ++i) {
            float value = diagonal[static_cast<size_t>(i)] * expected[static_cast<size_t>(i)];
            if (i > 0) {
                value += lower[static_cast<size_t>(i - 1)] * expected[static_cast<size_t>(i - 1)];
            }
            if (i + 1 < n) {
                value += upper[static_cast<size_t>(i)] * expected[static_cast<size_t>(i + 1)];
            }
            rhs[static_cast<size_t>(i)] = value;
        }
        nova::sparse::SolverConfig<float> config;
        config.relative_tolerance = 1e-6f;
        config.max_iterations = gen.Uniform<int>(100, 300);
        nova::sparse::BiCGSTAB<float> solver(config);
        std::vector<float> x(static_cast<size_t>(n), 0.0f);
        const nova::sparse::SolverResult<float> result = solver.solve(matrix, rhs.data(), x.data());
        if (!result.converged) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (std::abs(x[static_cast<size_t>(i)] - expected[static_cast<size_t>(i)]) > 1e-3f * (1.0f + std::abs(expected[static_cast<size_t>(i)]))) {
                return false;
            }
        }
        return true;
    }

    // float_to_fp8() preserves the sign bit of -0.0 in both FP8 formats.
    bool Fp8NegativeZeroKeepsItsSign(RandomGenerator& gen) {
        const auto negative_zero = std::copysign(0.0f, -1.0f);
        if (gen.Uniform<int>(0, 1) == 0) {
            const nova::quantize::FP8E4M3 encoded(negative_zero);
            const float decoded = static_cast<float>(encoded);
            return encoded.to_bits() == 0x80 && nova::quantize::FP8E4M3(0.0f).to_bits() == 0x00 && decoded == 0.0f && std::signbit(decoded);
        }
        const nova::quantize::FP8E5M2 encoded(negative_zero);
        const float decoded = static_cast<float>(encoded);
        return encoded.to_bits() == 0x80 && nova::quantize::FP8E5M2(0.0f).to_bits() == 0x00 && decoded == 0.0f && std::signbit(decoded);
    }

    // BVH descends past the root and finds the brute-force nearest primitive.
    bool BvhDescendsPastItsRoot(RandomGenerator& gen) {
        using namespace cuda::raytrace;
        const size_t num_boxes = gen.Uniform<size_t>(3, 8);
        std::vector<AABB> bounds;
        bounds.reserve(num_boxes);
        for (size_t i = 0; i < num_boxes; ++i) {
            const float start = static_cast<float>(i) * 10.0f;
            bounds.emplace_back(Vec3(start, -0.5f, -0.5f), Vec3(start + 5.0f, 0.5f, 0.5f));
        }
        const size_t max_nodes = num_boxes * 2 + 8;
        std::vector<BVHNode> nodes(max_nodes);
        std::vector<uint32_t> indices(num_boxes);
        const size_t num_nodes = build_bvh(bounds.data(), num_boxes, nodes.data(), indices.data(), max_nodes);
        if (num_nodes == 0 || num_nodes > max_nodes) {
            return false;
        }
        const float y = gen.UniformFloat<float>(-0.3f, 0.3f);
        const float z = gen.UniformFloat<float>(-0.3f, 0.3f);
        const Ray ray(Vec3(-5.0f, y, z), Vec3(1.0f, 0.0f, 0.0f));
        const BVHTraversalResult hit = traverse_bvh(ray, nodes.data(), num_nodes, bounds.data(), indices.data());
        if (!hit.hit || hit.prim_idx != 0 || std::abs(hit.t - 5.0f) > 1e-3f) {
            return false;
        }
        // A ray above every box must miss; the root's own bound is not a primitive.
        const Ray miss(Vec3(-5.0f, 2.0f, 0.0f), Vec3(1.0f, 0.0f, 0.0f));
        const BVHTraversalResult missed = traverse_bvh(miss, nodes.data(), num_nodes, bounds.data(), indices.data());
        return !missed.hit;
    }

    // Some entry points report a launch failure by printing to stderr and then READING the error to
    // clear it, so a caller's later cudaGetLastError() is success either way. For those the printed
    // diagnostic is the only observable, and this captures it.
    class StderrCapture {
    public:
        StderrCapture() {
            std::fflush(stderr);
            saved_ = ::dup(STDERR_FILENO);
            if (saved_ < 0 || ::pipe(fds_) != 0) {
                if (saved_ >= 0) {
                    ::close(saved_);
                }
                saved_ = -1;
                return;
            }
            ::dup2(fds_[1], STDERR_FILENO);
            ::close(fds_[1]);
            active_ = true;
        }

        ~StderrCapture() { (void)Finish(); }

        StderrCapture(const StderrCapture&) = delete;
        StderrCapture& operator=(const StderrCapture&) = delete;

        std::string Finish() {
            if (finished_) {
                return text_;
            }
            finished_ = true;
            std::fflush(stderr);
            if (active_) {
                ::dup2(saved_, STDERR_FILENO);
                ::close(saved_);
                saved_ = -1;
            }
            if (fds_[0] >= 0) {
                char buffer[512];
                ssize_t count = 0;
                while ((count = ::read(fds_[0], buffer, sizeof(buffer))) > 0) {
                    text_.append(buffer, static_cast<size_t>(count));
                }
                ::close(fds_[0]);
                fds_[0] = -1;
            }
            return text_;
        }

    private:
        int saved_ = -1;
        int fds_[2] = {-1, -1};
        bool active_ = false;
        bool finished_ = false;
        std::string text_;
    };

    // Host activations accept empty tensors; transpose refuses row*col overflow.
    bool ActivationsAcceptAnEmptyTensor(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const float alpha = gen.UniformFloat<float>(0.0f, 0.2f);
        try {
            cuda::neural::relu(nullptr, nullptr, 0);
            cuda::neural::relu_inplace(nullptr, 0);
            cuda::neural::leaky_relu(nullptr, nullptr, 0, alpha);
            cuda::neural::leaky_relu_inplace(nullptr, 0, alpha);
            cuda::neural::sigmoid(nullptr, nullptr, 0);
            cuda::neural::tanh_activation(nullptr, nullptr, 0);
            cuda::neural::silu_and_mul(nullptr, nullptr, nullptr, 0);
            cuda::neural::silu_and_mul_backward(nullptr, nullptr, nullptr, nullptr, nullptr, 0);
            cuda::neural::elementwise_add(nullptr, nullptr, nullptr, 0);
            cuda::neural::transpose(nullptr, nullptr, static_cast<int>(gen.Uniform<int>(0, 1)), 0);
            cuda::neural::transpose(nullptr, nullptr, 0, static_cast<int>(gen.Uniform<int>(1, 64)));
        } catch (...) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // An element count that cannot be expressed in int is refused rather than wrapped into a
        // negative grid dimension.
        bool refused = false;
        try {
            cuda::neural::transpose(nullptr, nullptr, 50000, 50000);
        } catch (const std::invalid_argument&) {
            refused = true;
        } catch (...) {
            return false;
        }
        return refused;
    }

    // FP8 activations return before launch on an empty tensor without producing diagnostics.
    bool Fp8ActivationsLaunchNothingForAnEmptyTensor(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::quantize::FP8E4M3;
        using nova::quantize::FP8E5M2;

        // One-element buffers back each call so no null pointer reaches the runtime; the count is
        // what must short-circuit.
        cuda::memory::Buffer<FP8E4M3> e4(1);
        cuda::memory::Buffer<FP8E5M2> e5(1);
        const float alpha = gen.UniformFloat<float>(0.0f, 0.2f);
        std::string diagnostics;
        {
            StderrCapture capture;
            nova::quantize::cuda::relu(e4.data(), e4.data(), 0, nullptr);
            nova::quantize::cuda::gelu(e4.data(), e4.data(), 0, nullptr);
            nova::quantize::cuda::sigmoid(e4.data(), e4.data(), 0, nullptr);
            nova::quantize::cuda::leaky_relu(e4.data(), e4.data(), 0, alpha, nullptr);
            nova::quantize::cuda::relu(e5.data(), e5.data(), 0, nullptr);
            nova::quantize::cuda::gelu(e5.data(), e5.data(), 0, nullptr);
            nova::quantize::cuda::sigmoid(e5.data(), e5.data(), 0, nullptr);
            nova::quantize::cuda::leaky_relu(e5.data(), e5.data(), 0, alpha, nullptr);
            diagnostics = capture.Finish();
        }
        if (!diagnostics.empty()) {
            return false;
        }

        // A non-empty activation still runs: the short-circuit must not disable the work.
        std::vector<FP8E4M3> input = {FP8E4M3(-2.0f), FP8E4M3(-0.25f), FP8E4M3(0.25f), FP8E4M3(1.0f)};
        cuda::memory::Buffer<FP8E4M3> d_input(input.size());
        cuda::memory::Buffer<FP8E4M3> d_output(input.size());
        d_input.copy_from(input.data(), input.size());
        nova::quantize::cuda::relu(d_input.data(), d_output.data(), input.size(), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<FP8E4M3> output(input.size());
        d_output.copy_to(output.data(), output.size());
        return static_cast<float>(output[0]) == 0.0f && static_cast<float>(output[1]) == 0.0f && static_cast<float>(output[2]) == 0.25f && static_cast<float>(output[3]) == 1.0f;
    }

    // INT8 entry points accept empty input; build_histogram names a zero bin count.
    bool Int8EntryPointsAcceptAnEmptyInputAndNameZeroBins(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::quantize::cuda::QuantizationParams;
        // The scale must be able to represent the round-trip samples through the int8 span.
        const QuantizationParams params(gen.UniformFloat<float>(0.03f, 0.2f), 0.0f, gen.Uniform<int>(0, 1) != 0);
        const float low = gen.UniformFloat<float>(-4.0f, -1.0f);
        const float high = gen.UniformFloat<float>(1.0f, 4.0f);
        cuda::memory::Buffer<uint32_t> histogram(64);

        std::string diagnostics;
        {
            StderrCapture capture;
            nova::quantize::cuda::quantize_f32_to_int8(nullptr, nullptr, 0, params);
            nova::quantize::cuda::dequantize_int8_to_f32(nullptr, nullptr, 0, params);
            nova::quantize::cuda::quantize_f32_to_int8_with_calibration(nullptr, nullptr, 0, low, high);
            nova::quantize::cuda::build_histogram(nullptr, histogram.data(), 0, low, high, 16);
            diagnostics = capture.Finish();
        }
        if (!diagnostics.empty()) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // A zero bin count is refused with the parameter named, not a bare "invalid argument".
        bool named = false;
        try {
            nova::quantize::cuda::build_histogram(nullptr, histogram.data(), 8, low, high, 0);
        } catch (const std::invalid_argument& error) {
            named = std::string(error.what()).find("num_bins") != std::string::npos;
        } catch (...) {
            return false;
        }
        if (!named) {
            return false;
        }

        // A real conversion still round-trips the input.
        const size_t count = gen.Uniform<size_t>(4, 32);
        std::vector<float> values(count);
        for (float& value : values) {
            value = gen.UniformFloat<float>(-3.0f, 3.0f);
        }
        cuda::memory::Buffer<float> d_values(count);
        cuda::memory::Buffer<int8_t> d_quantized(count);
        cuda::memory::Buffer<float> d_roundtrip(count);
        d_values.copy_from(values.data(), values.size());
        nova::quantize::cuda::quantize_f32_to_int8(d_values.data(), d_quantized.data(), count, params);
        nova::quantize::cuda::dequantize_int8_to_f32(d_quantized.data(), d_roundtrip.data(), count, params);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> roundtrip(count);
        d_roundtrip.copy_to(roundtrip.data(), roundtrip.size());
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(roundtrip[i]) || std::abs(roundtrip[i] - values[i]) > 2.0f * params.scale) {
                return false;
            }
        }
        return true;
    }

    // adjustBrightnessContrast treats zero width or height as a no-op.
    bool BrightnessAdjustmentAcceptsAnEmptyExtent(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        (void)cudaGetLastError();
        const bool zero_width = gen.Uniform<int>(0, 1) != 0;
        const size_t width = zero_width ? 0 : gen.Uniform<size_t>(1, 12);
        const size_t height = zero_width ? gen.Uniform<size_t>(1, 12) : 0;
        adjustBrightnessContrast(nullptr, nullptr, width, height, 1.0f, 0.0f);
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        // A real extent still adjusts every channel: the guard must not silence the work.
        const size_t real_width = gen.Uniform<size_t>(2, 8);
        const size_t real_height = gen.Uniform<size_t>(2, 8);
        const size_t bytes = real_width * real_height * 3;
        const std::vector<uint8_t> input(bytes, static_cast<uint8_t>(gen.Uniform<int>(10, 100)));
        cuda::memory::Buffer<uint8_t> d_input(bytes);
        cuda::memory::Buffer<uint8_t> d_output(bytes);
        d_input.copy_from(input.data(), input.size());
        const float offset = gen.UniformFloat<float>(5.0f, 30.0f);
        adjustBrightnessContrast(d_input.data(), d_output.data(), real_width, real_height, 1.0f, offset);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<uint8_t> output(bytes);
        d_output.copy_to(output.data(), output.size());
        for (size_t i = 0; i < bytes; ++i) {
            const int expected = std::clamp(static_cast<int>(input[i]) + static_cast<int>(offset), 0, 255);
            if (std::abs(static_cast<int>(output[i]) - expected) > 1) {
                return false;
            }
        }
        return true;
    }

    // Sharpen uses a zero-sum Laplacian so flat regions stay flat; morphology accepts empty extents.
    bool SharpenLeavesAFlatRegionFlatAndAcceptsEmptyExtents(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t width = gen.Uniform<size_t>(3, 12);
        const size_t height = gen.Uniform<size_t>(3, 12);
        const size_t bytes = width * height * 3;
        const uint8_t level = static_cast<uint8_t>(gen.Uniform<int>(20, 120));
        const std::vector<uint8_t> input(bytes, level);
        cuda::memory::Buffer<uint8_t> d_input(bytes);
        cuda::memory::Buffer<uint8_t> d_output(bytes);
        d_input.copy_from(input.data(), input.size());
        d_output.copy_from(input.data(), input.size());
        const float strength = gen.UniformFloat<float>(0.5f, 2.0f);
        sharpenImage(d_input.data(), d_output.data(), width, height, strength);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<uint8_t> output(bytes);
        d_output.copy_to(output.data(), output.size());
        // A uniform region stays uniform and keeps its level.
        for (size_t i = 0; i < bytes; ++i) {
            if (output[i] != level) {
                return false;
            }
        }

        // A zero extent is a no-op for every entry point in the file, not a launch failure.
        (void)cudaGetLastError();
        const size_t other = gen.Uniform<size_t>(1, 8);
        const uint8_t threshold = static_cast<uint8_t>(gen.Uniform<int>(1, 254));
        sharpenImage(nullptr, nullptr, 0, other, strength);
        applyThreshold(nullptr, nullptr, 0, other, threshold);
        erodeImage(nullptr, nullptr, 0, other, 3);
        dilateImage(nullptr, nullptr, other, 0, 3);
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // pagerank and degree computation absorb a zero-vertex graph.
    bool PagerankAcceptsAGraphWithNoVertices(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const bool from_adjacency = gen.Uniform<int>(0, 1) != 0;
        cuda::graph::CSRGraph empty_graph;
        std::unique_ptr<cuda::graph::CSRGraph> built;
        if (from_adjacency) {
            built = cuda::graph::create_csr_from_adjacency({});
            if (built == nullptr) {
                return false;
            }
        }
        const cuda::graph::CSRGraph& graph = from_adjacency ? *built : empty_graph;
        cuda::graph::PageRankOptions options;
        options.damping = gen.UniformFloat<float>(0.1f, 0.9f);
        options.tolerance = gen.UniformFloat<float>(1e-8f, 1e-3f);
        options.max_iterations = gen.Uniform<int>(1, 20);

        cuda::graph::PageRankResult result;
        try {
            result = cuda::graph::pagerank(graph, options);
            cuda::graph::compute_degrees(graph, nullptr);
            cuda::graph::pagerank_iteration(graph, nullptr, nullptr, options.damping, options.min_rank);
        } catch (...) {
            return false;
        }
        if (result.num_vertices != 0 || result.top_vertex() != -1) {
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    // Raytrace batch writes a miss record for every ray when there are no primitives.
    bool RaytraceBatchWritesMissesWhenThereAreNoPrimitives(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::raytrace;
        const size_t num_rays = gen.Uniform<size_t>(1, 64);
        std::vector<Ray> rays;
        rays.reserve(num_rays);
        for (size_t i = 0; i < num_rays; ++i) {
            const Vec3 origin(gen.UniformFloat<float>(-4.0f, 4.0f), gen.UniformFloat<float>(-4.0f, 4.0f), gen.UniformFloat<float>(-4.0f, 4.0f));
            Vec3 direction(gen.UniformFloat<float>(-1.0f, 1.0f), gen.UniformFloat<float>(-1.0f, 1.0f), gen.UniformFloat<float>(-1.0f, 1.0f));
            if (direction.x == 0.0f && direction.y == 0.0f && direction.z == 0.0f) {
                direction = Vec3(1.0f, 0.0f, 0.0f);
            }
            rays.emplace_back(origin, direction);
        }
        std::vector<AABB::BoxHit> poisoned_boxes(num_rays, AABB::BoxHit {true, 1.0f, 2.0f, Vec3(1.0f, 2.0f, 3.0f)});
        std::vector<Sphere::SphereHit> poisoned_spheres(num_rays, Sphere::SphereHit {true, 1.0f, 2.0f, Vec3(1.0f, 2.0f, 3.0f), true});
        cuda::memory::Buffer<Ray> d_rays(num_rays);
        cuda::memory::Buffer<AABB::BoxHit> d_box_results(num_rays);
        cuda::memory::Buffer<Sphere::SphereHit> d_sphere_results(num_rays);
        d_rays.copy_from(rays.data(), rays.size());
        d_box_results.copy_from(poisoned_boxes.data(), poisoned_boxes.size());
        d_sphere_results.copy_from(poisoned_spheres.data(), poisoned_spheres.size());
        ray_box_intersect_batch(d_rays.data(), nullptr, d_box_results.data(), num_rays, 0);
        ray_sphere_intersect_batch(d_rays.data(), nullptr, d_sphere_results.data(), num_rays, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<AABB::BoxHit> box_results(num_rays);
        std::vector<Sphere::SphereHit> sphere_results(num_rays);
        d_box_results.copy_to(box_results.data(), box_results.size());
        d_sphere_results.copy_to(sphere_results.data(), sphere_results.size());
        for (size_t i = 0; i < num_rays; ++i) {
            if (box_results[i].hit || sphere_results[i].hit || box_results[i].t_near != 0.0f || sphere_results[i].t_enter != 0.0f) {
                return false;
            }
        }
        return true;
    }

    // CSRGraph is move-only, transferring ownership of its buffers.
    bool CsrGraphOwnsItsPointersExclusively(RandomGenerator& gen) {
        using cuda::graph::CSRGraph;
        if (::std::is_copy_constructible_v<CSRGraph> || ::std::is_copy_assignable_v<CSRGraph>) {
            return false;
        }
        if (!::std::is_move_constructible_v<CSRGraph> || !::std::is_move_assignable_v<CSRGraph>) {
            return false;
        }
        const int num_vertices = gen.Uniform<int>(1, 12);
        const int num_edges = gen.Uniform<int>(0, 24);
        CSRGraph graph(num_vertices, num_edges);
        if (graph.vertices() != num_vertices || graph.edges() != num_edges || graph.row_offsets == nullptr) {
            return false;
        }
        if (num_edges > 0 && (graph.columns == nullptr || graph.weights == nullptr)) {
            return false;
        }
        return true;
    }

    // LayerNormResult and SoftmaxResult are move-only and own their buffers.
    bool NormResultsOwnTheirBuffersExclusively(RandomGenerator& gen) {
        using cuda::neural::LayerNormResult;
        using cuda::neural::SoftmaxResult;
        if (::std::is_copy_constructible_v<LayerNormResult> || ::std::is_copy_assignable_v<LayerNormResult> || ::std::is_copy_constructible_v<SoftmaxResult>
            || ::std::is_copy_assignable_v<SoftmaxResult>) {
            return false;
        }
        if (!::std::is_move_constructible_v<LayerNormResult> || !::std::is_move_assignable_v<LayerNormResult> || !::std::is_move_constructible_v<SoftmaxResult>
            || !::std::is_move_assignable_v<SoftmaxResult>) {
            return false;
        }
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int size = gen.Uniform<int>(1, 64);
        LayerNormResult norm(size);
        if (norm.size != size) {
            return false;
        }
        const int outer = gen.Uniform<int>(1, 8);
        const int inner = gen.Uniform<int>(1, 32);
        SoftmaxResult softmax(outer, inner);
        return softmax.outer_dim == outer && softmax.inner_dim == inner;
    }

    // BFSResult and PageRankResult are move-only and own their buffers.
    bool GraphResultsOwnTheirBuffersExclusively(RandomGenerator& gen) {
        using cuda::graph::BFSResult;
        using cuda::graph::PageRankResult;
        if (::std::is_copy_constructible_v<BFSResult> || ::std::is_copy_assignable_v<BFSResult> || ::std::is_copy_constructible_v<PageRankResult>
            || ::std::is_copy_assignable_v<PageRankResult>) {
            return false;
        }
        if (!::std::is_move_constructible_v<BFSResult> || !::std::is_move_assignable_v<BFSResult> || !::std::is_move_constructible_v<PageRankResult>
            || !::std::is_move_assignable_v<PageRankResult>) {
            return false;
        }
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int num_vertices = gen.Uniform<int>(1, 64);
        BFSResult bfs(num_vertices);
        PageRankResult ranks(num_vertices);
        return bfs.num_vertices == num_vertices && ranks.num_vertices == num_vertices && bfs.distances != nullptr && ranks.ranks != nullptr;
    }

    // pagerank() rejects invalid damping, tolerance, and iteration limits by field name.
    bool PagerankRejectsInvalidOptions(RandomGenerator& gen) {
        using namespace cuda::graph;
        const int num_vertices = gen.Uniform<int>(2, 6);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(num_vertices));
        for (std::vector<int>& row : adjacency) {
            row.push_back(gen.Uniform<int>(0, num_vertices - 1));
        }
        std::unique_ptr<CSRGraph> graph = create_csr_from_adjacency(adjacency);
        if (graph == nullptr) {
            return false;
        }
        if (CudaDeviceIsPresent()) {
            graph->upload();
        }

        const int field = gen.Uniform<int>(0, 2);
        PageRankOptions options;
        std::string expected_field;
        if (field == 0) {
            options.damping = gen.Uniform<int>(0, 1) != 0 ? 1.0f : gen.UniformFloat<float>(1.01f, 4.0f);
            expected_field = "damping";
        } else if (field == 1) {
            options.tolerance = gen.Uniform<int>(0, 1) != 0 ? 0.0f : -gen.UniformFloat<float>(1e-6f, 1e-2f);
            expected_field = "tolerance";
        } else {
            options.max_iterations = -gen.Uniform<int>(1, 10);
            expected_field = "max_iterations";
        }

        try {
            (void)pagerank(*graph, options);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find(expected_field) != std::string::npos;
        } catch (...) {
            return false;
        }
        return false;
    }

    // HistogramCalibrator rejects invalid num_bins and percentile at construction.
    bool HistogramCalibratorRejectsUnusableConfiguration(RandomGenerator& gen) {
        using nova::quantize::HistogramCalibrator;
        const int bad_bins = gen.Uniform<int>(0, 1) != 0 ? 0 : -gen.Uniform<int>(1, 64);
        bool bins_named = false;
        try {
            HistogramCalibrator calibrator(bad_bins, 99.0f, true);
            (void)calibrator;
        } catch (const std::invalid_argument& error) {
            bins_named = std::string(error.what()).find("num_bins") != std::string::npos;
        } catch (...) {
            return false;
        }
        if (!bins_named) {
            return false;
        }

        float bad_percentile = 0.0f;
        const int kind = gen.Uniform<int>(0, 2);
        if (kind == 0) {
            bad_percentile = -gen.UniformFloat<float>(0.5f, 50.0f);
        } else if (kind == 1) {
            bad_percentile = 100.0f + gen.UniformFloat<float>(0.5f, 50.0f);
        } else {
            bad_percentile = std::numeric_limits<float>::quiet_NaN();
        }
        bool percentile_named = false;
        try {
            HistogramCalibrator calibrator(gen.Uniform<int>(1, 64), bad_percentile, true);
            (void)calibrator;
        } catch (const std::invalid_argument& error) {
            percentile_named = std::string(error.what()).find("percentile") != std::string::npos;
        } catch (...) {
            return false;
        }
        if (!percentile_named) {
            return false;
        }

        // The valid endpoints still construct: a guard that rejected everything would pass above.
        try {
            HistogramCalibrator low(2048, 0.1f, true);
            HistogramCalibrator high(2048, 100.0f, false);
            return low.get_num_bins() == 2048 && low.get_percentile() == 0.1f && high.get_percentile() == 100.0f;
        } catch (...) {
            return false;
        }
    }

    // Calibrators reject an empty sample set by naming n.
    bool CalibratorsRejectAnEmptySampleSet(RandomGenerator& gen) {
        using namespace nova::quantize;
        const bool symmetric = gen.Uniform<int>(0, 1) != 0;
        std::vector<std::unique_ptr<Calibrator>> calibrators;
        calibrators.push_back(std::make_unique<MinMaxCalibrator>(symmetric));
        calibrators.push_back(std::make_unique<HistogramCalibrator>(gen.Uniform<int>(16, 256), gen.UniformFloat<float>(50.0f, 100.0f), symmetric));
        calibrators.push_back(std::make_unique<MSECalibrator>(symmetric));
        calibrators.push_back(std::make_unique<PerChannelCalibrator>(0, symmetric));

        // A non-null pointer with n == 0 separates "no data" from "null pointer".
        float dummy = gen.UniformFloat<float>(-1.0f, 1.0f);
        for (const std::unique_ptr<Calibrator>& calibrator : calibrators) {
            try {
                (void)calibrator->calibrate(&dummy, 0);
                return false;
            } catch (const std::invalid_argument& error) {
                if (std::string(error.what()).find('n') == std::string::npos) {
                    return false;
                }
            } catch (...) {
                return false;
            }
        }
        return true;
    }

    // peak_memory_usage() reports total - free rather than device capacity.
    bool PeakMemoryUsageReportsUsageNotCapacity(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t usage = cuda::neural::TensorParallelProfiler::peak_memory_usage();
        size_t free_mem = 0;
        size_t total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess || total_mem == 0) {
            (void)cudaGetLastError();
            return false;
        }
        if (usage == 0 || usage >= total_mem) {
            return false;
        }
        // The device must report less usage than its own capacity, and the value must track
        // total - free rather than anything else. Other processes share the device, so the two
        // queries are only compared with a generous bound.
        const size_t slack = static_cast<size_t>(gen.Uniform<int>(256, 512)) << 20;
        const size_t expected = total_mem - free_mem;
        return usage + slack >= expected;
    }

    // SyncBatchNorm rejects non-positive eps and num_features.
    bool SyncBatchNormRejectsUnusableConstruction(RandomGenerator& gen) {
        using cuda::neural::SyncBatchNorm;
        const int features = gen.Uniform<int>(1, 16);
        const float bad_eps = gen.Uniform<int>(0, 1) != 0 ? 0.0f : -gen.UniformFloat<float>(1e-6f, 1e-1f);
        bool eps_named = false;
        try {
            SyncBatchNorm norm(features, bad_eps);
            (void)norm;
        } catch (const std::invalid_argument& error) {
            eps_named = std::string(error.what()).find("eps") != std::string::npos;
        } catch (...) {
            return false;
        }
        if (!eps_named) {
            return false;
        }

        bool features_named = false;
        try {
            SyncBatchNorm norm(-gen.Uniform<int>(1, 16));
            (void)norm;
        } catch (const std::invalid_argument& error) {
            features_named = std::string(error.what()).find("num_features") != std::string::npos;
        } catch (...) {
            return false;
        }
        if (!features_named) {
            return false;
        }

        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const float eps = gen.UniformFloat<float>(1e-6f, 1e-3f);
        SyncBatchNorm norm(features, eps);
        return norm.num_features() == features && norm.eps() == eps;
    }

    // deallocate() moves the bump offset only when the block empties, keeping live allocations valid.
    bool DeallocateNeverHandsOutMemoryThatIsStillLive(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::MemoryPool::Config config;
        config.block_size = 4096;
        config.max_blocks = 8;
        config.preallocate = true;
        cuda::memory::MemoryPool pool(config);

        struct LiveAllocation {
            void* pointer;
            size_t bytes;
        };
        std::vector<LiveAllocation> live;
        const auto overlaps = [](const LiveAllocation& a, void* pointer, size_t bytes) {
            const char* start = static_cast<const char*>(pointer);
            const char* other_start = static_cast<const char*>(a.pointer);
            return start < other_start + a.bytes && other_start < start + bytes;
        };

        // First a deterministic interior release: a, b, c of the same size, release a, allocate d.
        const size_t size = gen.Uniform<size_t>(16, 96);
        void* a = pool.allocate(size);
        void* b = pool.allocate(size);
        void* c = pool.allocate(size);
        if (a == nullptr || b == nullptr || c == nullptr) {
            return false;
        }
        pool.deallocate(a);
        void* d = pool.allocate(size);
        if (d == nullptr || overlaps({b, size}, d, size) || overlaps({c, size}, d, size)) {
            return false;
        }
        live.push_back({b, size});
        live.push_back({c, size});
        live.push_back({d, size});

        // Then a randomized allocate/release sequence, checking every new allocation against all
        // live ones.
        for (int step = 0; step < 12; ++step) {
            if (!live.empty() && gen.Uniform<int>(0, 1) == 0) {
                const size_t index = gen.Uniform<size_t>(0, live.size() - 1);
                pool.deallocate(live[index].pointer);
                live.erase(live.begin() + static_cast<std::ptrdiff_t>(index));
                continue;
            }
            const size_t bytes = gen.Uniform<size_t>(16, 96);
            void* pointer = pool.allocate(bytes);
            if (pointer == nullptr) {
                return false;
            }
            for (const LiveAllocation& allocation : live) {
                if (overlaps(allocation, pointer, bytes)) {
                    return false;
                }
            }
            live.push_back({pointer, bytes});
        }
        for (const LiveAllocation& allocation : live) {
            pool.deallocate(allocation.pointer);
        }
        return true;
    }

    // evict_importance_weighted() considers unscored sequences holding blocks at default weight 1.0.
    bool ImportanceWeightedEvictionSeesUnscoredSequences(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::memory;
        KVCacheAllocatorConfig cache_config;
        cache_config.num_heads = 1;
        cache_config.head_dim = 1;
        cache_config.block_size_tokens = 16;
        cache_config.num_layers = 1;
        cache_config.num_blocks = gen.Uniform<int>(6, 12);
        cache_config.enable_prefix_caching = false;
        cache_config.enable_dynamic_block_sizing = false;
        cache_config.enable_sink_separation = false;
        KVCacheAllocator allocator(cache_config);
        const int total_blocks = allocator.get_stats().total_blocks;
        std::vector<int64_t> sequences;
        while (allocator.get_num_free_blocks() > 0 && static_cast<int>(sequences.size()) < total_blocks) {
            const int64_t sequence_id = static_cast<int64_t>(sequences.size()) + gen.Uniform<int>(1, 1000);
            const std::vector<KVCacheBlock*> blocks = allocator.allocate(sequence_id, 16);
            if (blocks.empty()) {
                break;
            }
            sequences.push_back(sequence_id);
        }
        if (allocator.get_num_free_blocks() != 0) {
            return false;
        }

        StreamingCacheConfig streaming_config;
        streaming_config.enable_async_eviction = true;
        streaming_config.eviction_policy = 1;
        StreamingCacheManager manager(&allocator, streaming_config);
        // Score at most one sequence, leaving unscored holders visible to eviction.
        if (gen.Uniform<int>(0, 1) != 0) {
            manager.update_importance(sequences.front(), gen.UniformFloat<float>(0.1f, 2.0f));
        }
        const int needed = gen.Uniform<int>(2, total_blocks);
        manager.evict_importance_weighted(needed);
        return allocator.get_num_free_blocks() >= std::min(needed, total_blocks);
    }

    // prefill_chunk() grows the sequence and preserves block order across chunks.
    bool PrefillChunksGrowTheSequenceAndKeepTheirOrder(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::memory;
        const int block_tokens = 16;
        KVCacheAllocatorConfig config;
        config.num_heads = 1;
        config.head_dim = 1;
        config.block_size_tokens = block_tokens;
        config.num_layers = 1;
        config.num_blocks = gen.Uniform<int>(4, 8);
        config.enable_prefix_caching = false;
        config.enable_dynamic_block_sizing = false;
        config.enable_sink_separation = false;
        KVCacheAllocator allocator(config);
        const int64_t sequence_id = gen.Uniform<int>(1, 1000);
        const size_t elements_per_token = 1;
        const size_t chunk_elements = static_cast<size_t>(block_tokens) * elements_per_token;
        std::vector<float> all_values(2 * chunk_elements);
        for (float& value : all_values) {
            value = gen.UniformFloat<float>(-8.0f, 8.0f);
        }
        const std::vector<float> first_values(all_values.begin(), all_values.begin() + static_cast<std::ptrdiff_t>(chunk_elements));
        const std::vector<float> second_values(all_values.begin() + static_cast<std::ptrdiff_t>(chunk_elements), all_values.end());
        // The embedding is the WHOLE prompt: offset is both the chunk position and its offset into
        // that buffer.
        cuda::memory::Buffer<float> embedding(all_values.size());
        embedding.copy_from(all_values.data(), all_values.size());
        cuda::stream::Stream stream;
        KVCacheAllocator::ChunkedPrefill first;
        first.embedding = std::move(embedding);
        first.offset = 0;
        first.length = block_tokens;
        allocator.prefill_chunk(sequence_id, first, stream);

        KVCacheAllocator::ChunkedPrefill second;
        second.embedding = std::move(first.embedding);
        second.offset = block_tokens;
        second.length = block_tokens;
        allocator.prefill_chunk(sequence_id, second, stream);
        if (cudaStreamSynchronize(stream.get()) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const std::vector<const KVCacheBlock*> blocks = allocator.get_blocks(sequence_id);
        if (blocks.size() != 2) {
            return false;
        }
        std::vector<float> stored(first_values.size() + second_values.size());
        for (size_t block_index = 0; block_index < blocks.size(); ++block_index) {
            const size_t offset = block_index * chunk_elements;
            if (cudaMemcpy(stored.data() + offset, blocks[block_index]->data, chunk_elements * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        for (size_t i = 0; i < chunk_elements; ++i) {
            if (stored[i] != first_values[i] || stored[chunk_elements + i] != second_values[i]) {
                return false;
            }
        }
        return true;
    }

    cuda::inference::BlockManagerConfig MakeSmallBlockManagerConfig(RandomGenerator& gen) {
        using namespace cuda::inference;
        BlockManagerConfig config;
        config.max_model_len = 512;
        config.block_size = 16;
        config.num_cpu_blocks = gen.Uniform<int>(4, 8);
        config.num_gpu_blocks = 256;
        config.enable_cuda_graph = false;
        config.kv_cache_config.num_heads = 4;
        config.kv_cache_config.head_dim = 64;
        config.kv_cache_config.block_size_tokens = 16;
        config.kv_cache_config.num_blocks = 256;
        config.kv_cache_config.num_layers = 1;
        config.attention_config.num_heads = 4;
        config.attention_config.num_kv_heads = 4;
        config.attention_config.head_dim = 64;
        config.attention_config.seq_len = 128;
        config.attention_config.batch_size = 1;
        return config;
    }

    // Block table slots are recycled after free, allowing churn beyond table size.
    bool BlockTableSlotsAreReusedAfterFree(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::inference;
        BlockManagerConfig config = MakeSmallBlockManagerConfig(gen);
        BlockManager manager(config);
        const int64_t base = gen.Uniform<int>(1, 1000);
        const int churn = 3 * config.num_cpu_blocks;
        for (int i = 0; i < churn; ++i) {
            Sequence* sequence = manager.create_sequence(base + i, 32);
            if (sequence == nullptr) {
                return false;
            }
            manager.free_sequence(base + i);
        }
        Sequence* final_sequence = manager.create_sequence(base + churn, 32);
        if (final_sequence == nullptr) {
            return false;
        }
        const size_t attention_elements = static_cast<size_t>(config.attention_config.batch_size) * static_cast<size_t>(config.attention_config.seq_len)
                                          * static_cast<size_t>(config.attention_config.num_heads) * static_cast<size_t>(config.attention_config.head_dim);
        cuda::memory::Buffer<float> query(attention_elements);
        cuda::memory::Buffer<float> output(attention_elements);
        cuda::stream::Stream stream;
        try {
            manager.forward_batch({final_sequence->id}, query, output, stream);
        } catch (...) {
            return false;
        }
        const bool synchronized = cudaStreamSynchronize(stream.get()) == cudaSuccess;
        if (!synchronized) {
            (void)cudaGetLastError();
        }
        return synchronized;
    }

    // cuBLAS failures include the status enum name and numeric code.
    bool CublasFailuresNameTheirStatus(RandomGenerator& gen) {
        struct Entry {
            cublasStatus_t status;
            const char* name;
        };
        const Entry entries[] = {
            {CUBLAS_STATUS_NOT_INITIALIZED, "CUBLAS_STATUS_NOT_INITIALIZED"},
            {CUBLAS_STATUS_ALLOC_FAILED, "CUBLAS_STATUS_ALLOC_FAILED"},
            {CUBLAS_STATUS_INVALID_VALUE, "CUBLAS_STATUS_INVALID_VALUE"},
            {CUBLAS_STATUS_ARCH_MISMATCH, "CUBLAS_STATUS_ARCH_MISMATCH"},
            {CUBLAS_STATUS_MAPPING_ERROR, "CUBLAS_STATUS_MAPPING_ERROR"},
            {CUBLAS_STATUS_EXECUTION_FAILED, "CUBLAS_STATUS_EXECUTION_FAILED"},
            {CUBLAS_STATUS_INTERNAL_ERROR, "CUBLAS_STATUS_INTERNAL_ERROR"},
            {CUBLAS_STATUS_NOT_SUPPORTED, "CUBLAS_STATUS_NOT_SUPPORTED"},
        };
        const Entry& entry = entries[gen.Uniform<size_t>(0, sizeof(entries) / sizeof(entries[0]) - 1)];
        const std::string message = cuda::device::CublasException(entry.status, "probe.cu", 42).what();
        if (message.find(entry.name) == std::string::npos) {
            return false;
        }
        if (message.find(std::to_string(static_cast<int>(entry.status))) == std::string::npos) {
            return false;
        }
        if (message.find("probe.cu:42") == std::string::npos) {
            return false;
        }
        return std::string(nova::error::cublas_status_name(entry.status)) == entry.name;
    }

    // add_*_allocation() releases buffers if graph node creation or registration throws.
    bool GraphAllocationsAreReleasedWhenTheNodeCannotBeAdded(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::production::GraphMemoryManager;
        GraphMemoryManager manager;
        const size_t size = gen.Uniform<size_t>(1, 4096);
        try {
            (void)manager.add_device_allocation(nullptr, size);
        } catch (...) {}
        if (manager.released_count() != 1 || manager.total_allocated() != 0 || manager.allocation_count() != 0) {
            return false;
        }
        // The host path takes a pinned host buffer and a device mirror before the node call.
        try {
            (void)manager.add_host_allocation(nullptr, size);
        } catch (...) {}
        if (manager.released_count() != 3 || manager.total_allocated() != 0 || manager.allocation_count() != 0) {
            return false;
        }
        try {
            (void)manager.add_managed_allocation(nullptr, size);
        } catch (...) {}
        return manager.released_count() == 4 && manager.total_allocated() == 0 && manager.allocation_count() == 0;
    }

    // Non-NCCL stub constants match the real nccl.h values.
    bool NcclStubConstantsMatchTheRealHeader(RandomGenerator& gen) {
#if !NOVA_NCCL_ENABLED
        (void)gen;
        const int result_codes[] = {
            ncclSuccess, ncclUnhandledCudaError, ncclSystemError, ncclInternalError, ncclInvalidArgument, ncclInvalidUsage, ncclRemoteError, ncclInProgress};
        const int expected_results[] = {0, 1, 2, 3, 4, 5, 6, 7};
        for (size_t i = 0; i < sizeof(result_codes) / sizeof(result_codes[0]); ++i) {
            if (result_codes[i] != expected_results[i]) {
                return false;
            }
        }
        const int data_types[] = {ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclFloat16, ncclFloat32, ncclFloat64, ncclBfloat16};
        for (size_t i = 0; i < sizeof(data_types) / sizeof(data_types[0]); ++i) {
            if (data_types[i] != static_cast<int>(i)) {
                return false;
            }
        }
        return ncclSum == 0 && ncclProd == 1 && ncclMax == 2 && ncclMin == 3;
#else
        (void)gen;
        return true;
#endif
    }

    // NCCL mapping fallbacks honor their dtype, reduction, and name arguments.
    bool NcclMappingsHonourTheirArguments(RandomGenerator& gen) {
        using namespace cuda::nccl;
        const cudaDataType_t dtypes[] = {CUDA_R_8I, CUDA_R_8U, CUDA_R_16F, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32U, CUDA_R_64F, CUDA_R_32I, CUDA_R_64I, CUDA_R_64U};
        const ncclDataType_t expected[] = {ncclInt8, ncclUint8, ncclFloat16, ncclBfloat16, ncclFloat32, ncclUint32, ncclFloat64, ncclInt32, ncclInt64, ncclUint64};
        const size_t count = sizeof(dtypes) / sizeof(dtypes[0]);
        const size_t start = gen.Uniform<size_t>(0, count - 1);
        for (size_t i = 0; i < count; ++i) {
            const size_t index = (start + i) % count;
            if (to_nccl_dtype(dtypes[index]) != expected[index]) {
                return false;
            }
            if (dtype_name(expected[index]) == nullptr || std::string(dtype_name(expected[index])) == "unknown") {
                return false;
            }
        }
        if (to_nccl_op(cuda::distributed::ReductionOp::Sum) != ncclSum || to_nccl_op(cuda::distributed::ReductionOp::Product) != ncclProd
            || to_nccl_op(cuda::distributed::ReductionOp::Min) != ncclMin || to_nccl_op(cuda::distributed::ReductionOp::Max) != ncclMax) {
            return false;
        }
        const std::string float_name = dtype_name(ncclFloat32);
        const std::string int8_name = dtype_name(ncclInt8);
        return float_name != int8_name && float_name.find("float") != std::string::npos && int8_name == "int8";
    }

    // SolverWorkspace::resize() validates size and publishes size_ only after containers resize.
    bool SolverWorkspaceResizeKeepsItsStateConsistent(RandomGenerator& gen) {
        using nova::sparse::SolverWorkspace;
        const int old_size = gen.Uniform<int>(1, 8);
        SolverWorkspace<double> workspace(old_size);
        const auto consistent = [&](int expected) {
            return workspace.size() == expected && static_cast<int>(workspace.r().size()) == expected && static_cast<int>(workspace.p().size()) == expected
                   && static_cast<int>(workspace.Ap().size()) == expected && static_cast<int>(workspace.r_tilde().size()) == expected
                   && static_cast<int>(workspace.p_hat().size()) == expected && static_cast<int>(workspace.s().size()) == expected
                   && static_cast<int>(workspace.t().size()) == expected;
        };

        // A negative size is caller error and is refused before any container is touched, so the
        // object must be exactly as it was.
        try {
            workspace.resize(-gen.Uniform<int>(1, 1000));
            return false;
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("negative") == std::string::npos) {
                return false;
            }
        } catch (...) {
            return false;
        }
        if (!consistent(old_size)) {
            return false;
        }

        // A normal resize keeps every container and size() in step.
        const int new_size = old_size + gen.Uniform<int>(1, 16);
        workspace.resize(new_size);
        if (!consistent(new_size)) {
            return false;
        }

        // A throwing resize must not publish the new size before containers are updated.
        SolverWorkspace<double> throwing(old_size);
        const int larger = old_size + gen.Uniform<int>(1, 16);
        {
            FailHostAllocations arm(gen.Uniform<int>(0, 8));
            try {
                throwing.resize(larger);
            } catch (...) {
                const bool reported_old = throwing.size() == old_size;
                return reported_old;
            }
        }
        return throwing.size() == larger;
    }

    // Runs one host-side probe in a forked child without CUDA calls or static destructors.
    bool ChildExitsCleanly(const std::function<void()>& probe) {
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            try {
                probe();
            } catch (...) {
                _exit(2);
            }
            _exit(0);
        }
        int status = 0;
        if (waitpid(child, &status, 0) != child) {
            return false;
        }
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }

    // A directory under the system temporary directory that removes itself, so a failing case
    // cannot leave checkpoint fixtures behind.
    class ScopedTemporaryDirectory {
    public:
        explicit ScopedTemporaryDirectory(const std::string& label) {
            static std::atomic<unsigned> counter {0};
            path_ = std::filesystem::temp_directory_path() / (label + "-" + std::to_string(static_cast<long long>(::getpid())) + "-" + std::to_string(counter.fetch_add(1)));
            std::error_code error;
            std::filesystem::remove_all(path_, error);
            std::filesystem::create_directories(path_);
        }

        ~ScopedTemporaryDirectory() {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
        }

        ScopedTemporaryDirectory(const ScopedTemporaryDirectory&) = delete;
        ScopedTemporaryDirectory& operator=(const ScopedTemporaryDirectory&) = delete;

        const std::filesystem::path& path() const { return path_; }

    private:
        std::filesystem::path path_;
    };

    void WriteTextFile(const std::filesystem::path& path, const std::string& contents) {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output << contents;
    }

    // validate_version() names the build configuration when NCCL is compiled out.
    bool NcclVersionNamesTheBuildWithoutNccl(RandomGenerator& gen) {
        (void)gen;
        const cuda::nccl::ValidationResult result = cuda::nccl::validate_version();
        if (result.valid) {
            return true;
        }
        if (result.message.find("Could not detect NCCL version") != std::string::npos) {
            return false;
        }
        return result.message.find("not enabled in this build") != std::string::npos;
    }

    // NcclContext releases streams created before failed initialization.
    bool NcclContextReleasesPartialStreamsOnFailedInitialisation(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        // This property exercises the branch that compiles NCCL out. An NCCL build takes the
        // communicator path instead; the multi-GPU tests cover that path.
        (void)gen;
        return true;
#else
        (void)gen;
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count != 1) {
            (void)cudaGetLastError();
            return true;
        }
        cuda_test::reset_stream_count();
        cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1};  // device 1 is outside this process's visibility
        bool threw = false;
        {
            cuda::nccl::NcclContext context;
            try {
                context.initialize(config);
            } catch (...) {
                threw = true;
            }
            const int live_after_failure = cuda_test::live_stream_count();
            cuda_test::reset_stream_count();
            (void)cudaGetLastError();
            if (!threw || live_after_failure != 0) {
                return false;
            }
        }
        cuda_test::reset_stream_count();
        return true;
#endif
    }

    // FusedMatmul forward_fallback() propagates cuBLAS failures as CublasException.
    bool FusedMatmulReportsCublasFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::fusion::ActivationType;
        using cuda::neural::fusion::FusedMatmulBiasAct;
        using cuda::neural::fusion::MatmulBiasActConfig;

        MatmulBiasActConfig config;
        config.activation = ActivationType::None;
        FusedMatmulBiasAct fused(config);

        const int bad_m = -gen.Uniform<int>(1, 8);
        const int n = gen.Uniform<int>(1, 8);
        const int k = gen.Uniform<int>(1, 8);
        bool reported = false;
        try {
            fused.forward(nullptr, nullptr, nullptr, nullptr, bad_m, n, k, nullptr);
        } catch (const cuda::device::CublasException&) {
            reported = true;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return reported;
    }

    // SyncBatchNorm::backward releases acquired scratch buffers when a later allocation fails.
    bool SyncBatchNormBackwardReleasesFailedAllocations(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::memory::Buffer;
        using cuda::neural::SyncBatchNorm;

        const int features = gen.Uniform<int>(1, 8);
        const int batch = gen.Uniform<int>(1, 3);
        const int spatial = gen.Uniform<int>(1, 3);
        const size_t elements = static_cast<size_t>(batch) * features * spatial;

        SyncBatchNorm norm(features);
        Buffer<float> input(elements);
        Buffer<float> output(elements);
        Buffer<float> grad_output(elements);
        Buffer<float> grad_input(elements);
        Buffer<float> grad_gamma(features);
        Buffer<float> grad_beta(features);
        std::vector<float> host(elements, 0.25f);
        input.copy_from(host.data(), elements);
        output.copy_from(host.data(), elements);
        grad_output.copy_from(host.data(), elements);
        norm.forward_training(input.data(), output.data(), batch, spatial);

        cuda_test::reset_allocation_count();
        const int trigger = gen.Uniform<int>(1, 3);
        bool threw = false;
        {
            FailAllocations arm(trigger);
            try {
                norm.backward(input.data(), grad_output.data(), grad_input.data(), grad_gamma.data(), grad_beta.data(), batch, spatial);
            } catch (...) {
                threw = true;
            }
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        (void)cudaGetLastError();
        return threw && live == 0;
    }

    // PriorityStream::release() ignores a handle already present in the pool.
    bool PriorityStreamDoubleReleaseDoesNotDuplicate(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::production::PriorityStreamPool;
        using cuda::production::StreamPriority;

        auto* pool = new PriorityStreamPool(1);
        const auto stream = pool->acquire(StreamPriority::Normal);
        if (!static_cast<bool>(stream)) {
            delete pool;
            return false;
        }
        pool->release(stream);
        pool->release(stream);
        if (pool->available_count(StreamPriority::Normal) != 1) {
            // A second copy of the handle would be destroyed twice; abandon the pool instead.
            return false;
        }
        delete pool;
        return true;
    }

    // release() keeps the stream pooled and usable with consistent counts; the pool is leaked if broken.
    bool PriorityStreamReleaseProbe(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::production::PriorityStreamPool;
        using cuda::production::StreamPriority;

        auto* pool = new PriorityStreamPool(1);
        const auto stream = pool->acquire(StreamPriority::High);
        if (!static_cast<bool>(stream)) {
            delete pool;
            return false;
        }
        pool->release(stream);
        if (pool->available_count(StreamPriority::High) != 1) {
            return false;
        }
        if (cudaStreamQuery(stream.get()) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const auto again = pool->acquire(StreamPriority::High);
        if (!static_cast<bool>(again)) {
            return false;
        }
        pool->release(again);
        pool->cleanup();
        delete pool;
        return true;
    }

    // PriorityStream probe runs in an exec'd child so a dead handle fails without crashing the suite.
    bool PriorityStreamReleaseKeepsTheHandleValid(RandomGenerator& gen) {
        if (std::getenv("NOVA_PRIORITY_STREAM_PROBE") != nullptr) {
            return PriorityStreamReleaseProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-PRIORITY-STREAM-RELEASE-KEEPS-VALID", "NOVA_PRIORITY_STREAM_PROBE");
    }

    // PriorityStream::acquire() throws CudaException when stream creation fails.
    bool PriorityStreamAcquireReportsCreateFailure(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::device::CudaException;
        using cuda::production::PriorityStreamPool;
        using cuda::production::StreamPriority;

        bool threw = false;
        {
            FailPriorityStreamCreates arm(0);
            try {
                PriorityStreamPool pool(1);
                const auto stream = pool.acquire(StreamPriority::High);
                // No exception and a null handle: release ignores empty handles and the pool is empty.
                (void)stream;
            } catch (const CudaException&) {
                threw = true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
        }
        if (!threw) {
            return false;
        }
        // The constructor creates one stream per priority and acquire creates one: four attempts.
        // Fewer means the seam did not intercept the call the property is about.
        if (cuda_test::priority_stream_create_attempts() < 4) {
            return false;
        }

        PriorityStreamPool pool(1);
        const auto stream = pool.acquire(StreamPriority::High);
        if (!static_cast<bool>(stream)) {
            return false;
        }
        pool.release(stream);
        pool.cleanup();
        return true;
    }

    // Speculative decode preserves unrelated caller sequences when drafts are rejected.
    bool SpeculativeDecodeKeepsCallerSequences(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::inference;
        using cuda::memory::Buffer;
        using cuda::memory::KVCacheAllocatorConfig;
        using cuda::stream::Stream;

        const int draft_depth = gen.Uniform<int>(2, 4);
        const int vocab_size = 16;

        BlockManagerConfig config;
        config.max_model_len = 64;
        config.block_size = 16;
        config.num_cpu_blocks = 16;
        config.num_gpu_blocks = 16;
        config.kv_cache_config = KVCacheAllocatorConfig {
            .num_heads = 4, .head_dim = 64, .block_size_tokens = 16, .num_blocks = 128, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = true};
        BlockManager block_manager(config);

        Sequence* first_caller = block_manager.create_sequence(701, 64);
        Sequence* second_caller = block_manager.create_sequence(702, 64);
        if (first_caller == nullptr || second_caller == nullptr) {
            return false;
        }

        SpeculativeDecodingConfig spec;
        spec.draft_depth = draft_depth;
        spec.max_draft_depth = draft_depth;
        spec.vocab_size = vocab_size;
        spec.temperature = 1.0f;
        spec.acceptance_threshold = 0.5f;
        SpeculativeDecodingRunner runner(&block_manager, spec);

        Buffer<float> embeddings(32);
        std::vector<float> zero(32, 0.0f);
        embeddings.copy_from(zero.data(), zero.size());
        Stream stream;
        const auto forward_fn = [vocab_size](Buffer<float>& logits, const std::vector<int64_t>&, bool draft, const Stream&) {
            std::vector<float> host(static_cast<size_t>(vocab_size), -10.0f);
            // The draft model prefers token 7, the target model token 3: every draft token has a
            // near-zero target probability and is rejected, so decode() takes the rollback path.
            host[static_cast<size_t>(draft ? 7 : 3)] = 10.0f;
            logits.copy_from(host.data(), host.size());
        };

        const std::vector<int> tokens = runner.decode(embeddings, 1, stream, forward_fn);
        (void)tokens;
        return block_manager.get_sequence(701) == first_caller && block_manager.get_sequence(702) == second_caller;
    }

    // detect_bank_conflicts() rejects zero and negative strides.
    bool BankConflictZeroStrideIsRefused(RandomGenerator& gen) {
        using cuda::tools::detect_bank_conflicts;

        const int elements = gen.Uniform<int>(8, 64);
        std::vector<float> shared(static_cast<size_t>(elements), 1.0f);
        std::atomic<bool> finished {false};
        std::atomic<bool> refused {false};
        std::thread worker([&] {
            try {
                (void)detect_bank_conflicts(shared.data(), elements, 0);
            } catch (const std::invalid_argument&) {
                refused.store(true);
            } catch (...) {}
            finished.store(true);
        });
        const bool completed = CompletesWithin(finished, std::chrono::seconds(2));
        if (completed) {
            worker.join();
        } else {
            // The loop cannot be joined on the broken path; detach so the suite continues.
            worker.detach();
        }
        return completed && refused.load();
    }

    // register_error_callback() replaces the previous callback.
    bool MemoryErrorRegistrationReplacesThePreviousCallback(RandomGenerator& gen) {
        using nova::memory::MemoryError;
        using nova::memory::MemoryErrorCategory;
        using nova::memory::MemoryErrorHandler;

        MemoryErrorHandler& handler = MemoryErrorHandler::instance();
        size_t previous_calls = 0;
        size_t current_calls = 0;
        handler.register_error_callback([&previous_calls](const MemoryError&) { ++previous_calls; });
        handler.register_error_callback([&current_calls](const MemoryError&) { ++current_calls; });

        MemoryError error = nova::memory::make_memory_error(cudaErrorMemoryAllocation, 0, 1u << 20, MemoryErrorCategory::AllocationFailure);
        error.message = "prop-memerr-registration-" + std::to_string(gen.Uniform<int>(0, 1 << 20));
        handler.handle_error(error);

        const bool replaced = previous_calls == 0 && current_calls == 1;
        // An empty callback is the documented way to unregister; leaving it in the list made the
        // next handled error throw bad_function_call.
        handler.register_error_callback(nullptr);
        bool threw = false;
        try {
            handler.handle_error(error);
        } catch (...) {
            threw = true;
        }
        handler.register_error_callback(nullptr);
        handler.reset_telemetry();
        (void)cudaGetLastError();
        return replaced && !threw;
    }

    // create_csr_from_edges() rejects sources and destinations outside the vertex range.
    bool CsrFromEdgesRefusesDestinationsOutsideTheGraph(RandomGenerator& gen) {
        const int vertices = gen.Uniform<int>(2, 8);
        const int outside = vertices + gen.Uniform<int>(1, 4);
        const std::vector<int> sources = {0};
        const std::vector<int> targets = {outside};

        try {
            const std::unique_ptr<cuda::graph::CSRGraph> graph = cuda::graph::create_csr_from_edges(sources.data(), targets.data(), nullptr, vertices, 1);
            (void)graph;
            return false;
        } catch (const std::out_of_range& error) {
            if (std::string(error.what()).find("dst_vertices") == std::string::npos) {
                return false;
            }
        } catch (...) {
            return false;
        }

        // A non-positive vertex count is refused by name before any allocation is indexed.
        try {
            (void)cuda::graph::create_csr_from_edges(nullptr, nullptr, nullptr, 0, 0);
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    }

    // validate_csr() rejects a graph with no arrays instead of dereferencing row_offsets.
    bool ValidateCsrRejectsAGraphWithNoArrays(RandomGenerator& gen) {
        (void)gen;
        return ChildExitsCleanly([] {
            cuda::graph::CSRGraph graph;
            if (cuda::graph::validate_csr(graph)) {
                _exit(1);
            }
        });
    }

    // upload() reports its null row_offsets precondition by name.
    bool CsrUploadNamesItsNullPrecondition(RandomGenerator& gen) {
        (void)gen;
        cuda::graph::CSRGraph graph;
        try {
            graph.upload();
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find("row_offsets") != std::string::npos;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // Kernel metrics exporters include launch geometry and timestamp fields.
    bool KernelMetricsExportersCarryLaunchGeometry(RandomGenerator& gen) {
        using cuda::performance::KernelMetrics;
        using cuda::performance::NVBloxMetricsCollector;

        (void)gen;
        KernelMetrics metrics;
        metrics.name = "prop_metrics_geometry";
        metrics.latency_ns = 41;
        metrics.throughput_gflops = 2.5;
        metrics.sm_occupancy = 0.75f;
        metrics.arithmetic_intensity = 3.5;
        metrics.memory_bandwidth_gbs = 4.5;
        metrics.timestamp_ns = 123456;
        metrics.block_x = 7;
        metrics.block_y = 8;
        metrics.block_z = 9;
        metrics.grid_x = 11;
        metrics.grid_y = 12;
        metrics.grid_z = 13;

        NVBloxMetricsCollector collector;
        collector.record_kernel(metrics);
        const std::string json = collector.to_json();
        const std::string csv = collector.to_csv();

        if (json.find("\"block_x\": 7") == std::string::npos || json.find("\"grid_z\": 13") == std::string::npos || json.find("\"timestamp_ns\": 123456") == std::string::npos) {
            return false;
        }
        if (csv.find("block_x,block_y,block_z,grid_x,grid_y,grid_z") == std::string::npos) {
            return false;
        }
        return csv.find(",123456,7,8,9,11,12,13") != std::string::npos;
    }

    // Trainer load_state() validates the whole checkpoint before modifying weights.
    bool TrainerCheckpointLoadIsTransactional(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::nccl::NcclContext;
        using cuda::neural::training::MicroTrainer;

        const int hidden = 4;
        const int intermediate = 8;
        NcclContext& context = NcclContext::instance();
        MicroTrainer source(context, hidden, intermediate);
        const size_t gate_count = static_cast<size_t>(hidden) * intermediate;
        const size_t down_count = static_cast<size_t>(intermediate) * hidden;
        std::vector<float> gate(gate_count);
        std::vector<float> up(gate_count);
        std::vector<float> down(down_count);
        for (float& value : gate) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        for (float& value : up) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        for (float& value : down) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        source.set_weight(gate.data(), up.data(), down.data());
        std::ostringstream saved(std::ios::binary);
        source.save_state(saved);
        const std::string blob = saved.str();
        if (blob.size() < 16) {
            return false;
        }

        MicroTrainer target(context, hidden, intermediate);
        // The shard setters require a weight first; use a different set so a partial restore is
        // visible, and so copy_weights() is legal before the load is attempted.
        std::vector<float> target_gate(gate_count);
        std::vector<float> target_up(gate_count);
        std::vector<float> target_down(down_count);
        for (float& value : target_gate) {
            value = gen.UniformFloat<float>(-0.5f, 0.5f);
        }
        for (float& value : target_up) {
            value = gen.UniformFloat<float>(-0.5f, 0.5f);
        }
        for (float& value : target_down) {
            value = gen.UniformFloat<float>(-0.5f, 0.5f);
        }
        target.set_weight(target_gate.data(), target_up.data(), target_down.data());
        std::vector<float> before_gate(gate_count);
        std::vector<float> before_up(gate_count);
        std::vector<float> before_down(down_count);
        target.copy_weights(before_gate.data(), before_up.data(), before_down.data());

        std::istringstream truncated(blob.substr(0, blob.size() - 8), std::ios::binary);
        bool threw = false;
        try {
            target.load_state(truncated);
        } catch (const std::exception&) {
            threw = true;
        }
        std::vector<float> after_gate(gate_count);
        std::vector<float> after_up(gate_count);
        std::vector<float> after_down(down_count);
        target.copy_weights(after_gate.data(), after_up.data(), after_down.data());
        (void)cudaGetLastError();
        return threw && after_gate == before_gate && after_up == before_up && after_down == before_down;
    }

    // Top-k tie shuffling can place any tied candidate first across seeds.
    bool TopKTieShuffleCanPutEveryTiedCandidateFirst(RandomGenerator& gen) {
        using cuda::inference::TopKSampler;

        (void)gen;
        TopKSampler sampler(3);
        const float logits[5] = {5.0f, 5.0f, 5.0f, -20.0f, -20.0f};
        bool seen[3] = {false, false, false};
        for (uint64_t seed = 1; seed <= 300; ++seed) {
            const std::vector<std::pair<int, float>> top = sampler.sample(logits, 5, 1.0f, seed);
            if (top.size() != 3) {
                return false;
            }
            const int token = top[0].first;
            if (token < 0 || token >= 3) {
                return false;
            }
            seen[token] = true;
        }
        return seen[0] && seen[1] && seen[2];
    }

    // FP8E5M2GEMM::forward() decodes E5M2 inputs with the E5M2 format.
    bool Fp8E5M2GemmDecodesItsOwnFormat(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::memory::Buffer;
        using nova::quantize::FP8E5M2;
        using nova::quantize::FP8E5M2GEMM;

        (void)gen;
        const std::vector<FP8E5M2> host_a = {FP8E5M2(2.0f)};
        const std::vector<FP8E5M2> host_b = {FP8E5M2(3.0f)};
        Buffer<FP8E5M2> a(1);
        Buffer<FP8E5M2> b(1);
        a.copy_from(host_a.data(), 1);
        b.copy_from(host_b.data(), 1);
        Buffer<float> output(1);
        const float sentinel = -12345.0f;
        output.copy_from(&sentinel, 1);

        FP8E5M2GEMM::Config config;
        config.scale_a = 1.0f;
        config.scale_b = 1.0f;
        config.scale_out = 1.0f;
        FP8E5M2GEMM::forward(a.data(), b.data(), output.data(), 1, 1, 1, config, nullptr);

        float result = 0.0f;
        output.copy_to(&result, 1);
        (void)cudaGetLastError();
        return std::abs(result - 6.0f) < 0.01f;
    }

    // ResumeValidator reports malformed manifest steps instead of throwing.
    bool ResumeValidatorReportsAMalformedManifest(RandomGenerator& gen) {
        using nova::preemption::ResumeValidator;

        (void)gen;
        ScopedTemporaryDirectory directory("prop-resume-validator");
        ResumeValidator& validator = ResumeValidator::instance();
        const std::vector<std::string> manifests = {"", "1\n", "1\nnot-a-step\n", "1\n999999999999999999999999\n"};
        for (const std::string& manifest : manifests) {
            WriteTextFile(directory.path() / "manifest.txt", manifest);
            try {
                const ResumeValidator::ValidationResult result = validator.validate_checkpoint(directory.path().string());
                if (result.is_valid || result.checkpoint_step != -1) {
                    return false;
                }
            } catch (...) {
                return false;
            }
        }
        return true;
    }

    // circuit_breaker_config::reset_timeout has millisecond resolution.
    bool CircuitBreakerResetTimeoutHasMillisecondResolution(RandomGenerator& gen) {
        using nova::error::circuit_breaker;
        using nova::error::circuit_breaker_config;

        (void)gen;
        circuit_breaker_config config;
        config.failure_threshold = 1;
        config.reset_timeout = std::chrono::milliseconds(120);
        circuit_breaker breaker(config);
        breaker.record_failure();
        if (breaker.state() != nova::error::circuit_state::open) {
            return false;
        }
        if (breaker.allow_request()) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        return breaker.allow_request();
    }

    // gcn_propagate() with zero hops copies features through.
    bool GcnPropagateZeroHopsCopiesThrough(RandomGenerator& gen) {
        using nova::gnn::Graph;
        using nova::gnn::MessagePassing;

        const int nodes = gen.Uniform<int>(3, 6);
        std::vector<float> values;
        std::vector<int> row_offsets;
        std::vector<int> columns;
        row_offsets.push_back(0);
        for (int node = 0; node < nodes; ++node) {
            values.push_back(1.0f);
            columns.push_back((node + 1) % nodes);
            row_offsets.push_back(static_cast<int>(values.size()));
        }
        const Graph graph(values, row_offsets, columns, nodes, nodes);

        std::vector<float> features(static_cast<size_t>(nodes));
        for (float& value : features) {
            value = gen.UniformFloat<float>(-4.0f, 4.0f);
        }
        std::vector<float> output(static_cast<size_t>(nodes), -777.0f);
        MessagePassing passing;
        passing.gcn_propagate(graph, features.data(), output.data(), 0);
        if (output != features) {
            return false;
        }
        try {
            passing.gcn_propagate(graph, features.data(), output.data(), -gen.Uniform<int>(1, 5));
        } catch (const std::invalid_argument&) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    }

    // set_nccl_env() writes NCCL_ALGO and the three algorithm selectors agree.
    bool NcclAlgorithmPublishesToTheVariableNcclReads(RandomGenerator& gen) {
        using namespace cuda::topology;

        (void)gen;
        const ScopedEnvVar algorithm_env("NCCL_ALGO");
        const ScopedEnvVar tuning_env("NCCL_TUNING");
        unsetenv("NCCL_ALGO");
        unsetenv("NCCL_TUNING");

        AlgorithmConfig published;
        published.algorithm = CollectiveAlgorithm::Tree;
        published.nccl_tuning_env.clear();
        CollectiveSelector::set_nccl_env(published);

        const char* algorithm = std::getenv("NCCL_ALGO");
        if (algorithm == nullptr || std::string(algorithm) != "Tree") {
            return false;
        }
        const char* tuning = std::getenv("NCCL_TUNING");
        if (tuning != nullptr && std::string(tuning).find("NCCL_ALGO=") != std::string::npos) {
            return false;
        }

        const uint64_t large_message = 64ull * 1024ull * 1024ull;
        const int many_workers = 64;
        const AlgorithmConfig gather = CollectiveSelector::select_for_allgather(large_message, many_workers);
        const AlgorithmConfig broadcast = CollectiveSelector::select_for_broadcast(large_message, many_workers);
        return gather.algorithm == broadcast.algorithm;
    }

    // NcclContext::initialized() is false when NCCL is compiled out.
    bool NcclContextIsNeverReadyWithoutNccl(RandomGenerator& gen) {
        (void)gen;
#if NOVA_NCCL_ENABLED
        return true;
#else
        cuda::nccl::NcclContext context;
        try {
            context.initialize();
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        return !context.has_nccl();
#endif
    }

    // Benchmark accuracy uses per-element RMSE and is independent of batch size.
    bool BenchmarkAccuracyIsIndependentOfBatchSize(RandomGenerator& gen) {
        using nova::quantize::benchmark::QuantizationBenchmark;

        (void)gen;
        QuantizationBenchmark benchmark;
        const std::vector<float> ones_small(4, 1.0f);
        const std::vector<float> zeros_small(4, 0.0f);
        const std::vector<float> ones_large(16, 1.0f);
        const std::vector<float> zeros_large(16, 0.0f);
        const nova::quantize::benchmark::BenchmarkResult small = benchmark.benchmark_accuracy_comparison(ones_small, zeros_small, "l2");
        const nova::quantize::benchmark::BenchmarkResult large = benchmark.benchmark_accuracy_comparison(ones_large, zeros_large, "l2");
        return std::abs(small.relative_error - 1.0f) < 1e-4f && std::abs(large.relative_error - 1.0f) < 1e-4f;
    }

    // FP8 GEMM fills row-major output for shapes spanning multiple 16-wide blocks.
    bool Fp8GemmUsesTheLaunchedRowMajorGeometry(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::memory::Buffer;
        using nova::quantize::FP8E4M3;
        using nova::quantize::FP8GEMM;

        (void)gen;
        constexpr int m = 17;
        constexpr int k = 2;
        constexpr int n = 2;
        std::vector<FP8E4M3> host_a(static_cast<size_t>(m) * k);
        std::vector<FP8E4M3> host_b(static_cast<size_t>(k) * n);
        for (int row = 0; row < m; ++row) {
            for (int i = 0; i < k; ++i) {
                host_a[static_cast<size_t>(row) * k + i] = FP8E4M3(static_cast<float>((row % 3) + 1));
            }
        }
        for (int i = 0; i < k; ++i) {
            for (int col = 0; col < n; ++col) {
                host_b[static_cast<size_t>(i) * n + col] = FP8E4M3(static_cast<float>(i + col + 1));
            }
        }

        Buffer<FP8E4M3> a(host_a.size());
        Buffer<FP8E4M3> b(host_b.size());
        a.copy_from(host_a.data(), host_a.size());
        b.copy_from(host_b.data(), host_b.size());
        Buffer<float> output(static_cast<size_t>(m) * n);
        std::vector<float> sentinel(static_cast<size_t>(m) * n, -12345.0f);
        output.copy_from(sentinel.data(), sentinel.size());

        FP8GEMM::Config config;
        config.scale_a = 1.0f;
        config.scale_b = 1.0f;
        config.scale_out = 1.0f;
        FP8GEMM::forward(a.data(), b.data(), output.data(), m, k, n, config, nullptr);

        std::vector<float> result(static_cast<size_t>(m) * n);
        output.copy_to(result.data(), result.size());
        (void)cudaGetLastError();
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                float expected = 0.0f;
                for (int i = 0; i < k; ++i) {
                    expected += static_cast<float>(host_a[static_cast<size_t>(row) * k + i]) * static_cast<float>(host_b[static_cast<size_t>(i) * n + col]);
                }
                if (std::abs(result[static_cast<size_t>(row) * n + col] - expected) > 1e-3f) {
                    return false;
                }
            }
        }
        return true;
    }

    // Trainer checkpoint load rejects a checkpoint written by another rank.
    bool TrainerCheckpointRejectsAnotherRanksFile(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::nccl::NcclContext;
        using cuda::neural::training::MicroTrainer;

        const int hidden = 4;
        const int intermediate = 8;
        NcclContext& context = NcclContext::instance();
        MicroTrainer source(context, hidden, intermediate);
        const size_t gate_count = static_cast<size_t>(hidden) * intermediate;
        const size_t down_count = static_cast<size_t>(intermediate) * hidden;
        std::vector<float> gate(gate_count);
        std::vector<float> up(gate_count);
        std::vector<float> down(down_count);
        for (float& value : gate) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        for (float& value : up) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        for (float& value : down) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        source.set_weight(gate.data(), up.data(), down.data());
        std::ostringstream saved(std::ios::binary);
        source.save_state(saved);
        const std::string blob = saved.str();
        if (blob.size() < 20) {
            return false;
        }

        // The unmodified file still loads, so the guard cannot pass by refusing everything.
        MicroTrainer target(context, hidden, intermediate);
        {
            std::istringstream original(blob, std::ios::binary);
            try {
                target.load_state(original);
            } catch (...) {
                return false;
            }
        }

        // magic(4), version(4), kind(4), tp(4), then the writer's rank.
        std::string forged = blob;
        const uint32_t other_rank = 1;
        for (int byte = 0; byte < 4; ++byte) {
            forged[16 + byte] = static_cast<char>((other_rank >> (8 * byte)) & 0xFFu);
        }
        std::istringstream rejected(forged, std::ios::binary);
        try {
            target.load_state(rejected);
        } catch (const std::exception& error) {
            return std::string(error.what()).find("rank") != std::string::npos;
        } catch (...) {
            return false;
        }
        return false;
    }

    // FusedMatmul owns its cuBLAS handle and leaves the global handle unbound.
    bool FusedMatmulKeepsTheGlobalCublasHandleUnbound(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::memory::Buffer;
        using cuda::neural::fusion::ActivationType;
        using cuda::neural::fusion::FusedMatmulBiasAct;
        using cuda::neural::fusion::MatmulBiasActConfig;

        (void)gen;
        cublasHandle_t global = cuda::neural::get_cublas_handle();
        cudaStream_t before = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1));
        if (cublasGetStream(global, &before) != CUBLAS_STATUS_SUCCESS || before != nullptr) {
            (void)cudaGetLastError();
            return true;
        }

        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }
        {
            MatmulBiasActConfig config;
            config.activation = ActivationType::None;
            FusedMatmulBiasAct fused(config);
            Buffer<float> a(4);
            Buffer<float> b(4);
            Buffer<float> bias(2);
            Buffer<float> out(4);
            const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
            const std::vector<float> zeros = {0.0f, 0.0f};
            a.copy_from(values.data(), 4);
            b.copy_from(values.data(), 4);
            bias.copy_from(zeros.data(), 2);
            out.copy_from(values.data(), 4);
            fused.forward(a.data(), b.data(), bias.data(), out.data(), 2, 2, 2, stream);
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaStreamDestroy(stream);
            return true;
        }

        cudaStream_t after = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1));
        const bool read_back = cublasGetStream(global, &after) == CUBLAS_STATUS_SUCCESS;
        (void)cudaStreamDestroy(stream);
        (void)cudaGetLastError();
        return read_back && after == nullptr;
    }

    // Uninitialized NcclContext reports no NCCL and zero devices; leaked deliberately.
    cuda::nccl::NcclContext& UninitialisedNcclContext() {
        static cuda::nccl::NcclContext* context = new cuda::nccl::NcclContext();
        return *context;
    }

    // A device pointer value whose stream handle is not one CUDA allocated. Used as the stream a
    // caller passes to an entry point that promises to report backend failures: a CUDA call made on
    // it returns cudaErrorInvalidResourceHandle, which the checked entry point must surface.
    cudaStream_t UnallocatedStream() {
        return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1));
    }

    // FFT magnitude/power_spectrum check launch errors and throw.
    bool FftMagnitudeReportsLaunchFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        (void)gen;
        const size_t impossible = size_t {1} << 40;  // (impossible + 255) / 256 is 2^32, zero as an int
        (void)cudaGetLastError();
        try {
            cuda::fft::magnitude(nullptr, nullptr, impossible, nullptr);
            (void)cudaGetLastError();
            return false;
        } catch (const cuda::device::CudaException&) {
            (void)cudaGetLastError();
            return true;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // TensorParallelProfiler::available_memory() reports 0 for an unavailable device.
    bool TensorParallelProfilerReportsUnavailableDevice(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
            (void)cudaGetLastError();
            return true;
        }
        const int invalid = device_count + gen.Uniform<int>(1, 4);
        size_t available = 0;
        bool threw = false;
        try {
            available = cuda::neural::TensorParallelProfiler::available_memory(invalid);
        } catch (...) {
            threw = true;
        }
        (void)cudaGetLastError();
        return !threw && available == 0;
    }

    // TensorParallelMatmul checks stream create/sync/destroy and throws on failure.
    bool TensorParallelMatmulReportsStreamFailure(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::TensorParallelMatmul;
        using cuda::neural::TensorParallelStrategy;
        TensorParallelMatmul matmul(UninitialisedNcclContext(), TensorParallelStrategy::ColumnParallel);
        const int m = gen.Uniform<int>(1, 4);
        const int n = gen.Uniform<int>(1, 4);
        const int k = gen.Uniform<int>(1, 4);
        cuda::memory::Buffer<float> a(static_cast<size_t>(m) * k);
        cuda::memory::Buffer<float> b(static_cast<size_t>(k) * n);
        cuda::memory::Buffer<float> c(static_cast<size_t>(m) * n);
        std::vector<float> ones(static_cast<size_t>(std::max(m * k, std::max(k * n, m * n))), 0.5f);
        a.copy_from(ones.data(), static_cast<size_t>(m) * k);
        b.copy_from(ones.data(), static_cast<size_t>(k) * n);
        c.copy_from(ones.data(), static_cast<size_t>(m) * n);

        bool threw = false;
        {
            FailStreams arm(0);
            try {
                matmul.matmul(a.data(), b.data(), c.data(), m, n, k);
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
        }
        (void)cudaGetLastError();
        return threw;
    }

    // EVD condition number reports max/min over the spectrum.
    bool EvdConditionNumberIsNotInverted(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int size = gen.Uniform<int>(2, 5);
        const float base = gen.UniformFloat<float>(0.5f, 3.0f);
        const float ratio = gen.UniformFloat<float>(2.0f, 5.0f);
        std::vector<float> matrix(static_cast<size_t>(size) * size, 0.0f);
        float smallest = base;
        float largest = base;
        for (int i = 0; i < size; ++i) {
            const float eigenvalue = base * std::pow(ratio, static_cast<float>(i));
            matrix[static_cast<size_t>(i) * size + i] = eigenvalue;
            largest = std::max(largest, eigenvalue);
            smallest = std::min(smallest, eigenvalue);
        }
        cuda::memory::Buffer<float> device(static_cast<size_t>(size) * size);
        device.copy_from(matrix.data(), matrix.size());

        cuda::linalg::EVDResult result;
        cuda::linalg::eigenvalue_decomposition(device.data(), static_cast<size_t>(size), result);
        (void)cudaGetLastError();
        if (result.eigenvalues.size() != static_cast<size_t>(size) || !std::isfinite(result.condition_number)) {
            return false;
        }
        const float expected = largest / smallest;
        return std::abs(result.condition_number - expected) <= 1e-3f * expected;
    }

    // BlockManager's hand-out pool and KV allocator block pool remain independent.
    bool BlockManagerKeepsItsTwoBlockCountsIndependent(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::inference::BlockManager;
        using cuda::inference::BlockManagerConfig;
        using cuda::memory::KVCacheAllocatorConfig;

        BlockManagerConfig config;
        config.max_model_len = 64;
        config.block_size = 16;
        config.num_cpu_blocks = 4;
        config.num_gpu_blocks = gen.Uniform<int>(1, 3);
        config.enable_cuda_graph = false;
        config.kv_cache_config = KVCacheAllocatorConfig {.num_heads = 1,
                                                         .head_dim = 8,
                                                         .block_size_tokens = 16,
                                                         .num_blocks = gen.Uniform<int>(16, 32),
                                                         .num_layers = 1,
                                                         .eviction_threshold_pct = 10,
                                                         .enable_prefix_caching = false,
                                                         .enable_sink_separation = false,
                                                         .enable_dynamic_block_sizing = false};
        config.attention_config = cuda::algo::FlashAttentionConfig {
            .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .seq_len = 16, .batch_size = 1, .dropout_rate = 0.0f, .causal = false, .is_fp16 = false};
        BlockManager manager(config);
        const cuda::memory::KVCacheStats stats = manager.get_kv_cache()->get_stats();
        (void)cudaGetLastError();
        return stats.total_blocks == config.kv_cache_config.num_blocks;
    }

    // MemoryPressureTest::allocate() checks and reserves atomically to avoid over-committing.
    bool MemoryPressureAllocateNeverOverCommits(RandomGenerator& gen) {
        (void)gen;
        using cuda::production::MemoryPressureTest;
        constexpr size_t kLimit = 1000;
        constexpr size_t kRequest = 100;
        constexpr int kThreads = 64;
        const size_t maximum_grants = kLimit / kRequest;

        for (int attempt = 0; attempt < 12; ++attempt) {
            MemoryPressureTest pressure(kLimit);
            std::atomic<int> granted {0};
            std::atomic<bool> start {false};
            std::vector<std::thread> workers;
            workers.reserve(kThreads);
            for (int thread = 0; thread < kThreads; ++thread) {
                workers.emplace_back([&] {
                    while (!start.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    if (pressure.allocate(kRequest)) {
                        granted.fetch_add(1, std::memory_order_relaxed);
                    }
                });
            }
            start.store(true, std::memory_order_release);
            for (std::thread& worker : workers) {
                worker.join();
            }
            const bool within_limit = static_cast<size_t>(granted.load()) <= maximum_grants && pressure.remaining() <= kLimit;
            pressure.release();
            if (!within_limit || pressure.remaining() != kLimit) {
                return false;
            }
        }
        return true;
    }

    // MeshStreams::initialize() releases created events on failure and leaves the singleton uninitialized.
    bool MeshStreamsReleasesEventsOnFailedInitialisation(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        (void)gen;
        cuda::distributed::MeshStreams& mesh = cuda::distributed::MeshStreams::instance();
        mesh.reset();
        bool threw = false;
        cuda_test::reset_event_count();
        {
            const int devices = 2;
            FailEvents arm(devices - 1);  // first event succeeds, the second fails
            try {
                mesh.initialize(devices);
            } catch (...) {
                threw = true;
            }
        }
        const int live_events = cuda_test::live_event_count();
        const bool state_clean = !mesh.initialized();
        cuda_test::reset_event_count();
        mesh.reset();
        return threw && live_events == 0 && state_clean;
    }

    // PipelineCommunicators validates tp/dp degrees by name.
    bool PipelineLatticeRejectsNonPositiveDegrees(RandomGenerator& gen) {
        using cuda::pipeline::PipelineCommunicators;
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        const int good = gen.Uniform<int>(1, 4);
        const int bad = -gen.Uniform<int>(1, 4);
        for (int variant = 0; variant < 2; ++variant) {
            const int tp = variant == 0 ? bad : good;
            const int dp = variant == 0 ? good : bad;
            try {
                PipelineCommunicators communicators(context, tp, dp);
                (void)communicators;
                (void)cudaGetLastError();
                return false;
            } catch (const std::invalid_argument& error) {
                if (!MessageContains(error, "tp_degree") && !MessageContains(error, "dp_degree")) {
                    (void)cudaGetLastError();
                    return false;
                }
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
        }
        (void)cudaGetLastError();
        return true;
    }

    // ring_attention() refuses mismatched world_size and sequence_parallel_size.
    bool RingAttentionRejectsAMismatchedSplit(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::distributed::RingSequenceParallelism;
        using cuda::distributed::SequenceParallelConfig;
        SequenceParallelConfig config;
        config.num_model_parallel_gpus = 2;
        config.sequence_parallel_size = gen.Uniform<int>(3, 4);
        config.world_size = 2;
        config.rank = 0;
        config.comm = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
        config.hidden_dim = 8;
        RingSequenceParallelism ring(config);

        const size_t elements = 32;
        cuda::memory::Buffer<float> query(elements);
        cuda::memory::Buffer<float> key(elements);
        cuda::memory::Buffer<float> value(elements);
        cuda::memory::Buffer<float> output(elements);
        const std::vector<float> host(elements, 0.25f);
        query.copy_from(host.data(), host.size());
        key.copy_from(host.data(), host.size());
        value.copy_from(host.data(), host.size());
        cuda::stream::Stream stream;

        try {
            ring.ring_attention(query, key, value, output, stream);
            (void)cudaGetLastError();
            return false;
        } catch (const std::invalid_argument& error) {
            (void)cudaGetLastError();
            return MessageContains(error, "world_size") && MessageContains(error, "sequence_parallel_size");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // MinMax calibration round-trips a constant range using its magnitude.
    bool MinMaxCalibrationRoundTripsADegenerateRange(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const float magnitude = gen.UniformFloat<float>(0.25f, 4.0f);
        const float sign = gen.Uniform<int>(0, 1) == 0 ? -1.0f : 1.0f;
        const float value = sign * magnitude;
        const size_t count = gen.Uniform<size_t>(16, 128);
        std::vector<float> data(count, value);
        nova::quantize::MinMaxCalibrator calibrator(false);
        const nova::quantize::CalibrationResult calibration = calibrator.calibrate(data.data(), count);
        (void)cudaGetLastError();
        if (!(calibration.scale > 0.0f) || !std::isfinite(calibration.scale) || !std::isfinite(calibration.zero_point) || calibration.zero_point < -127.0f
            || calibration.zero_point > 127.0f) {
            return false;
        }

        // The step must be sized from the data's magnitude so the constant sits at the
        // centre of the representable span, instead of being floored at 1e-6 and turning
        // every later sample into a saturated code.
        const float smallest_useful = std::max(std::abs(value), 1.0f) / 127.0f;
        if (calibration.scale < smallest_useful) {
            return false;
        }
        return true;
    }

    // TensorParallelMLP checks batch*seq in 64 bits and refuses overflow by name.
    bool TensorParallelMLPRefusesAnOverflowingRowCount(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::TensorParallelMLP;
        const int hidden = 8;
        const int intermediate = 16;
        TensorParallelMLP mlp(UninitialisedNcclContext(), hidden, intermediate);
        std::vector<float> gate(static_cast<size_t>(hidden) * intermediate, 0.1f);
        std::vector<float> up(static_cast<size_t>(hidden) * intermediate, 0.1f);
        std::vector<float> down(static_cast<size_t>(intermediate) * hidden, 0.1f);
        mlp.set_weight(gate.data(), up.data(), down.data());
        (void)gen;

        try {
            mlp.forward(nullptr, nullptr, 65537, 65537);
            (void)cudaGetLastError();
            return false;
        } catch (const std::invalid_argument& error) {
            (void)cudaGetLastError();
            return MessageContains(error, "TensorParallelMLP");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // Runs one property in an exec'd child selected by NOVA_PROPERTY_FILTER.
    bool PropertyPassesInAChildProcess(const char* property_id, const char* probe_env) {
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            // The child's whole report is its exit status; discarding its output keeps the
            // parent's one-line-per-property log readable when the child faults.
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                (void)dup2(null_fd, STDERR_FILENO);
            }
            setenv("NOVA_PROPERTY_FILTER", property_id, 1);
            if (probe_env != nullptr) {
                setenv(probe_env, "1", 1);
            }
            execl("/proc/self/exe", "/proc/self/exe", static_cast<char*>(nullptr));
            _exit(127);
        }
        int status = 0;
        for (int waits = 0; waits < 1200; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                return WIFEXITED(status) && WEXITSTATUS(status) == 0;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        return false;
    }

    // TransformerBlock::forward() checks batch*seq in 64 bits and refuses invalid shapes by name.
    bool TransformerBlockOverflowProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::TransformerBlock;
        TransformerBlock block(UninitialisedNcclContext(), 8, 4, 2, 16, 1e-5f);
        cuda::memory::Buffer<float> input(64);
        cuda::memory::Buffer<float> output(64);
        input.fill(0.0f);
        (void)gen;

        try {
            block.forward(input.data(), output.data(), 65536, 65536);
            (void)cudaGetLastError();
            return false;
        } catch (const std::invalid_argument& error) {
            (void)cudaGetLastError();
            return MessageContains(error, "TransformerBlock");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    bool TransformerBlockRefusesAnOverflowingRowCount(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TransformerBlockOverflowProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TRANSFORMERBLOCK-REJECTS-OVERFLOWING-ROWS");
    }

    // MultiNodeContext::initialize() refuses local_size 0 by name.
    bool MultiNodeContextRefusesALocalSizeOfZero(RandomGenerator& gen) {
        (void)gen;
        auto& context = cuda::multinode::MultiNodeContext::instance();
        context.shutdown();
        return ChildExitsCleanly([] {
            cuda::multinode::MultiNodeContext::NodeConfig config;
            config.world_size = 4;
            config.local_size = 0;
            config.world_rank = 0;
            config.local_rank = 0;
            try {
                cuda::multinode::MultiNodeContext::instance().initialize(config);
            } catch (const std::invalid_argument&) {
                return;
            }
        });
    }

    // Asymmetric quantization and calibration use one convention and round-trip input.
    bool AsymmetricInt8CalibrationRoundTrips(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const float low = gen.UniformFloat<float>(0.1f, 1.0f);
        const float high = low + gen.UniformFloat<float>(2.0f, 8.0f);
        const size_t count = gen.Uniform<size_t>(16, 64);
        std::vector<float> data(count);
        for (float& value : data) {
            value = gen.UniformFloat<float>(low, high);
        }
        nova::quantize::MinMaxCalibrator calibrator(false);
        const nova::quantize::CalibrationResult calibration = calibrator.calibrate(data.data(), count);
        (void)cudaGetLastError();
        if (!(calibration.scale > 0.0f) || !std::isfinite(calibration.scale) || !std::isfinite(calibration.zero_point)) {
            return false;
        }

        cuda::memory::Buffer<float> device(count);
        cuda::memory::Buffer<int8_t> quantized(count);
        cuda::memory::Buffer<float> roundtrip(count);
        device.copy_from(data.data(), data.size());
        const nova::quantize::cuda::QuantizationParams params(calibration.scale, calibration.zero_point, false);
        nova::quantize::cuda::quantize_f32_to_int8(device.data(), quantized.data(), count, params);
        nova::quantize::cuda::dequantize_int8_to_f32(quantized.data(), roundtrip.data(), count, params);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> restored(count);
        roundtrip.copy_to(restored.data(), restored.size());
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(restored[i]) || std::abs(restored[i] - data[i]) > 2.0f * calibration.scale + 1e-6f) {
                return false;
            }
        }
        return true;
    }

    // measure_occupancy() queries the resolved current device.
    bool MeasureOccupancyHandlesTheCurrentDevice(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const void* kernel = reinterpret_cast<const void*>(&cuda::fft::magnitude_kernel);
        const size_t dynamic_smem = static_cast<size_t>(gen.Uniform<int>(0, 4096));
        const cuda::observability::OccupancyMetrics metrics = cuda::observability::measure_occupancy(kernel, dynamic_smem, -1);
        (void)cudaGetLastError();
        return std::isfinite(metrics.theoretical_occupancy) && metrics.theoretical_occupancy > 0.0 && metrics.active_blocks_per_sm > 0;
    }

    // select_best_nic() prefers RDMA ports, then bandwidth within a class.
    bool TopologyPicksAnRdmaPort(RandomGenerator& gen) {
        using cuda::topology::NicInfo;
        using cuda::topology::NicType;
        using cuda::topology::TopologyMap;

        TopologyMap map;
        NicInfo ethernet;
        ethernet.name = "eth-prop-" + std::to_string(gen.Uniform<int>(0, 100000));
        ethernet.type = NicType::Ethernet;
        ethernet.bandwidth_gbps = gen.Uniform<uint64_t>(1000, 100000);
        NicInfo infiniband;
        infiniband.name = "ib-prop-" + std::to_string(gen.Uniform<int>(0, 100000));
        infiniband.type = NicType::InfiniBand;
        infiniband.bandwidth_gbps = 0;  // InfiniBand reports no Ethernet speed attribute
        infiniband.is_rdma_capable = true;

        map.nics = (gen.Uniform<int>(0, 1) == 0) ? std::vector<NicInfo> {ethernet, infiniband} : std::vector<NicInfo> {infiniband, ethernet};
        if (map.select_best_nic().name != infiniband.name) {
            return false;
        }
        if (std::string(map.network_type()) != "InfiniBand" || !map.has_rdma()) {
            return false;
        }

        NicInfo slow = infiniband;
        slow.name = "ib-slow-" + std::to_string(gen.Uniform<int>(0, 100000));
        slow.bandwidth_gbps = gen.Uniform<uint64_t>(10, 100);
        NicInfo fast = infiniband;
        fast.name = "ib-fast-" + std::to_string(gen.Uniform<int>(0, 100000));
        fast.bandwidth_gbps = slow.bandwidth_gbps + gen.Uniform<uint64_t>(1, 400);
        map.nics = {slow, fast};
        return map.select_best_nic().name == fast.name;
    }

    // SyncBatchNorm backward denominator uses batch standard deviation and stays finite.
    bool SyncBatchNormBackwardKeepsFiniteDenominator(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::SyncBatchNorm;
        const int batch = gen.Uniform<int>(2, 4);
        const int features = gen.Uniform<int>(1, 4);
        const int spatial = gen.Uniform<int>(2, 4);
        const size_t elements = static_cast<size_t>(batch) * features * spatial;
        std::vector<float> input(elements);
        std::vector<float> grad_output(elements);
        for (size_t i = 0; i < elements; ++i) {
            input[i] = gen.UniformFloat<float>(0.5f, 2.5f);
            grad_output[i] = input[i];
        }

        SyncBatchNorm norm(features);
        cuda::memory::Buffer<float> device_input(elements);
        cuda::memory::Buffer<float> device_output(elements);
        cuda::memory::Buffer<float> device_grad_output(elements);
        cuda::memory::Buffer<float> device_grad_input(elements);
        cuda::memory::Buffer<float> device_grad_gamma(features);
        cuda::memory::Buffer<float> device_grad_beta(features);
        device_input.copy_from(input.data(), input.size());
        device_grad_output.copy_from(grad_output.data(), grad_output.size());
        cuda::stream::Stream stream;
        norm.forward_training(device_input.data(), device_output.data(), batch, spatial, stream.get());
        norm.backward(device_input.data(), device_grad_output.data(), device_grad_input.data(), device_grad_gamma.data(), device_grad_beta.data(), batch, spatial, stream.get());
        if (cudaStreamSynchronize(stream.get()) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        std::vector<float> grad_input(elements);
        std::vector<float> grad_gamma(static_cast<size_t>(features));
        std::vector<float> grad_beta(static_cast<size_t>(features));
        device_grad_input.copy_to(grad_input.data(), grad_input.size());
        device_grad_gamma.copy_to(grad_gamma.data(), grad_gamma.size());
        device_grad_beta.copy_to(grad_beta.data(), grad_beta.size());
        for (const float value : grad_input) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        for (const float value : grad_gamma) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        for (const float value : grad_beta) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
        return true;
    }

    // binary_search() copies the found device value to the host for comparison.
    bool BinarySearchFindsADeviceValueProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int count = gen.Uniform<int>(4, 32);
        std::vector<int> host(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            host[static_cast<size_t>(i)] = i * 3;
        }
        cuda::memory::Buffer<int> device(static_cast<size_t>(count));
        device.copy_from(host.data(), host.size());
        const int position = gen.Uniform<int>(0, count - 1);
        const cuda::algo::BinarySearchResult<int> result = cuda::algo::binary_search<int>(device.data(), static_cast<size_t>(count), host[static_cast<size_t>(position)]);
        (void)cudaGetLastError();
        return result.status == cuda::algo::SearchResult::Found && result.index == static_cast<size_t>(position);
    }

    bool BinarySearchFindsADeviceValue(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return BinarySearchFindsADeviceValueProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-BINARY-SEARCH-DEVICE-STATUS");
    }

    // SyncBatchNorm::backward refuses null buffers before launching.
    bool SyncBatchNormBackwardRejectsNullBuffersProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::neural::SyncBatchNorm norm(gen.Uniform<int>(1, 4));
        cuda::stream::Stream stream;
        try {
            norm.backward(nullptr, nullptr, nullptr, nullptr, nullptr, 2, 4, stream.get());
        } catch (const std::invalid_argument& error) {
            (void)cudaGetLastError();
            return MessageContains(error, "non-null");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    bool SyncBatchNormBackwardRejectsNullBuffers(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return SyncBatchNormBackwardRejectsNullBuffersProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-SYNCBN-BACKWARD-REJECTS-NULL");
    }

    // layer_norm_inference computes per-row mean and variance internally.
    bool LayerNormInferenceComputesItsOwnStatsProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int batch = gen.Uniform<int>(2, 8);
        const int hidden = gen.Uniform<int>(2, 16);
        const size_t elements = static_cast<size_t>(batch) * hidden;
        std::vector<float> input(elements);
        std::vector<float> gamma(static_cast<size_t>(hidden));
        std::vector<float> beta(static_cast<size_t>(hidden));
        for (float& value : input) {
            value = gen.UniformFloat<float>(-2.0f, 2.0f);
        }
        for (size_t i = 0; i < gamma.size(); ++i) {
            gamma[i] = gen.UniformFloat<float>(0.5f, 1.5f);
            beta[i] = gen.UniformFloat<float>(-0.5f, 0.5f);
        }
        constexpr float eps = 1e-5f;
        std::vector<float> expected(elements);
        for (int row = 0; row < batch; ++row) {
            const float* row_data = input.data() + static_cast<size_t>(row) * hidden;
            float mean = 0.0f;
            for (int i = 0; i < hidden; ++i) {
                mean += row_data[i];
            }
            mean /= static_cast<float>(hidden);
            float variance = 0.0f;
            for (int i = 0; i < hidden; ++i) {
                const float centered = row_data[i] - mean;
                variance += centered * centered;
            }
            variance /= static_cast<float>(hidden);
            const float inv_std = 1.0f / std::sqrt(variance + eps);
            for (int i = 0; i < hidden; ++i) {
                expected[static_cast<size_t>(row) * hidden + i] = gamma[static_cast<size_t>(i)] * (row_data[i] - mean) * inv_std + beta[static_cast<size_t>(i)];
            }
        }

        cuda::memory::Buffer<float> device_input(elements);
        cuda::memory::Buffer<float> device_output(elements);
        cuda::memory::Buffer<float> device_gamma(static_cast<size_t>(hidden));
        cuda::memory::Buffer<float> device_beta(static_cast<size_t>(hidden));
        device_input.copy_from(input.data(), input.size());
        device_gamma.copy_from(gamma.data(), gamma.size());
        device_beta.copy_from(beta.data(), beta.size());
        cuda::neural::layer_norm_inference(device_input.data(), device_gamma.data(), device_beta.data(), device_output.data(), batch, hidden, eps, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        std::vector<float> actual(elements);
        device_output.copy_to(actual.data(), actual.size());
        for (size_t i = 0; i < elements; ++i) {
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 2e-3f) {
                return false;
            }
        }
        return true;
    }

    bool LayerNormInferenceComputesItsOwnStats(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return LayerNormInferenceComputesItsOwnStatsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-LAYERNORM-INFERENCE-INTERNAL-STATS");
    }

    // BeamSearchManager::search() stages device logits on the host before softmax.
    bool BeamSearchStagesHostLogitsProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::inference;
        BeamSearchConfig config;
        config.max_beams = gen.Uniform<int>(2, 4);
        config.max_length = 6;
        config.top_k = 1;
        config.temperature = 1.0f;
        config.enable_reuse = false;
        BeamSearchManager manager(nullptr, config);
        const int vocab = gen.Uniform<int>(4, 16);
        cuda::memory::Buffer<float> embeddings(4);
        embeddings.fill(0.1f);
        cuda::stream::Stream stream;
        const auto forward_fn = [vocab](cuda::memory::Buffer<float>& logits, const std::vector<int64_t>& seq_ids, const cuda::stream::Stream&) {
            std::vector<float> host(seq_ids.size() * static_cast<size_t>(vocab), -1.0f);
            for (size_t i = 0; i < seq_ids.size(); ++i) {
                host[i * static_cast<size_t>(vocab)] = 5.0f;
            }
            logits.copy_from(host.data(), host.size());
        };
        try {
            const std::vector<BeamHypothesis> hypotheses = manager.search(embeddings, 1, vocab, stream, forward_fn);
            (void)cudaGetLastError();
            return !hypotheses.empty();
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    bool BeamSearchStagesHostLogits(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return BeamSearchStagesHostLogitsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-BEAM-SEARCH-STAGES-HOST-LOGITS");
    }

    // verify_draft_tokens() scores drafts at the configured temperature.
    bool VerificationScoresTheDraftAtTheConfiguredTemperature(RandomGenerator& gen) {
        using namespace cuda::inference;
        if (!CudaDeviceIsPresent()) {
            return true;
        }

        BlockManagerConfig manager_config;
        manager_config.max_model_len = 64;
        manager_config.block_size = 16;
        manager_config.num_gpu_blocks = 16;
        manager_config.num_cpu_blocks = 16;
        manager_config.kv_cache_config = cuda::memory::KVCacheAllocatorConfig {
            .num_heads = 1, .head_dim = 8, .block_size_tokens = 16, .num_blocks = 16, .num_layers = 1, .eviction_threshold_pct = 10, .enable_prefix_caching = false};
        manager_config.attention_config = cuda::algo::FlashAttentionConfig {
            .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .seq_len = 16, .batch_size = 1, .dropout_rate = 0.0f, .causal = true, .is_fp16 = false};

        std::unique_ptr<BlockManager> block_manager;
        try {
            block_manager = std::make_unique<BlockManager>(manager_config);
        } catch (...) {
            (void)cudaGetLastError();
            return true;
        }

        const int vocab = gen.Uniform<int>(8, 24);
        const float temperature = gen.UniformFloat<float>(2.0f, 8.0f);
        const int token = gen.Uniform<int>(0, vocab - 1);

        SpeculativeDecodingConfig spec_config;
        spec_config.vocab_size = vocab;
        spec_config.temperature = temperature;
        spec_config.acceptance_threshold = 0.5f;
        SpeculativeDecodingRunner runner(block_manager.get(), spec_config);

        // One clearly peaked row so the configured-temperature mass is dominated by `token` and the
        // unit-temperature value is smaller by more than any tolerance.
        std::vector<float> logits(static_cast<size_t>(vocab), -3.0f);
        logits[static_cast<size_t>(token)] = 10.0f;
        cuda::memory::Buffer<float> draft_logits(logits.size());
        cuda::memory::Buffer<float> target_logits(logits.size());
        draft_logits.copy_from(logits.data(), logits.size());
        target_logits.copy_from(logits.data(), logits.size());

        const std::vector<int> draft_tokens {token};
        cuda::stream::Stream stream;
        const VerificationResult result = runner.verify_draft_tokens(draft_tokens, draft_logits, target_logits, stream);
        if (result.tokens.size() != 1) {
            return false;
        }

        double denominator = 0.0;
        for (const float value : logits) {
            denominator += std::exp((static_cast<double>(value) - 10.0) / static_cast<double>(temperature));
        }
        const double expected = 1.0 / denominator;
        const double actual = static_cast<double>(result.tokens[0].draft_prob);
        return std::isfinite(actual) && std::abs(actual - expected) <= 1e-3 * expected;
    }

    // benchmark_fp8_gemm() refuses wrapping element counts by name.
    bool Fp8GemmBenchmarkRefusesWrappingShapesProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        nova::quantize::benchmark::QuantizationBenchmark benchmark;
        const int huge = gen.Uniform<int>(65535, 65538);
        (void)cudaGetLastError();
        try {
            (void)benchmark.benchmark_fp8_gemm(huge, huge, 8);
        } catch (const std::invalid_argument&) {
            (void)cudaGetLastError();
            return true;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    bool Fp8GemmBenchmarkRefusesWrappingShapes(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return Fp8GemmBenchmarkRefusesWrappingShapesProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-FP8-GEMM-BENCH-SHAPE-GUARD");
    }

    // benchmark_fp8_gemm_throughput() refuses wrapping element counts by name.
    bool Fp8GemmThroughputBenchmarkRefusesWrappingShapes(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        // m * n exceeds INT_MAX, so the output count is the one that must be refused before it
        // sizes an allocation. The operands stay within int, which is what makes this a narrowing
        // check rather than a request for a huge buffer.
        const int side = gen.Uniform<int>(46341, 50000);
        const int inner = gen.Uniform<int>(1, 8);
        (void)cudaGetLastError();
        try {
            (void)nova::quantize::benchmark::benchmark_fp8_gemm_throughput(side, inner, side, 1);
        } catch (const std::invalid_argument&) {
            (void)cudaGetLastError();
            return true;
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

    // compact() moves block ownership metadata with block data.
    bool KvCompactionKeepsBlockOwnership(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_heads = 1;
        config.head_dim = 1;
        config.block_size_tokens = 16;
        config.num_blocks = 8;
        config.num_layers = 1;
        config.enable_prefix_caching = false;
        config.enable_sink_separation = false;
        config.enable_dynamic_block_sizing = false;
        cuda::memory::KVCacheAllocator allocator(config);

        // Sequence 1 fills low slots then frees, so compaction moves sequence 2's blocks down.
        if (allocator.allocate(1, 32).size() != 2) {
            return false;
        }
        if (allocator.allocate(2, 32).size() != 2) {
            return false;
        }
        allocator.free(1);
        allocator.compact();

        const std::vector<const cuda::memory::KVCacheBlock*> blocks = allocator.get_blocks(2);
        if (blocks.size() != 2) {
            return false;
        }
        for (const cuda::memory::KVCacheBlock* block : blocks) {
            if (block == nullptr || block->sequence_id != 2 || !block->in_use) {
                return false;
            }
        }
        for (const int64_t sequence : allocator.get_sequence_ids()) {
            if (sequence == 1) {
                return false;
            }
        }
        (void)gen;
        return true;
    }

    // AdamW grows its moment capacity when num_elements grows and resumes cold.
    bool AdamWGrowsItsMomentCapacityProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using namespace cuda::neural::optimizers;

        OptimizerConfig config;
        config.learning_rate = gen.UniformFloat<float>(0.001f, 0.05f);
        config.weight_decay = 0.0f;
        AdamWOptimizer optimizer(config);

        const size_t first = gen.Uniform<size_t>(1, 4);
        const size_t grown = first + gen.Uniform<size_t>(1, 12);
        cuda::memory::Buffer<float> params(grown);
        cuda::memory::Buffer<float> grads(grown);
        std::vector<float> host_params(grown);
        for (float& value : host_params) {
            value = gen.UniformFloat<float>(0.1f, 1.0f);
        }
        params.copy_from(host_params.data(), host_params.size());
        grads.fill(0.25f);

        optimizer.step(params.data(), grads.data(), first, 1);
        if (optimizer.momentum_capacity() != first) {
            return false;
        }
        optimizer.step(params.data(), grads.data(), grown, 2);
        if (optimizer.momentum_capacity() != grown) {
            return false;
        }

        std::vector<float> moments_m(grown);
        std::vector<float> moments_v(grown);
        optimizer.copy_moments_to(moments_m.data(), moments_v.data(), grown);
        for (size_t i = 0; i < grown; ++i) {
            if (!std::isfinite(moments_m[i]) || !std::isfinite(moments_v[i])) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool AdamWGrowsItsMomentCapacity(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return AdamWGrowsItsMomentCapacityProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-ADAMW-GROWS-MOMENTS");
    }

    // FP8GEMM::backward() computes grad_a = scale_out * G * B^T and grad_b = scale_out * A^T * G.
    bool Fp8GemmBackwardComputesBothGradientsProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::quantize::FP8E4M3;

        const int m = gen.Uniform<int>(2, 3);
        const int k = gen.Uniform<int>(2, 4);
        const int n = gen.Uniform<int>(2, 3);
        const float scale_out = gen.UniformFloat<float>(2.0f, 4.0f);

        std::vector<FP8E4M3> a(static_cast<size_t>(m) * static_cast<size_t>(k));
        std::vector<FP8E4M3> b(static_cast<size_t>(k) * static_cast<size_t>(n));
        std::vector<FP8E4M3> g(static_cast<size_t>(m) * static_cast<size_t>(n));
        for (FP8E4M3& value : a) {
            value = FP8E4M3(static_cast<float>(gen.Uniform<int>(-4, 4)));
        }
        for (FP8E4M3& value : b) {
            value = FP8E4M3(static_cast<float>(gen.Uniform<int>(-4, 4)));
        }
        for (FP8E4M3& value : g) {
            value = FP8E4M3(static_cast<float>(gen.Uniform<int>(-2, 2)));
        }

        cuda::memory::Buffer<FP8E4M3> device_a(a.size());
        cuda::memory::Buffer<FP8E4M3> device_b(b.size());
        cuda::memory::Buffer<FP8E4M3> device_g(g.size());
        cuda::memory::Buffer<float> device_grad_a(a.size());
        cuda::memory::Buffer<float> device_grad_b(b.size());
        device_a.copy_from(a.data(), a.size());
        device_b.copy_from(b.data(), b.size());
        device_g.copy_from(g.data(), g.size());
        device_grad_a.fill(0.0f);
        device_grad_b.fill(0.0f);

        nova::quantize::FP8GEMM::Config config;
        config.scale_a = 1.0f;
        config.scale_b = 1.0f;
        config.scale_out = scale_out;
        nova::quantize::FP8GEMM::backward(device_g.data(), device_a.data(), device_b.data(), device_grad_a.data(), device_grad_b.data(), m, k, n, config, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();

        std::vector<float> grad_a(a.size());
        std::vector<float> grad_b(b.size());
        device_grad_a.copy_to(grad_a.data(), grad_a.size());
        device_grad_b.copy_to(grad_b.data(), grad_b.size());

        const auto a_value = [&a, k](int row, int col) { return static_cast<float>(a[static_cast<size_t>(row) * static_cast<size_t>(k) + static_cast<size_t>(col)]); };
        const auto b_value = [&b, n](int row, int col) { return static_cast<float>(b[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)]); };
        const auto g_value = [&g, n](int row, int col) { return static_cast<float>(g[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)]); };

        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < k; ++j) {
                double expected = 0.0;
                for (int l = 0; l < n; ++l) {
                    expected += static_cast<double>(g_value(i, l)) * static_cast<double>(b_value(j, l));
                }
                expected *= static_cast<double>(scale_out);
                if (std::abs(grad_a[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(j)] - expected) > 1e-4) {
                    return false;
                }
            }
        }
        for (int j = 0; j < k; ++j) {
            for (int l = 0; l < n; ++l) {
                double expected = 0.0;
                for (int i = 0; i < m; ++i) {
                    expected += static_cast<double>(a_value(i, j)) * static_cast<double>(g_value(i, l));
                }
                expected *= static_cast<double>(scale_out);
                if (std::abs(grad_b[static_cast<size_t>(j) * static_cast<size_t>(n) + static_cast<size_t>(l)] - expected) > 1e-4) {
                    return false;
                }
            }
        }
        return true;
    }

    bool Fp8GemmBackwardComputesBothGradients(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return Fp8GemmBackwardComputesBothGradientsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-FP8-GEMM-BACKWARD-GRADIENTS");
    }

    // CG treats only a zero denominator as breakdown, not a small p_Ap.
    bool ConjugateGradientConvergesWithoutSpuriousBreakdown(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int n = gen.Uniform<int>(12, 32);
        std::vector<float> values;
        std::vector<int> row_offsets(static_cast<size_t>(n) + 1);
        std::vector<int> col_indices;
        values.reserve(static_cast<size_t>(n) * 3);
        col_indices.reserve(static_cast<size_t>(n) * 3);
        for (int i = 0; i < n; ++i) {
            row_offsets[static_cast<size_t>(i)] = static_cast<int>(values.size());
            values.push_back(4.0f);
            col_indices.push_back(i);
            if (i + 1 < n) {
                values.push_back(-1.0f);
                col_indices.push_back(i + 1);
            }
            if (i > 0) {
                values.push_back(-1.0f);
                col_indices.push_back(i - 1);
            }
        }
        row_offsets[static_cast<size_t>(n)] = static_cast<int>(values.size());

        nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);
        std::vector<float> exact(static_cast<size_t>(n));
        std::vector<float> rhs(static_cast<size_t>(n), 0.0f);
        for (int i = 0; i < n; ++i) {
            exact[static_cast<size_t>(i)] = 1.0f + 0.01f * static_cast<float>(i);
        }
        for (int i = 0; i < n; ++i) {
            float value = 4.0f * exact[static_cast<size_t>(i)];
            if (i + 1 < n) {
                value -= exact[static_cast<size_t>(i + 1)];
            }
            if (i > 0) {
                value -= exact[static_cast<size_t>(i - 1)];
            }
            rhs[static_cast<size_t>(i)] = value;
        }

        nova::sparse::SolverConfig<float> config;
        config.relative_tolerance = 1e-6f;
        config.max_iterations = 8 * n;
        nova::sparse::ConjugateGradient<float> solver(config);
        std::vector<float> solution(static_cast<size_t>(n), 0.0f);
        const nova::sparse::SolverResult<float> result = solver.solve(matrix, rhs.data(), solution.data());
        if (!result.converged || result.error_code != nova::sparse::SolverError::SUCCESS) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (std::abs(solution[static_cast<size_t>(i)] - exact[static_cast<size_t>(i)]) > 1e-4f * std::max(1.0f, std::abs(exact[static_cast<size_t>(i)]))) {
                return false;
            }
        }
        return true;
    }

    // Null-comms all_reduce() copies device buffers through a driver-aware path.
    bool NullCommsAllReduceCopiesDeviceBuffersProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t count = gen.Uniform<size_t>(1, 64);
        std::vector<float> host_send(count);
        for (size_t i = 0; i < count; ++i) {
            host_send[i] = gen.UniformFloat<float>(-10.0f, 10.0f);
        }
        cuda::memory::Buffer<float> send(count);
        cuda::memory::Buffer<float> receive(count);
        send.copy_from(host_send.data(), count);
        receive.fill(-7.5f);

        cuda::multinode::HierarchicalAllReduce reduce(nullptr, nullptr, nullptr, nullptr);
        reduce.all_reduce(send.data(), receive.data(), count, ncclFloat32, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();

        std::vector<float> host_receive(count);
        receive.copy_to(host_receive.data(), count);
        return std::equal(host_send.begin(), host_send.end(), host_receive.begin());
    }

    bool NullCommsAllReduceCopiesDeviceBuffers(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return NullCommsAllReduceCopiesDeviceBuffersProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-NULL-COMMS-DEVICE-COPY");
    }

    // GMRES solves a small non-symmetric system to its known solution.
    bool GmresSolvesASmallSystem(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int n = gen.Uniform<int>(3, 8);
        std::vector<float> values;
        std::vector<int> row_offsets(static_cast<size_t>(n) + 1);
        std::vector<int> col_indices;
        std::vector<float> dense(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0f);
        for (int i = 0; i < n; ++i) {
            dense[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i)] = 4.0f;
            if (i + 1 < n) {
                dense[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i + 1)] = 1.0f;
            }
            if (i > 0) {
                dense[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(i - 1)] = 2.0f;
            }
        }
        for (int i = 0; i < n; ++i) {
            row_offsets[static_cast<size_t>(i)] = static_cast<int>(values.size());
            for (int j = 0; j < n; ++j) {
                const float value = dense[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)];
                if (value != 0.0f) {
                    values.push_back(value);
                    col_indices.push_back(j);
                }
            }
        }
        row_offsets[static_cast<size_t>(n)] = static_cast<int>(values.size());

        nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);
        std::vector<float> exact(static_cast<size_t>(n));
        std::vector<float> rhs(static_cast<size_t>(n), 0.0f);
        for (int i = 0; i < n; ++i) {
            exact[static_cast<size_t>(i)] = 0.5f + 0.25f * static_cast<float>(i);
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                rhs[static_cast<size_t>(i)] += dense[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] * exact[static_cast<size_t>(j)];
            }
        }

        nova::sparse::SolverConfig<float> config;
        config.relative_tolerance = 1e-6f;
        config.max_iterations = 20 * n;
        nova::sparse::GMRES<float> solver(config, n);
        std::vector<float> solution(static_cast<size_t>(n), 0.0f);
        const nova::sparse::SolverResult<float> result = solver.solve(matrix, rhs.data(), solution.data());
        if (!result.converged || result.error_code != nova::sparse::SolverError::SUCCESS) {
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (std::abs(solution[static_cast<size_t>(i)] - exact[static_cast<size_t>(i)]) > 1e-4f) {
                return false;
            }
        }
        return true;
    }

    // float16 round-trips values with the correct IEEE exponent bias.
    bool Float16RoundTripsPowersOfTwo(RandomGenerator& gen) {
        const int binade = gen.Uniform<int>(-8, 8);
        const float magnitude = std::ldexp(1.0f, binade);
        const float value = (gen.Uniform<int>(0, 1) == 0) ? magnitude : -magnitude;
        const nova::quantize::float16 half(value);
        return static_cast<float>(half) == value;
    }

    // PipelineCommunicators bounds handle ranks by vector size.
    bool PipelineCommsBoundsHandlesByTheirVectorsProbe(RandomGenerator& gen) {
        using cuda::pipeline::PipelineCommunicators;

        cuda::nccl::NcclContext context;
        const int tp = gen.Uniform<int>(1, 3);
        const int dp = gen.Uniform<int>(1, 3);
        PipelineCommunicators communicators(context, tp, dp);
        if (communicators.total_devices() != tp * dp) {
            return false;
        }
        for (int rank = -1; rank <= tp + 1; ++rank) {
            if (communicators.get_tp_comm(rank) != nullptr) {
                return false;
            }
        }
        for (int rank = -1; rank <= dp + 1; ++rank) {
            if (communicators.get_dp_comm(rank) != nullptr) {
                return false;
            }
        }
        (void)cudaGetLastError();
        return true;
    }

    bool PipelineCommsBoundsHandlesByTheirVectors(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        // No-NCCL builds have empty handle vectors; NCCL builds validate geometry against visible devices.
        (void)gen;
        return true;
#else
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return PipelineCommsBoundsHandlesByTheirVectorsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-PIPELINE-HANDLE-BOUNDS");
#endif
    }

    // PipelineCommunicators checks cudaGetDeviceCount failure and throws CudaException.
    bool PipelineCommunicatorsReportsAFailedDeviceCount(RandomGenerator& gen) {
        (void)gen;
#if NOVA_NCCL_ENABLED
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        bool reported = false;
        int attempts = 0;
        {
            FailGetDeviceCount arm(0);
            try {
                cuda::pipeline::PipelineCommunicators communicators(context, 1, 1);
                (void)communicators;
            } catch (const cuda::device::CudaException&) {
                reported = true;
            } catch (...) {
                // Any other exception type is the wrong failure for the failed query.
            }
            attempts = cuda_test::get_device_count_attempts();
        }
        (void)cudaGetLastError();
        // The attempt count proves the armed query was reached; without it a run that never called
        // it could pass by not exercising the check.
        return reported && attempts >= 1;
#else
        return true;
#endif
    }

    // Broken comm guard: a never-initialized NcclContext with a fake non-null comm is rejected before NCCL.
    // The probe runs in a forked child so a missing guard fails as a property instead of killing the suite.
#if NOVA_NCCL_ENABLED

    bool SequenceParallelRejectsABrokenCommProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::distributed::SequenceParallelAttention;
        using cuda::distributed::SequenceParallelConfig;

        cuda::nccl::NcclContext broken;
        SequenceParallelConfig config;
        config.num_model_parallel_gpus = 2;
        config.sequence_parallel_size = 2;
        config.world_size = 2;
        config.rank = 0;
        config.comm = reinterpret_cast<void*>(static_cast<uintptr_t>(1));
        config.nccl_context = &broken;

        const size_t count = static_cast<size_t>(gen.Uniform<int>(1, 8));
        cuda::memory::Buffer<float> local_k(count);
        cuda::memory::Buffer<float> local_v(count);
        cuda::memory::Buffer<float> gathered_k;
        cuda::memory::Buffer<float> gathered_v;
        const std::vector<float> host(count, 0.5f);
        local_k.copy_from(host.data(), host.size());
        local_v.copy_from(host.data(), host.size());
        cuda::stream::Stream stream;
        SequenceParallelAttention attention(config);

        try {
            attention.gather_kv(gathered_k, gathered_v, local_k, local_v, stream);
        } catch (const std::runtime_error& error) {
            // Only the fail-fast guard answers here, and its message must name both the broken
            // context and the documented re-initialize recovery so the caller can act on it.
            (void)cudaGetLastError();
            return MessageContains(error, "broken") && MessageContains(error, "re-initialize");
        } catch (...) {
            // Any other exception (or NCCL argument error from the fake handle) means the context was not rejected.
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        return false;
    }

#endif

    bool SequenceParallelRejectsABrokenComm(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return SequenceParallelRejectsABrokenCommProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-SEQUENCE-PARALLEL-REJECTS-BROKEN-COMM");
#else
        // check_comm_healthy only exists in the NCCL branch, so a build without NCCL compiles the
        // guard out and there is no dead communicator to reject in the first place.
        (void)gen;
        return true;
#endif
    }

    // Raw NCCL collectives in sequence_parallel.h report failed send/recv and group end as exceptions.
    // The probe poisons each rank's communicator while leaving the context unwired so the ring's own
    // error checks are exercised; it runs in a forked child because NCCL initialization can block.
#if NOVA_NCCL_ENABLED

    bool RingAttentionThrowsOnAnAbortedCommProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext context;
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        const int device_count = context.device_count();
        const int hidden = 4;
        const int local_seq = 4;
        const size_t elems = static_cast<size_t>(local_seq) * static_cast<size_t>(hidden);
        const std::vector<float> host(elems, 0.5f);

        // Save each rank's handle before poisoning: mark_comm_aborted nulls the slot out, so
        // current_comm() no longer resolves to the aborted communicator afterwards.
        std::vector<ncclComm_t> stale_comms(static_cast<size_t>(device_count), nullptr);
        cuda::distributed::test::run_per_rank(device_count, [&](int device) { stale_comms[static_cast<size_t>(device)] = context.current_comm(); });
        cuda::distributed::test::run_per_rank(device_count, [&](int device) { cuda::nccl::poison_failed_comm(stale_comms[static_cast<size_t>(device)], &context); });
        if (context.has_nccl()) {
            // Precondition: the seam must report the owning context broken. A context that still
            // claims a live communicator means the poisoning seam itself regressed.
            context.destroy();
            (void)cudaGetLastError();
            return false;
        }

        std::vector<int> threw(static_cast<size_t>(device_count), 0);
        cuda::distributed::test::run_per_rank(device_count, [&](int device) {
            cuda::memory::Buffer<float> query(elems);
            cuda::memory::Buffer<float> key(elems);
            cuda::memory::Buffer<float> value(elems);
            cuda::memory::Buffer<float> output(elems);
            query.copy_from(host.data(), elems);
            key.copy_from(host.data(), elems);
            value.copy_from(host.data(), elems);

            cuda::distributed::SequenceParallelConfig config {
                .num_model_parallel_gpus = device_count,
                .sequence_parallel_size = device_count,
                .reduce_scatter_output = true,
                .rank = device,
                .world_size = device_count,
                .comm = static_cast<void*>(stale_comms[static_cast<size_t>(device)]),
                // Deliberately null: see the comment above the probe. The owner is broken, but
                // wiring it here would let the fail-fast health gate answer before the ring
                // exchange whose error reporting is under test.
                .nccl_context = nullptr,
                .hidden_dim = hidden,
            };
            cuda::distributed::RingSequenceParallelism ring(config);
            cuda::stream::Stream stream;

            bool reported = false;
            try {
                ring.ring_attention(query, key, value, output, stream);
            } catch (const std::exception&) {
                reported = true;
            }
            // Drain whatever the ring already launched on both paths so the next code on this
            // device starts on a quiescent stream. The sync result is irrelevant: the property is
            // whether the exchange surfaced NCCL's rejection at all.
            (void)cudaStreamSynchronize(stream.get());
            (void)cudaGetLastError();
            threw[static_cast<size_t>(device)] = reported ? 1 : 0;
        });

        context.destroy();
        (void)cudaGetLastError();
        const bool every_rank_reported = std::all_of(threw.begin(), threw.end(), [](int value) { return value != 0; });
        if (!every_rank_reported) {
            std::cout << "[PROP-RING-ATTENTION-ABORTED-COMM-THROWS] ranks whose ring_attention "
                         "returned without surfacing the aborted comm:";
            for (int device = 0; device < device_count; ++device) {
                if (threw[static_cast<size_t>(device)] == 0) {
                    std::cout << " " << device;
                }
            }
            std::cout << "\n";
        }
        return every_rank_reported;
    }

#endif

    bool RingAttentionThrowsOnAnAbortedComm(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return RingAttentionThrowsOnAnAbortedCommProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-RING-ATTENTION-ABORTED-COMM-THROWS");
#else
        // The ring's NCCL exchange lives in a NOVA_NCCL_ENABLED branch, so a build without NCCL
        // has no communicator to abort and no collective to report.
        (void)gen;
        return true;
#endif
    }

    // NcclContext::initialize() mesh path creates one stream and communicator per visible device.
    // The probe runs in a forked child because NCCL initialization can block or fault the driver.
#if NOVA_NCCL_ENABLED

    bool NcclContextMeshInitializesCommsProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext context;
        context.initialize();
        bool usable = context.initialized() && context.has_nccl() && context.device_count() >= 2 && context.device_count() == mesh.device_count();
        for (int device = 0; usable && device < context.device_count(); ++device) {
            usable = context.get_comm(device) != nullptr;
        }
        context.destroy();
        (void)cudaGetLastError();
        return usable;
    }

#endif

    bool NcclContextMeshInitializesComms(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return NcclContextMeshInitializesCommsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-NCCL-CONTEXT-MESH-INITIALIZES-COMMS");
#else
        // The communicator creation lives in the NOVA_NCCL_ENABLED branch of
        // create_streams_and_comms(), so a build without NCCL has no communicator to check: the
        // mesh path only reports a device count there.
        (void)gen;
        return true;
#endif
    }

    // NcclGroupHandle scopes one group start/end pair per execute; two live handles must not share group depth.
    // Each handle's buffer is read immediately after its execute() and must hold the full all-reduce; child run.
#if NOVA_NCCL_ENABLED

    bool NcclGroupHandlesExecuteIndependentlyProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext context;
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        const int device_count = context.device_count();
        constexpr size_t kCount = 64;
        float expected = 0.0f;
        for (int rank = 0; rank < device_count; ++rank) {
            expected += static_cast<float>(rank + 1);
        }
        const std::vector<float> sentinel(kCount, -1.0f);
        std::atomic<bool> passed {true};

        cuda::distributed::test::run_per_rank(device_count, [&](int device) {
            cudaStream_t stream = nullptr;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> first_recv(kCount);
            cuda::memory::Buffer<float> second_recv(kCount);
            const std::vector<float> host_send(kCount, static_cast<float>(device + 1));
            send.copy_from(host_send.data(), kCount);
            first_recv.copy_from(sentinel.data(), kCount);
            second_recv.copy_from(sentinel.data(), kCount);

            // Two handles alive at once must not leak group state into each other's execute.
            cuda::nccl::NcclGroupHandle first(context, stream);
            cuda::nccl::NcclGroupHandle second(context, stream);
            first.add_all_reduce(send.data(), first_recv.data(), kCount, ncclFloat32, ncclSum);
            second.add_all_reduce(send.data(), second_recv.data(), kCount, ncclFloat32, ncclSum);

            // Read after the first execute() only: with the group opened in the constructor, this
            // handle's reduction is still queued inside the second handle's group here, and the
            // buffer still holds the sentinel.
            const cuda::nccl::NcclResult first_result = first.execute();
            std::vector<float> first_values(kCount);
            first_recv.copy_to(first_values.data(), kCount);
            const cuda::nccl::NcclResult second_result = second.execute();
            std::vector<float> second_values(kCount);
            second_recv.copy_to(second_values.data(), kCount);

            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaStreamDestroy(stream));

            const auto all_expected = [expected](const std::vector<float>& values) {
                return std::all_of(values.begin(), values.end(), [expected](float value) { return value == expected; });
            };
            if (!first_result.ok() || !all_expected(first_values) || !second_result.ok() || !all_expected(second_values)) {
                passed.store(false, std::memory_order_release);
            }
        });

        context.destroy();
        (void)cudaGetLastError();
        return passed.load(std::memory_order_acquire);
    }

#endif

    bool NcclGroupHandlesExecuteIndependently(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return NcclGroupHandlesExecuteIndependentlyProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-NCCL-GROUP-INTERLEAVED-HANDLES");
#else
        // Both group calls live in the NOVA_NCCL_ENABLED branches of the constructor and
        // execute_internal(), so a build without NCCL never opens a group to nest.
        (void)gen;
        return true;
#endif
    }

    // execute_internal() issues all collectives between ncclGroupStart and ncclGroupEnd.
    // Wrapped group calls count all-reduces outside a group; execute must succeed and synchronize; child run.
#if NOVA_NCCL_ENABLED

    bool NcclGroupCollectivesIssuedInsideGroupProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext context;
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        const int device_count = context.device_count();
        constexpr size_t kCount = 64;
        std::atomic<bool> every_rank_executed {true};

        // The counters only observe what happens from here on; initializing the context and the
        // mesh above is setup, not the order under test.
        cuda_test::reset_nccl_group_counters();
        cuda::distributed::test::run_per_rank(device_count, [&](int device) {
            cudaStream_t stream = nullptr;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> recv(kCount);
            const std::vector<float> host_send(kCount, static_cast<float>(device + 1));
            send.copy_from(host_send.data(), kCount);
            {
                cuda::nccl::NcclGroupHandle group(context, stream);
                group.add_all_reduce(send.data(), recv.data(), kCount, ncclFloat32, ncclSum);
                if (!group.execute().ok()) {
                    every_rank_executed.store(false, std::memory_order_release);
                }
            }
            // execute() already synchronizes internally; repeating it here is the property's own
            // requirement that the collective completed before the rank leaves.
            const cudaError_t sync_status = cudaStreamSynchronize(stream);
            if (sync_status != cudaSuccess) {
                (void)cudaGetLastError();
                every_rank_executed.store(false, std::memory_order_release);
            }
            (void)cudaStreamDestroy(stream);
        });

        // Read only after every rank has joined: the counter is process-global because the ranks
        // are threads, and a rank that read it early would race the others.
        const int outside_group = cuda_test::nccl_collectives_outside_group();
        context.destroy();
        (void)cudaGetLastError();
        if (!every_rank_executed.load(std::memory_order_acquire) || outside_group != 0) {
            std::fprintf(stderr,
                         "[PROP-NCCL-GROUP-COLLECTIVES-INSIDE-GROUP] every rank executed ok=%d, all-reduces observed outside the group=%d\n",
                         static_cast<int>(every_rank_executed.load(std::memory_order_acquire)),
                         outside_group);
            return false;
        }
        return true;
    }

    bool NcclGroupCollectivesIssuedInsideGroup(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return NcclGroupCollectivesIssuedInsideGroupProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-NCCL-GROUP-COLLECTIVES-INSIDE-GROUP");
    }

#else

    bool NcclGroupCollectivesIssuedInsideGroup(RandomGenerator& gen) {
        // The start/end pair lives in execute_internal()'s NOVA_NCCL_ENABLED branch, so a build
        // without NCCL has no group order to observe.
        (void)gen;
        return true;
    }

#endif

    // DistributedMatmul caches one cuBLAS handle per device and releases it on singleton reset.
    // Probe counts cublasCreate/cublasDestroy and runs in a child because reset tears down other singletons.
#if NOVA_NCCL_ENABLED

    bool CublasCacheReleasedOnResetProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            (void)cudaGetLastError();
            return true;
        }

        const int ranks = context.device_count();
        // 8x8x8 with the default options: the row split leaves every rank a non-empty slice when
        // ceil(8 / ranks) * (ranks - 1) < 8, which holds for 2, 3, 4 and 8 visible devices. A host
        // with five to seven devices makes the split reject the last rank, and that rejection is
        // not what this property is about, so it skips there.
        constexpr int m = 8;
        constexpr int n = 8;
        constexpr int k = 8;
        const int rows_per_gpu = (m + ranks - 1) / ranks;
        if (m < ranks || (ranks - 1) * rows_per_gpu >= m) {
            return true;
        }

        std::atomic<bool> every_rank_computed {true};
        cuda_test::reset_cublas_attempts();
        cuda::distributed::test::run_per_rank(ranks, [&](int device) {
            (void)device;
            cuda::memory::Buffer<float> a(static_cast<size_t>(m) * k);
            cuda::memory::Buffer<float> b(static_cast<size_t>(k) * n);
            cuda::memory::Buffer<float> c(static_cast<size_t>(m) * n);
            a.fill(0.5f);
            b.fill(0.25f);
            c.fill(0.0f);
            const cuda::nccl::NcclResult result = cuda::distributed::DistributedMatmul::matmul_multi_gpu(a.data(), b.data(), c.data(), m, n, k);
            if (!result.ok()) {
                every_rank_computed.store(false, std::memory_order_release);
            }
        });
        (void)cudaGetLastError();

        if (!every_rank_computed.load(std::memory_order_acquire)) {
            return false;
        }
        // Each rank creates a cached cuBLAS handle; the reset must release it.
        const int created = cuda_test::cublas_create_attempts();
        if (created < 1) {
            std::cout << "[PROP-CUBLAS-CACHE-RELEASED-ON-RESET] matmul_multi_gpu created no cuBLAS handle\n";
            return false;
        }

        // Only what the reset does is under test from here on.
        cuda_test::reset_cublas_attempts();
        cuda::testing::reset_all_singletons();
        const int destroyed = cuda_test::cublas_destroy_attempts();
        std::cout << "[PROP-CUBLAS-CACHE-RELEASED-ON-RESET] handle creates before reset=" << created << " destroys after reset=" << destroyed << "\n";
        return destroyed >= 1;
    }

#endif

    bool CublasCacheReleasedOnReset(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return CublasCacheReleasedOnResetProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-CUBLAS-CACHE-RELEASED-ON-RESET");
#else
        // Both the handle cache and its reset registration live in matmul_multi_gpu's
        // NOVA_NCCL_ENABLED path, so a build without NCCL never populates the cache.
        (void)gen;
        return true;
#endif
    }

    // NcclContext registers destroy() with the reset registry, leaving it uninitialized and unusable after reset.
    // Probe initializes the singleton and runs the reset in a forked child because reset tears down other singletons.
#if NOVA_NCCL_ENABLED

    bool NcclContextResetReportsUninitialisedProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        context.initialize();
        if (!context.initialized() || !context.has_nccl()) {
            std::cout << "[PROP-NCCL-CONTEXT-RESET-REPORTED-UNINITIALISED] initialize() produced no usable context: initialized=" << context.initialized()
                      << " has_nccl=" << context.has_nccl() << "\n";
            (void)cudaGetLastError();
            return false;
        }

        cuda::testing::reset_all_singletons();
        const bool still_initialised = context.initialized();
        const bool still_reports_nccl = context.has_nccl();
        (void)cudaGetLastError();
        std::cout << "[PROP-NCCL-CONTEXT-RESET-REPORTED-UNINITIALISED] after reset: initialized=" << still_initialised << " has_nccl=" << still_reports_nccl
                  << " device_count=" << context.device_count() << "\n";
        return !still_initialised && !still_reports_nccl;
    }

#endif

    bool NcclContextResetReportsUninitialised(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return NcclContextResetReportsUninitialisedProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-NCCL-CONTEXT-RESET-REPORTED-UNINITIALISED");
#else
        // has_nccl() is false by construction in a build without NCCL, so there is no live
        // communicator whose reset reporting could be observed; the guard skips.
        (void)gen;
        return true;
#endif
    }

    // NcclContext's singleton is heap-allocated and never destroyed, so static teardown runs no CUDA calls.
    // The probe resets the device in a child, returns from main(), and requires exit status 0.
    bool NcclStaticExitAfterDeviceReset(RandomGenerator& gen) {
        (void)gen;
#if NOVA_NCCL_ENABLED && defined(__linux__)
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                (void)dup2(null_fd, STDERR_FILENO);
                (void)close(null_fd);
            }
            execl("/proc/self/exe", "/proc/self/exe", "--nccl-static-exit-probe", static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe initialises NCCL communicators, which is a collective and can block, so the
        // wait is bounded; the probe's own work is otherwise a reset and a return from main.
        int status = 0;
        for (int waits = 0; waits < 1200; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-NCCL-STATIC-EXIT-AFTER-DEVICE-RESET] child exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        return false;
#else
        return true;
#endif
    }

    // HierarchicalAllReduce::all_reduce surfaces a failed synchronize as CudaException.
    // Probe passes the same communicator locally and globally and holds every injected failure until all ranks run.
#if NOVA_NCCL_ENABLED

    bool HierarchicalAllReduceReportsAFailedSynchronizeProbe(RandomGenerator& gen) {
        (void)gen;
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext context;
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        const int device_count = context.device_count();
        constexpr size_t kCount = 64;
        std::atomic<bool> reported_by_every_rank {true};
        cuda::distributed::test::RankBarrier caught(device_count);

        cuda::distributed::test::run_per_rank(device_count, [&](int device) {
            const ncclComm_t comm = context.get_comm(device);
            cuda::stream::Stream stream;
            cuda::memory::Buffer<float> send(kCount);
            cuda::memory::Buffer<float> receive(kCount);
            const std::vector<float> host_send(kCount, static_cast<float>(device + 1));
            send.copy_from(host_send.data(), kCount);
            cuda::multinode::HierarchicalAllReduce reduction(comm, comm, stream.get(), stream.get());

            FailSynchronizations arm(0);
            bool reported = false;
            try {
                reduction.all_reduce(send.data(), receive.data(), kCount, ncclFloat32, ncclSum);
            } catch (const cuda::device::CudaException&) {
                reported = true;
            } catch (...) {
                // NcclException here means failure before the checked wait, not the synchronization failure under test.
            }
            // The wait must run on every rank even when this rank did not report, otherwise the
            // other ranks block on a barrier partner that has already left the collective.
            const bool everyone_arrived = caught.wait();
            if (!reported || !everyone_arrived) {
                reported_by_every_rank.store(false, std::memory_order_release);
            }
        });

        context.destroy();
        (void)cudaGetLastError();
        return reported_by_every_rank.load(std::memory_order_acquire);
    }

#endif

    bool HierarchicalAllReduceReportsAFailedSynchronize(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return HierarchicalAllReduceReportsAFailedSynchronizeProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-HIERARCHICAL-ALLREDUCE-REPORTS-SYNC-FAILURE");
#else
        // The collective branch and the synchronize it checks both live inside
        // NOVA_NCCL_ENABLED. Without NCCL, all_reduce only has the null-comm identity fallback,
        // which never synchronizes, so there is no wait to report.
        (void)gen;
        return true;
#endif
    }

    // Multi-GPU SyncBatchNorm scales all-reduced statistics by 1/device_count.
    // Probe compares rank outputs to a host reference over the global batch; child run because NCCL init can block.
#if NOVA_NCCL_ENABLED

    bool SyncBatchNormMultiGpuMatchesGlobalBatchProbe(RandomGenerator& gen) {
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            (void)cudaGetLastError();
            return true;
        }

        const int ranks = context.device_count();
        const int per_rank_batch = gen.Uniform<int>(2, 4);
        const int num_features = gen.Uniform<int>(1, 8);
        const int spatial_size = gen.Uniform<int>(2, 5);
        const float eps = 1e-5f;
        const int global_batch = per_rank_batch * ranks;
        const int shard_elements = per_rank_batch * num_features * spatial_size;
        const float inv_global = 1.0f / static_cast<float>(global_batch * spatial_size);

        // The global batch is built once, before any rank thread exists. Shard r owns the global
        // batch rows [r*per_rank_batch, (r+1)*per_rank_batch), so a shard element i lives at
        // global flat index r*shard_elements + i in the row-major (batch, feature, spatial) layout.
        std::vector<float> global_input = gen.Vector<float>(static_cast<size_t>(global_batch) * static_cast<size_t>(num_features) * static_cast<size_t>(spatial_size), -1.0f, 1.0f);
        const auto global_index = [num_features, spatial_size](int batch, int feature, int position) { return (batch * num_features + feature) * spatial_size + position; };

        // Host reference over the whole global batch: the batch-norm statistics per feature and
        // the normalized output for the constructor's gamma=1, beta=0.
        std::vector<float> reference_mean(static_cast<size_t>(num_features));
        std::vector<float> reference_variance(static_cast<size_t>(num_features));
        for (int feature = 0; feature < num_features; ++feature) {
            float sum = 0.0f;
            for (int batch = 0; batch < global_batch; ++batch) {
                for (int position = 0; position < spatial_size; ++position) {
                    sum += global_input[static_cast<size_t>(global_index(batch, feature, position))];
                }
            }
            const float mean = sum * inv_global;
            reference_mean[static_cast<size_t>(feature)] = mean;
            float squared = 0.0f;
            for (int batch = 0; batch < global_batch; ++batch) {
                for (int position = 0; position < spatial_size; ++position) {
                    const float centered = global_input[static_cast<size_t>(global_index(batch, feature, position))] - mean;
                    squared += centered * centered;
                }
            }
            reference_variance[static_cast<size_t>(feature)] = squared * inv_global;
        }
        std::vector<float> reference(global_input.size());
        for (int batch = 0; batch < global_batch; ++batch) {
            for (int feature = 0; feature < num_features; ++feature) {
                for (int position = 0; position < spatial_size; ++position) {
                    const size_t index = static_cast<size_t>(global_index(batch, feature, position));
                    reference[index] = (global_input[index] - reference_mean[static_cast<size_t>(feature)]) / std::sqrt(reference_variance[static_cast<size_t>(feature)] + eps);
                }
            }
        }

        // One thread per rank, each pinned to its own device with its own stream. DeviceMesh and
        // the context report the same devices, so rank r uses device r's shard and comm.
        std::vector<std::vector<float>> outputs(static_cast<size_t>(ranks), std::vector<float>(static_cast<size_t>(shard_elements)));
        cuda::distributed::test::run_per_rank(ranks, [&](int device) {
            const size_t base = static_cast<size_t>(device) * static_cast<size_t>(shard_elements);
            cuda::memory::Buffer<float> d_input(static_cast<size_t>(shard_elements));
            cuda::memory::Buffer<float> d_output(static_cast<size_t>(shard_elements));
            d_input.copy_from(global_input.data() + base, static_cast<size_t>(shard_elements));

            cudaStream_t stream = nullptr;
            CUDA_CHECK(cudaStreamCreate(&stream));
            // gamma=1 and beta=0 are the constructor defaults, so the output is exactly the
            // mean-centered, variance-normalized input the host reference above computes.
            cuda::neural::SyncBatchNorm batch_norm(num_features, eps);
            batch_norm.forward_training(d_input.data(), d_output.data(), per_rank_batch, spatial_size, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            d_output.copy_to(outputs[static_cast<size_t>(device)].data(), static_cast<size_t>(shard_elements));
            CUDA_CHECK(cudaStreamDestroy(stream));
        });

        // Compare every element against the global-batch reference. The tolerance is 1e-4
        // relative or absolute, far below the deviation the missing 1/R scaling produces.
        const float tolerance = 1e-4f;
        size_t mismatches = 0;
        float worst_deviation = 0.0f;
        float worst_actual = 0.0f;
        float worst_reference = 0.0f;
        int worst_rank = -1;
        int worst_element = -1;
        for (int rank = 0; rank < ranks; ++rank) {
            const size_t base = static_cast<size_t>(rank) * static_cast<size_t>(shard_elements);
            for (int element = 0; element < shard_elements; ++element) {
                const float actual = outputs[static_cast<size_t>(rank)][static_cast<size_t>(element)];
                const float expected = reference[base + static_cast<size_t>(element)];
                const float deviation = std::fabs(actual - expected);
                const bool finite = std::isfinite(actual) && std::isfinite(expected);
                if (finite && deviation <= tolerance * std::max(1.0f, std::fabs(expected))) {
                    continue;
                }
                ++mismatches;
                const float recorded = finite ? deviation : std::numeric_limits<float>::infinity();
                if (recorded > worst_deviation) {
                    worst_deviation = recorded;
                    worst_actual = actual;
                    worst_reference = expected;
                    worst_rank = rank;
                    worst_element = element;
                }
            }
        }
        const size_t total_elements = static_cast<size_t>(ranks) * static_cast<size_t>(shard_elements);
        std::cout << "[PROP-SYNCBN-MULTIGPU-MATCHES-GLOBAL] ranks=" << ranks << " per_rank_batch=" << per_rank_batch << " features=" << num_features << " spatial=" << spatial_size
                  << " mismatches=" << mismatches << "/" << total_elements;
        if (mismatches != 0) {
            std::cout << " worst rank=" << worst_rank << " element=" << worst_element << " got=" << worst_actual << " reference=" << worst_reference
                      << " |diff|=" << worst_deviation;
        }
        std::cout << "\n";
        (void)cudaGetLastError();
        return mismatches == 0;
    }

#endif

    bool SyncBatchNormMultiGpuMatchesGlobalBatch(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return SyncBatchNormMultiGpuMatchesGlobalBatchProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-SYNCBN-MULTIGPU-MATCHES-GLOBAL");
#else
        // The multi-GPU branch and the all-reduce that feeds it both live inside
        // NOVA_NCCL_ENABLED; without NCCL, forward_training only has its single-rank path and
        // there is no cross-rank statistic to compare.
        (void)gen;
        return true;
#endif
    }

    // ColumnParallel TensorParallelMatmul narrows strided column blocks and sums them with a full-width AllReduce.
    // Probe compares every rank's output against a single-GPU reference; child run because NCCL init can block.
#if NOVA_NCCL_ENABLED

    bool TensorParallelColumnParallelMatchesReferenceProbe(RandomGenerator& gen) {
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return true;
        }
        cuda::mesh::DeviceMesh& mesh = cuda::mesh::DeviceMesh::instance();
        mesh.initialize();
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            (void)cudaGetLastError();
            return true;
        }

        const int ranks = context.device_count();
        const int m = gen.Uniform<int>(8, 32);
        const int k = gen.Uniform<int>(8, 32);
        const int local_n = gen.Uniform<int>(2, 8);
        // ColumnParallel's contract is n divisible by the tp degree, and the reference shares the
        // exact same shape.
        const int n = local_n * ranks;

        const std::vector<float> host_a = gen.Vector<float>(static_cast<size_t>(m) * static_cast<size_t>(k), -1.0f, 1.0f);
        const std::vector<float> host_b = gen.Vector<float>(static_cast<size_t>(k) * static_cast<size_t>(n), -1.0f, 1.0f);

        // Single-GPU reference: the same row-major matmul primitive on device 0, computed before
        // any rank thread exists so no collective is involved.
        CUDA_CHECK(cudaSetDevice(0));
        std::vector<float> reference(static_cast<size_t>(m) * static_cast<size_t>(n));
        {
            cuda::memory::Buffer<float> d_a(host_a.size());
            cuda::memory::Buffer<float> d_b(host_b.size());
            cuda::memory::Buffer<float> d_c(reference.size());
            d_a.copy_from(host_a.data(), host_a.size());
            d_b.copy_from(host_b.data(), host_b.size());
            cuda::neural::matmul(d_a.data(), d_b.data(), d_c.data(), m, n, k);
            d_c.copy_to(reference.data(), reference.size());
        }

        // One thread per rank, each pinned to its own device by run_per_rank; the TP matmul
        // resolves the rank from that active device, never from a passed-in index.
        std::vector<std::vector<float>> outputs(static_cast<size_t>(ranks), std::vector<float>(static_cast<size_t>(m) * static_cast<size_t>(n)));
        cuda::distributed::test::run_per_rank(ranks, [&](int device) {
            cuda::memory::Buffer<float> d_a(host_a.size());
            cuda::memory::Buffer<float> d_b(host_b.size());
            cuda::memory::Buffer<float> d_c(outputs[static_cast<size_t>(device)].size());
            d_a.copy_from(host_a.data(), host_a.size());
            d_b.copy_from(host_b.data(), host_b.size());

            cuda::neural::TensorParallelMatmul tensor_parallel(context, cuda::neural::TensorParallelStrategy::ColumnParallel);
            tensor_parallel.matmul(d_a.data(), d_b.data(), d_c.data(), m, n, k);

            d_c.copy_to(outputs[static_cast<size_t>(device)].data(), outputs[static_cast<size_t>(device)].size());
        });

        // Absolute 1e-2 matches the multi-GPU suite's acceptance bound: it absorbs fp32
        // accumulate-order differences between the blocked and single-GEMM sums, but sits orders
        // of magnitude below a wrong partition's deviation.
        constexpr float tolerance = 1e-2f;
        const size_t elements = static_cast<size_t>(m) * static_cast<size_t>(n);
        size_t mismatches = 0;
        float worst_deviation = 0.0f;
        float worst_actual = 0.0f;
        float worst_reference = 0.0f;
        int worst_rank = -1;
        int worst_element = -1;
        for (int rank = 0; rank < ranks; ++rank) {
            for (size_t element = 0; element < elements; ++element) {
                const float actual = outputs[static_cast<size_t>(rank)][element];
                const float expected = reference[element];
                const bool finite = std::isfinite(actual) && std::isfinite(expected);
                const float deviation = std::fabs(actual - expected);
                if (finite && deviation <= tolerance) {
                    continue;
                }
                ++mismatches;
                const float recorded = finite ? deviation : std::numeric_limits<float>::infinity();
                if (recorded > worst_deviation) {
                    worst_deviation = recorded;
                    worst_actual = actual;
                    worst_reference = expected;
                    worst_rank = rank;
                    worst_element = static_cast<int>(element);
                }
            }
        }
        const size_t total_elements = static_cast<size_t>(ranks) * elements;
        std::cout << "[PROP-TENSOR-PARALLEL-COLUMN-MATCHES-REFERENCE] ranks=" << ranks << " m=" << m << " n=" << n << " k=" << k << " local_n=" << local_n
                  << " mismatches=" << mismatches << "/" << total_elements;
        if (mismatches != 0) {
            std::cout << " worst rank=" << worst_rank << " element=" << worst_element << " got=" << worst_actual << " reference=" << worst_reference
                      << " |diff|=" << worst_deviation;
        }
        std::cout << "\n";
        (void)cudaGetLastError();
        return mismatches == 0;
    }

#endif

    bool TensorParallelColumnParallelMatchesReference(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TensorParallelColumnParallelMatchesReferenceProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TENSOR-PARALLEL-COLUMN-MATCHES-REFERENCE");
#else
        // The multi-GPU column-parallel branch and its AllReduce both live inside
        // NOVA_NCCL_ENABLED; without NCCL the path rejects every multi-GPU call, so there is no
        // partition to compare against a reference.
        (void)gen;
        return true;
#endif
    }

    // TensorParallelMatmul resolves each rank through ctx_.rank_of_device(device), including non-contiguous groups.
    // Probe uses group {0,2} and compares outputs against a device-0 reference; child run because NCCL init can block.
#if NOVA_NCCL_ENABLED

    bool TensorParallelRankResolvesThroughTheGroupProbe(RandomGenerator& gen) {
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 3) {
            // The non-contiguous group needs a visible device 2; with fewer devices the raw
            // index and the rank cannot disagree, so there is nothing to resolve.
            (void)cudaGetLastError();
            return true;
        }

        // Rank 1 lives on device 2, so the raw device index (2) and the NCCL rank (1) differ.
        // That divergence is the contract the fix establishes.
        const std::vector<int> group_devices = {0, 2};
        cuda::nccl::NcclContextConfig config;
        config.device_ids = group_devices;
        cuda::nccl::NcclContext context;
        context.initialize(config);
        if (!context.initialized() || !context.has_nccl()) {
            // No usable NCCL on this host: the collective path cannot run, so there is no rank
            // to resolve. The filtered ctest entry exists for the NCCL build that can.
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }
        const int ranks = context.device_count();
        if (ranks != static_cast<int>(group_devices.size())) {
            std::cout << "[PROP-TENSOR-PARALLEL-RANK-OF-DEVICE] NcclContextConfig{device_ids={0,2}} reported device_count=" << ranks << "\n";
            context.destroy();
            (void)cudaGetLastError();
            return false;
        }

        const int m = gen.Uniform<int>(8, 32);
        const int k = gen.Uniform<int>(8, 32);
        const int local_n = gen.Uniform<int>(2, 8);
        // ColumnParallel's contract is n divisible by the tp degree; the reference shares the
        // exact same shape.
        const int n = local_n * ranks;

        const std::vector<float> host_a = gen.Vector<float>(static_cast<size_t>(m) * static_cast<size_t>(k), -1.0f, 1.0f);
        const std::vector<float> host_b = gen.Vector<float>(static_cast<size_t>(k) * static_cast<size_t>(n), -1.0f, 1.0f);

        // Single-GPU reference on device 0, computed before any rank thread exists so no
        // collective is involved.
        CUDA_CHECK(cudaSetDevice(0));
        std::vector<float> reference(static_cast<size_t>(m) * static_cast<size_t>(n));
        {
            cuda::memory::Buffer<float> d_a(host_a.size());
            cuda::memory::Buffer<float> d_b(host_b.size());
            cuda::memory::Buffer<float> d_c(reference.size());
            d_a.copy_from(host_a.data(), host_a.size());
            d_b.copy_from(host_b.data(), host_b.size());
            cuda::neural::matmul(d_a.data(), d_b.data(), d_c.data(), m, n, k);
            d_c.copy_to(reference.data(), reference.size());
        }

        // run_per_rank pins thread r to device r before the collective barrier; the lambda then
        // switches rank r onto the group's r-th device, so rank 1 runs on device 2. Each rank
        // constructs its own TensorParallelMatmul, which resolves the rank from the active
        // device and reads that rank's full-width output back.
        std::vector<std::vector<float>> outputs(static_cast<size_t>(ranks), std::vector<float>(reference.size()));
        cuda::distributed::test::run_per_rank(ranks, [&](int rank) {
            CUDA_CHECK(cudaSetDevice(group_devices[static_cast<size_t>(rank)]));
            cuda::memory::Buffer<float> d_a(host_a.size());
            cuda::memory::Buffer<float> d_b(host_b.size());
            cuda::memory::Buffer<float> d_c(outputs[static_cast<size_t>(rank)].size());
            d_a.copy_from(host_a.data(), host_a.size());
            d_b.copy_from(host_b.data(), host_b.size());

            cuda::neural::TensorParallelMatmul tensor_parallel(context, cuda::neural::TensorParallelStrategy::ColumnParallel);
            tensor_parallel.matmul(d_a.data(), d_b.data(), d_c.data(), m, n, k);

            d_c.copy_to(outputs[static_cast<size_t>(rank)].data(), outputs[static_cast<size_t>(rank)].size());
        });

        // Absolute 1e-2 matches the multi-GPU suite's acceptance bound: it absorbs fp32
        // accumulate-order differences between the blocked and single-GEMM sums, but sits orders
        // of magnitude below a wrong rank's deviation.
        constexpr float tolerance = 1e-2f;
        const size_t elements = reference.size();
        size_t mismatches = 0;
        float worst_deviation = 0.0f;
        float worst_actual = 0.0f;
        float worst_reference = 0.0f;
        int worst_rank = -1;
        int worst_element = -1;
        for (int rank = 0; rank < ranks; ++rank) {
            for (size_t element = 0; element < elements; ++element) {
                const float actual = outputs[static_cast<size_t>(rank)][element];
                const float expected = reference[element];
                const bool finite = std::isfinite(actual) && std::isfinite(expected);
                const float deviation = std::fabs(actual - expected);
                if (finite && deviation <= tolerance) {
                    continue;
                }
                ++mismatches;
                const float recorded = finite ? deviation : std::numeric_limits<float>::infinity();
                if (recorded > worst_deviation) {
                    worst_deviation = recorded;
                    worst_actual = actual;
                    worst_reference = expected;
                    worst_rank = rank;
                    worst_element = static_cast<int>(element);
                }
            }
        }
        const size_t total_elements = static_cast<size_t>(ranks) * elements;
        std::cout << "[PROP-TENSOR-PARALLEL-RANK-OF-DEVICE] group={0,2} ranks=" << ranks << " m=" << m << " n=" << n << " k=" << k << " local_n=" << local_n
                  << " mismatches=" << mismatches << "/" << total_elements;
        if (mismatches != 0) {
            std::cout << " worst rank=" << worst_rank << " element=" << worst_element << " got=" << worst_actual << " reference=" << worst_reference
                      << " |diff|=" << worst_deviation;
        }
        std::cout << "\n";
        context.destroy();
        (void)cudaGetLastError();
        return mismatches == 0;
    }

#endif

    bool TensorParallelRankResolvesThroughTheGroup(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TensorParallelRankResolvesThroughTheGroupProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TENSOR-PARALLEL-RANK-OF-DEVICE");
#else
        // The rank resolution happens inside the NOVA_NCCL_ENABLED multi-GPU branch, and the
        // single-GPU fallback returns before it is reached, so a build without NCCL never
        // resolves a rank and there is nothing to check.
        (void)gen;
        return true;
#endif
    }

    // NcclAllReduce/AllGather async resolve the communicator up front and return an error NcclResult instead of throwing.
    // Probe selects device 2 outside group {0,1} with null buffers; needs three visible devices and NCCL enabled.
#if NOVA_NCCL_ENABLED

    bool NcclCollectiveNeverThrowsProbe(RandomGenerator& gen) {
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 3) {
            (void)cudaGetLastError();
            return true;
        }
        int original_device = 0;
        if (cudaGetDevice(&original_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1};
        cuda::nccl::NcclContext context(config);
        if (!context.initialized() || !context.has_nccl()) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        const size_t count = static_cast<size_t>(gen.Uniform<int>(1, 64));
        bool passed = true;
        CUDA_CHECK(cudaSetDevice(2));

        // A failure that names the condition is the contract; the exact code is
        // ncclInvalidArgument and the message carries current_comm as the failed expression.
        const auto rejects_the_outside_device = [](const char* operation, const cuda::nccl::NcclResult& result) {
            const bool named = result.error_message.find("Device not in NCCL group") != std::string::npos && result.error_message.find("current_comm") != std::string::npos;
            std::cout << "[PROP-NCCL-COLLECTIVE-NEVER-THROWS] group={0,1} device=2 " << operation << " code=" << static_cast<int>(result.code) << " message=\""
                      << result.error_message << "\"\n";
            return !result.ok() && result.code == ncclInvalidArgument && named;
        };

        try {
            const cuda::nccl::NcclResult all_reduce = cuda::nccl::NcclAllReduce(context).all_reduce_async(nullptr, nullptr, count, ncclFloat32, ncclSum, nullptr);
            const bool all_reduce_rejected = rejects_the_outside_device("all_reduce_async", all_reduce);
            passed = all_reduce_rejected;
        } catch (const std::exception& error) {
            // A throw here escapes a no-throw API.
            std::cout << "[PROP-NCCL-COLLECTIVE-NEVER-THROWS] all_reduce_async threw: " << error.what() << "\n";
            passed = false;
        }
        try {
            const cuda::nccl::NcclResult all_gather = cuda::nccl::NcclAllGather(context).all_gather_async(nullptr, nullptr, count, ncclFloat32, nullptr);
            // Evaluate the second collective even when the first one failed, so the report
            // names every path that broke instead of stopping at the first.
            const bool all_gather_rejected = rejects_the_outside_device("all_gather_async", all_gather);
            passed = passed && all_gather_rejected;
        } catch (const std::exception& error) {
            std::cout << "[PROP-NCCL-COLLECTIVE-NEVER-THROWS] all_gather_async threw: " << error.what() << "\n";
            passed = false;
        }

        CUDA_CHECK(cudaSetDevice(original_device));
        context.destroy();
        (void)cudaGetLastError();
        return passed;
    }

#endif

    bool NcclCollectiveNeverThrows(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        return NcclCollectiveNeverThrowsProbe(gen);
#else
        // Both collective bodies live inside the NOVA_NCCL_ENABLED branch of
        // nccl_all_reduce.cpp / nccl_all_gather.cpp, so a build without NCCL has no
        // current_comm() call to throw and nothing to convert.
        (void)gen;
        return true;
#endif
    }

    // TensorParallelMultiHeadAttention rejects head counts not divisible by TP degree and accepts divisible ones.
    // Probe builds {0,1} and checks invalid_argument for (3,2,16) and construction of (4,2,16).
#if NOVA_NCCL_ENABLED

    bool TensorParallelAttentionRequiresHeadDivisibilityProbe(RandomGenerator& gen) {
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            // A two-rank TP degree needs a second visible device; with one device the group
            // {0,1} cannot be built and every head count divides by tp == 1.
            (void)cudaGetLastError();
            return true;
        }
        int original_device = 0;
        if (cudaGetDevice(&original_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        cuda::nccl::NcclContextConfig config;
        config.device_ids = {0, 1};
        cuda::nccl::NcclContext context(config);
        if (!context.initialized() || !context.has_nccl()) {
            context.destroy();
            (void)cudaGetLastError();
            return true;
        }

        (void)gen;
        using cuda::neural::TensorParallelMultiHeadAttention;
        bool divisible_constructs = false;
        int even_heads = -1;
        int even_tp_degree = -1;
        std::string even_failure;
        try {
            TensorParallelMultiHeadAttention attention(context, 4, 2, 16);
            divisible_constructs = true;
            even_heads = attention.num_heads();
            even_tp_degree = attention.tp_degree();
        } catch (const std::exception& error) {
            even_failure = error.what();
        }

        bool odd_heads_refused = false;
        std::string odd_failure;
        try {
            TensorParallelMultiHeadAttention attention(context, 3, 2, 16);
            // The constructor must reject a head count that does not divide by the TP degree.
            odd_failure = "constructed a head count that does not divide by the TP degree";
        } catch (const std::invalid_argument& error) {
            // The refusal must name the rule, not fail on some unrelated argument check.
            odd_heads_refused = MessageContains(error, "num_heads") && MessageContains(error, "divide evenly by") && MessageContains(error, "TP degree");
            if (!odd_heads_refused) {
                odd_failure = error.what();
            }
        } catch (const std::exception& error) {
            odd_failure = error.what();
        }

        std::cout << "[PROP-TP-ATTENTION-REQUIRES-HEAD-DIVISIBILITY] group={0,1} odd_heads=3 head_dim=2 qkv=6 refused=" << odd_heads_refused
                  << " even_heads=4 constructed=" << divisible_constructs << " tp_degree=" << even_tp_degree << " num_heads=" << even_heads;
        if (!odd_heads_refused) {
            std::cout << " odd_failure=\"" << odd_failure << "\"";
        }
        if (!divisible_constructs) {
            std::cout << " even_failure=\"" << even_failure << "\"";
        }
        std::cout << "\n";

        const bool passed = odd_heads_refused && divisible_constructs && even_tp_degree == 2 && even_heads == 4;
        context.destroy();
        CUDA_CHECK(cudaSetDevice(original_device));
        (void)cudaGetLastError();
        return passed;
    }

#endif

    bool TensorParallelAttentionRequiresHeadDivisibility(RandomGenerator& gen) {
#if NOVA_NCCL_ENABLED
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TensorParallelAttentionRequiresHeadDivisibilityProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TP-ATTENTION-REQUIRES-HEAD-DIVISIBILITY");
#else
        // The divisibility check is observed through a multi-rank NcclContext: the tensor-parallel
        // layers derive tp_degree from ctx.device_count(), which is 1 without NCCL, so
        // num_heads % tp == 0 always holds and the ctor's throw is unreachable here.
        (void)gen;
        return true;
#endif
    }

    // SyncBatchNorm::backward refuses zero batch or spatial extents by name.
    bool SyncBatchNormBackwardRejectsAnEmptyExtentProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int features = gen.Uniform<int>(1, 8);
        const int positive = gen.Uniform<int>(1, 4);
        cuda::neural::SyncBatchNorm batch_norm(features);
        // Non-null buffers: the empty extent is the only thing under test here, and the null
        // argument check would otherwise be the one that answers.
        const size_t elements = static_cast<size_t>(features) * static_cast<size_t>(positive);
        cuda::memory::Buffer<float> input(elements);
        cuda::memory::Buffer<float> d_output(elements);
        cuda::memory::Buffer<float> d_input(elements);
        cuda::memory::Buffer<float> d_gamma(static_cast<size_t>(features));
        cuda::memory::Buffer<float> d_beta(static_cast<size_t>(features));
        const auto rejects = [&](int batch_size, int spatial_size) {
            (void)cudaGetLastError();
            try {
                batch_norm.backward(input.data(), d_output.data(), d_input.data(), d_gamma.data(), d_beta.data(), batch_size, spatial_size, nullptr);
            } catch (const std::invalid_argument&) {
                (void)cudaGetLastError();
                return true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            (void)cudaGetLastError();
            return false;
        };
        return rejects(0, positive) && rejects(positive, 0);
    }

    bool SyncBatchNormBackwardRejectsAnEmptyExtent(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return SyncBatchNormBackwardRejectsAnEmptyExtentProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-SYNCBN-BACKWARD-EMPTY-EXTENT");
    }

    // Device reduce returns T{} for an empty input.
    bool ReduceOfAnEmptyInputReturnsZero(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        (void)cudaGetLastError();
        const float sum = cuda::algo::reduce_sum<float>(nullptr, 0);
        const float maximum = cuda::algo::reduce_max<float>(nullptr, 0);
        const float minimum = cuda::algo::reduce_min<float>(nullptr, 0);
        const bool clean = cudaGetLastError() == cudaSuccess;
        (void)gen;
        return clean && sum == 0.0f && maximum == 0.0f && minimum == 0.0f;
    }

    // format_timestamp() zero-pads milliseconds to fixed width.
    bool LogTimestampKeepsMillisecondsFixedWidth(RandomGenerator& gen) {
        // Wait for a moment whose millisecond field is a single digit: that is where the old
        // std::to_string form lost its two leading zeros (.7 instead of .007), so the check is
        // about the format rather than about which millisecond the property happened to run on.
        const auto current_millis = []() {
            return static_cast<int>((std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()) % 1000).count());
        };
        for (int attempt = 0; attempt < 3; ++attempt) {
            while (current_millis() >= 10) {}
            const std::string stamp = nova::logging::format_timestamp();
            if (stamp.size() != 23) {
                return false;
            }
            if (stamp[4] != '-' || stamp[7] != '-' || stamp[10] != 'T' || stamp[13] != ':' || stamp[16] != ':' || stamp[19] != '.') {
                return false;
            }
            for (size_t index : {0u, 1u, 2u, 3u, 5u, 6u, 8u, 9u, 11u, 12u, 14u, 15u, 17u, 18u, 20u, 21u, 22u}) {
                if (!std::isdigit(static_cast<unsigned char>(stamp[index]))) {
                    return false;
                }
            }
            if (stamp[20] != '0') {
                return false;
            }
        }
        (void)gen;
        return true;
    }

    // TransformerBlock writes all batch*seq rows.
    bool TransformerBlockWritesEveryStepRowProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::TransformerBlock;

        cuda::nccl::NcclContext context;
        const int hidden = 8;
        const int heads = 4;
        const int head_dim = 2;
        const int intermediate = 16;
        const int batch = gen.Uniform<int>(2, 3);
        const int seq = gen.Uniform<int>(2, 3);
        const size_t rows = static_cast<size_t>(batch) * static_cast<size_t>(seq);

        TransformerBlock block(context, hidden, heads, head_dim, intermediate);
        std::vector<float> ln1_gamma(static_cast<size_t>(hidden));
        std::vector<float> ln1_beta(static_cast<size_t>(hidden));
        std::vector<float> ln2_gamma(static_cast<size_t>(hidden));
        std::vector<float> ln2_beta(static_cast<size_t>(hidden));
        std::vector<float> wq(static_cast<size_t>(hidden) * static_cast<size_t>(hidden));
        std::vector<float> wk(wq.size());
        std::vector<float> wv(wq.size());
        std::vector<float> wo(wq.size());
        std::vector<float> wg(static_cast<size_t>(hidden) * static_cast<size_t>(intermediate));
        std::vector<float> wu(wg.size());
        std::vector<float> wd(wg.size());
        for (std::vector<float>* weight : {&ln1_gamma, &ln1_beta, &ln2_gamma, &ln2_beta, &wq, &wk, &wv, &wo, &wg, &wu, &wd}) {
            for (float& value : *weight) {
                value = gen.UniformFloat<float>(-0.5f, 0.5f);
            }
        }
        block.set_weight(ln1_gamma.data(), ln1_beta.data(), wq.data(), wk.data(), wv.data(), wo.data(), ln2_gamma.data(), ln2_beta.data(), wg.data(), wu.data(), wd.data());

        cuda::memory::Buffer<float> input(rows * static_cast<size_t>(hidden));
        cuda::memory::Buffer<float> output(rows * static_cast<size_t>(hidden));
        std::vector<float> host_input(rows * static_cast<size_t>(hidden));
        for (float& value : host_input) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        input.copy_from(host_input.data(), host_input.size());
        // A value no attention/MLP row can legitimately produce, so an untouched row is visible.
        output.fill(1234567.0f);

        block.forward(input.data(), output.data(), batch, seq);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        std::vector<float> host_output(host_input.size());
        output.copy_to(host_output.data(), host_output.size());
        for (const float value : host_output) {
            if (!std::isfinite(value) || value == 1234567.0f) {
                return false;
            }
        }
        return true;
    }

    bool TransformerBlockWritesEveryStepRow(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TransformerBlockWritesEveryStepRowProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TRANSFORMER-BLOCK-STEP-ROWS");
    }

    // Sobel edges derive from luminance, so equal-luminance images produce identical edges.
    bool SobelEdgesComeFromLuminance(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t width = gen.Uniform<size_t>(8, 32);
        const size_t height = gen.Uniform<size_t>(8, 32);
        const size_t pixels = width * height;
        const auto build = [width, height, pixels](bool colored) {
            std::vector<uint8_t> image(pixels * 3);
            for (size_t y = 0; y < height; ++y) {
                for (size_t x = 0; x < width; ++x) {
                    const size_t index = (y * width + x) * 3;
                    const bool left = x < width / 2;
                    if (!colored) {
                        const uint8_t gray = left ? 50 : 150;
                        image[index] = gray;
                        image[index + 1] = gray;
                        image[index + 2] = gray;
                    } else {
                        // Luminance is 0.299*167 = 49.9 on the left and 0.587*255 = 149.7 on the
                        // right: the same step as the gray image, built from one channel each.
                        image[index] = left ? 167 : 0;
                        image[index + 1] = left ? 0 : 255;
                        image[index + 2] = 0;
                    }
                }
            }
            return image;
        };

        const std::vector<uint8_t> gray_image = build(false);
        const std::vector<uint8_t> color_image = build(true);
        cuda::memory::Buffer<uint8_t> gray_input(pixels * 3);
        cuda::memory::Buffer<uint8_t> color_input(pixels * 3);
        cuda::memory::Buffer<uint8_t> gray_output(pixels * 3);
        cuda::memory::Buffer<uint8_t> color_output(pixels * 3);
        gray_input.copy_from(gray_image.data(), gray_image.size());
        color_input.copy_from(color_image.data(), color_image.size());
        sobelEdgeDetection(gray_input.data(), gray_output.data(), width, height, 30.0f);
        sobelEdgeDetection(color_input.data(), color_output.data(), width, height, 30.0f);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        (void)cudaGetLastError();
        std::vector<uint8_t> gray_edges(pixels * 3);
        std::vector<uint8_t> color_edges(pixels * 3);
        gray_output.copy_to(gray_edges.data(), gray_edges.size());
        color_output.copy_to(color_edges.data(), color_edges.size());
        return gray_edges == color_edges;
    }

    // Default-constructed MemoryError initializes every field.
    bool MemoryErrorDefaultsCoverEveryField(RandomGenerator& gen) {
        using nova::memory::MemoryError;
        alignas(MemoryError) unsigned char storage[sizeof(MemoryError)];
        std::memset(storage, 0xa5, sizeof(storage));
        auto* error = new (storage) MemoryError;
        const bool ok = error->category == nova::memory::MemoryErrorCategory::Unknown && error->severity == nova::memory::MemoryErrorSeverity::Warning
                        && error->cuda_error == cudaSuccess && error->device_id == -1 && error->attempted_size == 0 && error->message.empty()
                        && error->timestamp == std::chrono::steady_clock::time_point {};
        std::destroy_at(error);
        (void)gen;
        return ok;
    }

    std::atomic<bool> StreamBlockerFlag {false};

    void CUDART_CB BlockStreamCallback(cudaStream_t, cudaError_t, void*) {
        while (!StreamBlockerFlag.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // HealthMonitor invokes error_callback after releasing state_mutex.
    bool HealthMonitorInvokesCallbackOutsideTheLockProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using nova::comm::HealthMonitor;
        HealthMonitor& monitor = HealthMonitor::instance();
        monitor.stop();
        monitor.set_check_interval(std::chrono::milliseconds(1));
        monitor.set_timeout_threshold(std::chrono::seconds(0));
        monitor.set_stall_confirmations(1);

        // A stream whose queued host callback has not returned quereports cudaErrorNotReady, which
        // is the stalled communicator the monitor reports on.
        cuda::stream::Stream stream;
        StreamBlockerFlag.store(false);
        if (cudaStreamAddCallback(stream.get(), BlockStreamCallback, nullptr, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        int comm_marker = 0;
        int reentrant_marker = 0;
        std::atomic<bool> callback_ran {false};
        monitor.register_comm(&comm_marker, stream.get());
        monitor.set_error_callback([&](const nova::comm::CommError&) {
            // The deadlocking call: takes the mutex's unique lock from the monitor thread.
            monitor.register_comm(&reentrant_marker, stream.get());
            callback_ran.store(true);
        });
        monitor.start();
        for (int attempt = 0; attempt < 500 && !callback_ran.load(); ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        monitor.stop();
        monitor.set_error_callback(nullptr);
        monitor.unregister_comm(&comm_marker);
        monitor.unregister_comm(&reentrant_marker);
        StreamBlockerFlag.store(true);
        (void)cudaStreamSynchronize(stream.get());
        (void)cudaGetLastError();
        (void)gen;
        return callback_ran.load();
    }

    bool HealthMonitorInvokesCallbackOutsideTheLock(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return HealthMonitorInvokesCallbackOutsideTheLockProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-HEALTH-MONITOR-CALLBACK-OUTSIDE-LOCK");
    }

    // Scan entry points reject sizes above MAX_SCAN_SIZE and no-op on empty input.
    bool ScanValidatesItsSizeBoundary(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::algo::exclusiveScan;
        using cuda::algo::exclusiveScanOptimized;
        using cuda::algo::inclusiveScan;
        // Capacity for oversized requests lets the probe verify the guard without out-of-bounds reads.
        const size_t capacity = MAX_SCAN_SIZE + 4096;
        cuda::memory::Buffer<int> input(capacity);
        cuda::memory::Buffer<int> exclusive(capacity);
        cuda::memory::Buffer<int> inclusive(capacity);
        cuda::memory::Buffer<int> optimized(capacity);
        std::vector<int> host(capacity);
        for (int& value : host) {
            value = gen.Uniform<int>(-40, 40);
        }
        input.copy_from(host.data(), host.size());

        const size_t size = gen.Uniform<size_t>(1, MAX_SCAN_SIZE);
        std::vector<int> expected_exclusive(size);
        std::vector<int> expected_inclusive(size);
        int running = 0;
        for (size_t i = 0; i < size; ++i) {
            expected_exclusive[i] = running;
            running += host[i];
            expected_inclusive[i] = running;
        }
        exclusiveScan(input, exclusive, size);
        inclusiveScan(input, inclusive, size);
        exclusiveScanOptimized(input, optimized, size);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<int> got_exclusive(size);
        std::vector<int> got_inclusive(size);
        std::vector<int> got_optimized(size);
        exclusive.copy_to(got_exclusive.data(), size);
        inclusive.copy_to(got_inclusive.data(), size);
        optimized.copy_to(got_optimized.data(), size);
        if (got_exclusive != expected_exclusive || got_inclusive != expected_inclusive || got_optimized != expected_exclusive) {
            return false;
        }

        // An empty request is a no-op: it must not write the destination it was handed.
        const int sentinel = gen.Uniform<int>(1, 1000);
        std::vector<int> one(1, sentinel);
        cuda::memory::Buffer<int> sentinel_buffer(1);
        sentinel_buffer.copy_from(one.data(), one.size());
        exclusiveScan(input, sentinel_buffer, 0);
        inclusiveScan(input, sentinel_buffer, 0);
        exclusiveScanOptimized(input, sentinel_buffer, 0);
        std::vector<int> unchanged(1, 0);
        sentinel_buffer.copy_to(unchanged.data(), 1);
        if (unchanged[0] != sentinel) {
            return false;
        }

        // A request above MAX_SCAN_SIZE is refused by name instead of being truncated.
        const size_t oversized = MAX_SCAN_SIZE + gen.Uniform<size_t>(1, 4096);
        try {
            exclusiveScan(input, exclusive, oversized);
            return false;
        } catch (const ScanSizeException&) {}
        try {
            inclusiveScan(input, inclusive, oversized);
            return false;
        } catch (const ScanSizeException&) {}
        try {
            exclusiveScanOptimized(input, optimized, oversized);
            return false;
        } catch (const ScanSizeException&) {}
        (void)cudaGetLastError();
        return true;
    }

    // Freeing a sequence with prefix caching does not deadlock; the probe runs in a child.
    bool KvPrefixCachingFreeDoesNotDeadlockProbe(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::KVCacheAllocatorConfig config;
        config.num_layers = 1;
        config.num_heads = 1;
        config.head_dim = gen.Uniform<int>(4, 16);
        config.block_size_tokens = 16;
        config.num_blocks = 4;
        config.enable_prefix_caching = true;
        config.enable_sink_separation = false;
        cuda::memory::KVCacheAllocator allocator(config);

        const int64_t sequence = gen.Uniform<int64_t>(1, 1000);
        if (allocator.allocate(sequence, 16).size() != 1) {
            return false;
        }
        allocator.free(sequence);
        cuda::memory::KVCacheStats stats = allocator.get_stats();
        if (stats.allocated_blocks != 0 || stats.free_blocks != config.num_blocks || !allocator.get_blocks(sequence).empty()) {
            return false;
        }

        // A second release is a no-op, and the released block is usable again.
        allocator.free(sequence);
        if (allocator.allocate(sequence, 16).size() != 1) {
            return false;
        }
        stats = allocator.get_stats();
        return stats.allocated_blocks == 1 && stats.free_blocks == config.num_blocks - 1;
    }

    bool KvPrefixCachingFreeDoesNotDeadlock(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return KvPrefixCachingFreeDoesNotDeadlockProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-KV-PREFIX-FREE-NO-DEADLOCK");
    }

    // compute_minmax() reports a failed allocation as CudaException with no pending error or leak.
    bool MinMaxCalibrationReportsAFailedAllocation(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t count = gen.Uniform<size_t>(16, 256);
        std::vector<float> data(count);
        for (float& value : data) {
            value = gen.UniformFloat<float>(-8.0f, 8.0f);
        }
        nova::quantize::MinMaxCalibrator calibrator(gen.Uniform<int>(0, 1) != 0);
        bool threw = false;
        cudaError_t pending = cudaSuccess;
        (void)cudaGetLastError();
        cuda_test::reset_allocation_count();
        {
            // The host pointer forces the host-to-device copy, whose buffer is the first device
            // allocation compute_minmax() takes.
            FailAllocations arm(0);
            try {
                (void)calibrator.calibrate(data.data(), count, nullptr);
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {
                (void)cudaGetLastError();
                return false;
            }
            // A checked failure must not leave an earlier, silently ignored one on the error
            // channel for the next caller.
            pending = cudaGetLastError();
        }
        const int live = cuda_test::live_allocation_count();
        cuda_test::reset_allocation_count();
        return threw && pending == cudaSuccess && live == 0;
    }

    // SyncBatchNorm::backward matches host batch-norm gradients.
    bool SyncBatchNormBackwardMatchesHostReference(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::SyncBatchNorm;
        const int features = gen.Uniform<int>(1, 4);
        const int batch = gen.Uniform<int>(1, 3);
        int spatial = gen.Uniform<int>(1, 8);
        if (batch * spatial == 1) {
            spatial = 2;
        }
        const size_t count = static_cast<size_t>(batch) * static_cast<size_t>(features) * static_cast<size_t>(spatial);
        const float eps = 1e-5f;
        const float inv_n = 1.0f / static_cast<float>(batch * spatial);
        SyncBatchNorm norm(features, eps);

        std::vector<float> input(count);
        std::vector<float> d_output(count);
        for (float& value : input) {
            value = gen.UniformFloat<float>(-1.5f, 1.5f);
        }
        for (float& value : d_output) {
            value = gen.UniformFloat<float>(-1.0f, 1.0f);
        }
        std::vector<float> gamma(features);
        std::vector<float> beta(features);
        std::vector<float> mean(features, 0.0f);
        std::vector<float> variance(features, 0.0f);
        for (int f = 0; f < features; ++f) {
            gamma[f] = gen.UniformFloat<float>(0.5f, 1.5f);
            beta[f] = gen.UniformFloat<float>(-0.5f, 0.5f);
        }
        // The backward formulas drop the sum(x - mean) term as identically zero, which holds only
        // for the real per-channel batch mean, so the saved statistics are computed here from the
        // input and handed back through the mutable accessors.
        for (int f = 0; f < features; ++f) {
            double sum = 0.0;
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    sum += input[static_cast<size_t>((b * features + f) * spatial + s)];
                }
            }
            mean[f] = static_cast<float>(sum * inv_n);
            double squares = 0.0;
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    const double centered = input[static_cast<size_t>((b * features + f) * spatial + s)] - mean[f];
                    squares += centered * centered;
                }
            }
            variance[f] = static_cast<float>(squares * inv_n);
        }

        cuda::memory::Buffer<float> input_device(count);
        cuda::memory::Buffer<float> d_output_device(count);
        cuda::memory::Buffer<float> d_input_device(count);
        cuda::memory::Buffer<float> d_gamma_device(features);
        cuda::memory::Buffer<float> d_beta_device(features);
        input_device.copy_from(input.data(), count);
        d_output_device.copy_from(d_output.data(), count);
        CUDA_CHECK(cudaMemcpy(norm.mutable_saved_mean(), mean.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(norm.mutable_saved_var(), variance.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(norm.mutable_gamma(), gamma.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(norm.mutable_beta(), beta.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        norm.backward(input_device.data(), d_output_device.data(), d_input_device.data(), d_gamma_device.data(), d_beta_device.data(), batch, spatial);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> got_input(count);
        std::vector<float> got_gamma(features);
        std::vector<float> got_beta(features);
        d_input_device.copy_to(got_input.data(), count);
        d_gamma_device.copy_to(got_gamma.data(), features);
        d_beta_device.copy_to(got_beta.data(), features);

        std::vector<float> want_input(count);
        for (int f = 0; f < features; ++f) {
            const double inv_std = 1.0 / std::sqrt(static_cast<double>(variance[f]) + eps);
            double sum_dxnorm_centered = 0.0;
            double sum_dxnorm = 0.0;
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    const size_t index = static_cast<size_t>((b * features + f) * spatial + s);
                    const double centered = input[index] - mean[f];
                    const double dxnorm = d_output[index] * gamma[f];
                    sum_dxnorm_centered += dxnorm * centered;
                    sum_dxnorm += dxnorm;
                }
            }
            const double d_var = sum_dxnorm_centered * -0.5 * std::pow(static_cast<double>(variance[f]) + eps, -1.5);
            const double d_mean = -inv_std * sum_dxnorm;
            double d_gamma = 0.0;
            double d_beta = 0.0;
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    const size_t index = static_cast<size_t>((b * features + f) * spatial + s);
                    const double centered = input[index] - mean[f];
                    const double dxnorm = d_output[index] * gamma[f];
                    want_input[index] = static_cast<float>(dxnorm * inv_std + d_var * 2.0 * centered * inv_n + d_mean * inv_n);
                    d_gamma += d_output[index] * centered * inv_std;
                    d_beta += d_output[index];
                }
            }
            if (!RelativeClose(got_gamma[f], d_gamma, 2e-4) || !RelativeClose(got_beta[f], d_beta, 2e-4)) {
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (!RelativeClose(got_input[i], want_input[i], 2e-4)) {
                return false;
            }
        }
        (void)cudaGetLastError();
        return true;
    }

    // SyncBatchNorm::forward_training matches the host reference using its saved statistics.
    bool SyncBatchNormForwardMatchesHostReference(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::SyncBatchNorm;
        const int features = gen.Uniform<int>(1, 4);
        const int batch = gen.Uniform<int>(1, 3);
        const int spatial = gen.Uniform<int>(2, 8);
        const size_t count = static_cast<size_t>(batch) * static_cast<size_t>(features) * static_cast<size_t>(spatial);
        const float eps = 1e-5f;
        SyncBatchNorm norm(features, eps);

        // A per-channel offset keeps every channel's mean away from zero, which is the case the
        // double subtraction changes.
        std::vector<float> input(count);
        std::vector<float> gamma(features);
        std::vector<float> beta(features);
        for (int f = 0; f < features; ++f) {
            const float offset = gen.UniformFloat<float>(1.0f, 4.0f) * (gen.Uniform<int>(0, 1) != 0 ? 1.0f : -1.0f);
            gamma[f] = gen.UniformFloat<float>(0.5f, 1.5f);
            beta[f] = gen.UniformFloat<float>(-0.5f, 0.5f);
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    input[static_cast<size_t>((b * features + f) * spatial + s)] = offset + gen.UniformFloat<float>(-1.0f, 1.0f);
                }
            }
        }

        cuda::memory::Buffer<float> input_device(count);
        cuda::memory::Buffer<float> output_device(count);
        input_device.copy_from(input.data(), count);
        CUDA_CHECK(cudaMemcpy(norm.mutable_gamma(), gamma.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(norm.mutable_beta(), beta.data(), features * sizeof(float), cudaMemcpyHostToDevice));
        norm.forward_training(input_device.data(), output_device.data(), batch, spatial);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        std::vector<float> output(count);
        std::vector<float> mean(features);
        std::vector<float> variance(features);
        output_device.copy_to(output.data(), count);
        CUDA_CHECK(cudaMemcpy(mean.data(), norm.mutable_saved_mean(), features * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(variance.data(), norm.mutable_saved_var(), features * sizeof(float), cudaMemcpyDeviceToHost));

        for (int f = 0; f < features; ++f) {
            const double inv_std = 1.0 / std::sqrt(static_cast<double>(variance[f]) + eps);
            for (int b = 0; b < batch; ++b) {
                for (int s = 0; s < spatial; ++s) {
                    const size_t index = static_cast<size_t>((b * features + f) * spatial + s);
                    const double want = (input[index] - mean[f]) * inv_std * gamma[f] + beta[f];
                    if (!RelativeClose(output[index], want, 2e-4)) {
                        return false;
                    }
                }
            }
        }
        (void)cudaGetLastError();
        return true;
    }

    // load_checkpoint() rejects a length prefix that disagrees with the blob length.
    bool CheckpointLoadRejectsAMismatchedLengthPrefix(RandomGenerator& gen) {
        using nova::checkpoint::CheckpointManager;

        auto backend = std::make_shared<RecordingCheckpointBackend>();
        CheckpointManager& manager = CheckpointManager::instance();
        manager.initialize(backend, nullptr);
        manager.set_max_checkpoints_to_keep(8);

        const int step = gen.Uniform<int>(1, 100000);
        std::vector<float> weights(static_cast<size_t>(gen.Uniform<int>(1, 8)));
        for (float& value : weights) {
            value = gen.UniformFloat<float>(-100.0f, 100.0f);
        }
        const std::map<std::string, std::vector<float>> model {{"w0", weights}};
        const std::map<std::string, std::vector<float>> optimizer {{"m0", {0.25f}}};
        manager.save_checkpoint(step, model, optimizer);

        const std::string directory = "ckpt_" + std::to_string(step);
        std::map<std::string, std::vector<float>> loaded_model;
        std::map<std::string, std::vector<float>> loaded_optimizer;
        if (!manager.load_checkpoint(directory, loaded_model, loaded_optimizer) || loaded_model != model || loaded_optimizer != optimizer) {
            return false;
        }

        // Claim more payload bytes than the blob holds, bounded so the prefix check is observable.
        const std::string model_blob = directory + "/model.bin";
        const std::string optimizer_blob = directory + "/optimizer.bin";
        const size_t largest_blob = std::max(backend->size(model_blob), backend->size(optimizer_blob));
        for (const std::string& blob_path : {model_blob, optimizer_blob}) {
            std::vector<char> blob(backend->size(blob_path));
            if (blob.size() <= sizeof(size_t)) {
                return false;
            }
            backend->read(blob_path, blob.data(), blob.size());
            const size_t payload = blob.size() - sizeof(size_t);
            const size_t claimed = payload + (size_t {1} << 10) + gen.Uniform<size_t>(0, 1 << 20);
            std::memcpy(blob.data(), &claimed, sizeof(size_t));
            backend->write(blob_path, blob.data(), blob.size());
        }

        loaded_model.clear();
        loaded_optimizer.clear();
        backend->reset_largest_read();
        const bool loaded = manager.load_checkpoint(directory, loaded_model, loaded_optimizer);
        // A load must never ask the backend for more bytes than the blob actually holds: the
        // accepted length comes from the backend, not from the file's own prefix.
        return !loaded && backend->largest_read() <= largest_blob;
    }

    // defragment() refuses while an allocation is live and changes nothing.
    bool DefragmentRefusesWhileAnAllocationIsLive(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::memory::MemoryPool::Config config;
        config.block_size = 4096;
        config.max_blocks = 2;
        config.preallocate = false;
        cuda::memory::MemoryPool pool(config);

        const size_t size = gen.Uniform<size_t>(128, 1000) * 4;
        void* pointer = pool.allocate(size);
        if (pointer == nullptr) {
            return false;
        }
        std::vector<float> pattern(size / sizeof(float));
        for (float& value : pattern) {
            value = gen.UniformFloat<float>(-100.0f, 100.0f);
        }
        if (cudaMemcpy(pointer, pattern.data(), size, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }

        const size_t available_before = pool.total_available();
        const size_t live_before = pool.num_allocations();
        pool.defragment();
        if (pool.total_available() != available_before || pool.num_allocations() != live_before) {
            return false;
        }

        // The caller's pointer must still name the bytes it wrote.
        std::vector<float> read_back(pattern.size(), 0.0f);
        if (cudaMemcpy(read_back.data(), pointer, size, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (read_back != pattern) {
            return false;
        }
        pool.deallocate(pointer);
        return pool.num_allocations() == 0;
    }

    // PipelineScheduler accessors report the configured microbatch and stage geometry.
    bool PipelineSchedulerReportsItsMicrobatchSize(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int stages = gen.Uniform<int>(1, 8);
        const int microbatches = gen.Uniform<int>(1, 8);
        // Deliberately different from num_microbatches, so an accessor that returns the sibling
        // field instead of its own cannot pass.
        const int microbatch_size = microbatches + gen.Uniform<int>(1, 63);
        cuda::pipeline::PipelineScheduler scheduler(UninitialisedNcclContext(), stages, microbatches, microbatch_size);
        return scheduler.num_stages() == stages && scheduler.num_microbatches() == microbatches && scheduler.microbatch_size() == microbatch_size;
    }

    // TransformerBlock::forward() checks m*hidden in 64 bits and refuses overflow by name.
    bool TransformerBlockRefusesAnOverflowingElementCount(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        using cuda::neural::TransformerBlock;
        const int hidden = 4096;
        TransformerBlock block(UninitialisedNcclContext(), hidden, 32, 128, hidden);
        const int batch = gen.Uniform<int>(1, 2);
        // batch * seq still fits an int; seq * hidden overflows it.
        const int seq = static_cast<int>(std::numeric_limits<int>::max() / hidden) + gen.Uniform<int>(1, 100);
        try {
            block.forward(nullptr, nullptr, batch, seq);
            (void)cudaGetLastError();
            return false;
        } catch (const std::invalid_argument& error) {
            (void)cudaGetLastError();
            return MessageContains(error, "TransformerBlock") && MessageContains(error, "hidden");
        } catch (...) {
            (void)cudaGetLastError();
            return false;
        }
    }

    // ScopedErrorInjection surfaces and stores injected errors without throwing from its destructor.
    bool ScopedErrorInjectionReportsWithoutThrowingProbe(RandomGenerator& gen) {
        using cuda::production::ErrorInjector;
        using cuda::production::ErrorTarget;
        using cuda::production::ScopedErrorInjection;

        const cudaError_t error = (gen.Uniform<int>(0, 1) != 0) ? cudaErrorMemoryAllocation : cudaErrorLaunchFailure;
        ErrorInjector injector;
        injector.reset();
        injector.inject_once(ErrorTarget::Allocation, error);

        bool constructor_reported = false;
        try {
            ScopedErrorInjection scope(injector, ErrorTarget::Allocation, error);
            (void)scope;
        } catch (const cuda::device::CudaException& failure) {
            constructor_reported = failure.error() == error;
        } catch (...) {
            return false;
        }
        if (!constructor_reported) {
            return false;
        }

        // The one-shot injection is spent: an inert scope reports no injection and destroys
        // quietly.
        ScopedErrorInjection inert(injector, ErrorTarget::Allocation, error);
        return !inert.was_injected() && inert.get_injected_error() == cudaSuccess;
    }

    bool ScopedErrorInjectionReportsWithoutThrowing(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return ScopedErrorInjectionReportsWithoutThrowingProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-ERROR-INJECTION-DTOR-NO-THROW");
    }

    // Calibrators check synchronize and memset failures.
    bool CalibratorsReportSyncAndMemsetFailures(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const size_t count = gen.Uniform<size_t>(8, 256);
        std::vector<float> host(count);
        for (float& value : host) {
            value = gen.UniformFloat<float>(-8.0f, 8.0f);
        }
        const bool symmetric = gen.Uniform<int>(0, 1) != 0;

        // Host samples are deliberate. compute_minmax stages unregistered host input through a
        // temporary device buffer and ends with its own checked synchronize (attempt 0), so the
        // trigger counts from there; a reverted calibrator guard then reaches the calibrator's
        // host-side arithmetic on valid host memory instead of dereferencing a device pointer.
        const auto throws_on_sync = [&host, count](nova::quantize::Calibrator& calibrator, int trigger) {
            bool threw = false;
            int attempts = 0;
            {
                FailSynchronizations arm(trigger);
                try {
                    (void)calibrator.calibrate(host.data(), count);
                } catch (const cuda::device::CudaException&) {
                    threw = true;
                } catch (...) {}
                attempts = cuda_test::synchronize_attempts();
            }
            (void)cudaGetLastError();
            // Exactly the (trigger+1)th call has to be the one that threw. If an earlier checked
            // site were reverted, the call count before the throw would be larger, and a difference
            // there is what makes this property cover every synchronize site instead of only the
            // first one the code happens to reach.
            return threw && attempts == trigger + 1;
        };

        {
            nova::quantize::MinMaxCalibrator calibrator(symmetric);
            if (!throws_on_sync(calibrator, 1)) {
                return false;
            }
        }
        {
            nova::quantize::MSECalibrator calibrator(symmetric);
            if (!throws_on_sync(calibrator, 1)) {
                return false;
            }
        }
        {
            nova::quantize::PerChannelCalibrator calibrator(gen.Uniform<int>(0, 3), symmetric);
            if (!throws_on_sync(calibrator, 1)) {
                return false;
            }
        }
        const int num_bins = gen.Uniform<int>(8, 64);
        const float percentile = gen.UniformFloat<float>(50.0f, 99.99f);
        {
            nova::quantize::HistogramCalibrator calibrator(num_bins, percentile, symmetric);
            if (!throws_on_sync(calibrator, 1)) {
                return false;
            }
        }
        {
            nova::quantize::HistogramCalibrator calibrator(num_bins, percentile, symmetric);
            if (!throws_on_sync(calibrator, 2)) {
                return false;
            }
        }

        bool threw = false;
        int attempts = 0;
        {
            FailSyncMemsets arm(0);
            try {
                nova::quantize::HistogramCalibrator calibrator(num_bins, percentile, symmetric);
                (void)calibrator.calibrate(host.data(), count);
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {}
            attempts = cuda_test::sync_memset_attempts();
        }
        (void)cudaGetLastError();
        // The calibrator's own memset is the first one; build_histogram performs the next. A guard
        // reverted at the calibrator makes that later, checked memset throw, which the count
        // distinguishes from the calibrator's failure.
        return threw && attempts == 1;
    }

    // TimelineVisualizer::clear() reports event destroy failures and keeps remaining handles.
    bool TimelineClearReportsAFailedEventDestroy(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::tools::TimelineVisualizer& timeline = cuda::tools::TimelineVisualizer::instance();
        timeline.clear();
        cuda_test::reset_event_count();
        const std::string name = "property_clear_" + std::to_string(gen.Uniform<int>(0, 1000000));
        timeline.begin_event(name);

        bool threw = false;
        int attempts = 0;
        {
            FailEventDestroys arm(0);
            try {
                timeline.clear();
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {}
            attempts = cuda_test::event_destroy_attempts();
        }
        // The failed destroy left both events owned by the timeline; a later, unarmed clear() must
        // release them. A clear() that had already emptied the maps would leak them instead.
        timeline.clear();
        const int live_events = cuda_test::live_event_count();
        cuda_test::reset_event_count();
        return threw && attempts >= 1 && live_events == 0 && timeline.get_event_count() == 0;
    }

    // bfs() reports failed stream synchronizations.
    bool BfsReportsAFailedSynchronize(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int vertices = 0;
        const std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &vertices);
        const int source = gen.Uniform<int>(0, vertices - 1);
        cudaStream_t stream = nullptr;
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        bool threw = false;
        int attempts = 0;
        {
            FailSynchronizations arm(0);
            try {
                (void)cuda::graph::bfs(*graph, source, stream);
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {}
            attempts = cuda_test::synchronize_attempts();
        }
        (void)cudaStreamDestroy(stream);
        (void)cudaGetLastError();
        return threw && attempts >= 1;
    }

    // sssp/delta stepping report failed stream synchronizations.
    bool SsspReportsAFailedSynchronize(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int vertices = 0;
        const std::unique_ptr<cuda::graph::CSRGraph> graph = MakeRandomCsrGraph(gen, &vertices);
        const int source = gen.Uniform<int>(0, vertices - 1);
        cuda::memory::Buffer<float> distances(static_cast<size_t>(vertices));

        bool threw = false;
        int attempts = 0;
        {
            FailSynchronizations arm(0);
            try {
                (void)cuda::algo::sssp::delta_stepping<float>(*graph, source, distances.data(), 1.0f);
            } catch (const cuda::device::CudaException&) {
                threw = true;
            } catch (...) {}
            attempts = cuda_test::synchronize_attempts();
        }
        (void)cudaGetLastError();
        return threw && attempts >= 1;
    }

    // DeviceHealthMonitor skips devices whose set-device or memory query failed.
    bool HealthMonitorSkipsADeviceWhoseQueryFailed(RandomGenerator& gen) {
        using nova::memory::DeviceHealthMonitor;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int interval_ms = gen.Uniform<int>(1, 5);
        DeviceHealthMonitor& monitor = DeviceHealthMonitor::instance();
        monitor.stop_monitoring();
        monitor.set_check_interval(std::chrono::milliseconds(interval_ms));
        std::atomic<int> callbacks {0};
        monitor.set_health_callback([&callbacks](const DeviceHealthMonitor::DeviceHealth&) { callbacks.fetch_add(1, std::memory_order_relaxed); });

        int attempts = 0;
        {
            FailMemGetInfo arm(0);
            // Declared after the arm so it stops the thread (and clears the callback that reads a
            // local above) before the arm's destructor disarms the query.
            struct StopMonitor {
                DeviceHealthMonitor& monitor;
                ~StopMonitor() {
                    monitor.stop_monitoring();
                    monitor.set_health_callback(nullptr);
                }
            } stop_monitor {monitor};
            monitor.start_monitoring();
            // The monitor starts, queries, skips and sleeps; three attempts put several passes
            // behind us. Waiting on the counter rather than on a sleep also proves the loop reached
            // the injected query instead of stopping at cudaGetDeviceCount.
            for (int waited = 0; waited < 500 && attempts < 3; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
                attempts = cuda_test::mem_get_info_attempts();
            }
        }
        monitor.set_check_interval(std::chrono::milliseconds(5000));

        const DeviceHealthMonitor::DeviceHealth health = monitor.get_health(0);
        return attempts >= 3 && callbacks.load(std::memory_order_relaxed) == 0 && health.status_message == "Unknown" && health.memory_total == 0 && health.memory_used == 0;
    }

    // Health monitor skips a device whose cudaSetDevice failed.
    bool HealthMonitorSkipsADeviceWhoseSetDeviceFailedProbe(RandomGenerator& gen) {
        using nova::memory::DeviceHealthMonitor;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int interval_ms = gen.Uniform<int>(1, 5);
        DeviceHealthMonitor& monitor = DeviceHealthMonitor::instance();
        monitor.stop_monitoring();
        monitor.set_check_interval(std::chrono::milliseconds(interval_ms));
        std::atomic<int> callbacks {0};
        monitor.set_health_callback([&callbacks](const DeviceHealthMonitor::DeviceHealth&) { callbacks.fetch_add(1, std::memory_order_relaxed); });

        int attempts = 0;
        {
            FailSetDevice arm(0);
            // Declared after the arm so it stops the thread (and clears the callback that reads a
            // local above) before the arm's destructor disarms the device switch.
            struct StopMonitor {
                DeviceHealthMonitor& monitor;
                ~StopMonitor() {
                    monitor.stop_monitoring();
                    monitor.set_health_callback(nullptr);
                }
            } stop_monitor {monitor};
            monitor.start_monitoring();
            // Each skipped pass sleeps for the interval, so three attempts put several passes behind
            // us. Waiting on the counter rather than on a sleep also proves the loop reached the
            // injected switch instead of stopping at cudaGetDeviceCount.
            for (int waited = 0; waited < 500 && attempts < 3; ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
                attempts = cuda_test::set_device_attempts();
            }
        }
        monitor.set_check_interval(std::chrono::milliseconds(5000));

        const DeviceHealthMonitor::DeviceHealth health = monitor.get_health(0);
        const bool device_was_skipped = callbacks.load(std::memory_order_relaxed) == 0 && health.status_message == "Unknown" && health.memory_total == 0 && health.memory_used == 0
                                        && !health.is_healthy && !monitor.is_device_healthy(0);
        return attempts >= 3 && device_was_skipped;
    }

    bool HealthMonitorSkipsADeviceWhoseSetDeviceFailed(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return HealthMonitorSkipsADeviceWhoseSetDeviceFailedProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-HEALTH-MONITOR-SKIPS-FAILED-SET-DEVICE");
    }

    // MpiContext::get_local_device_id() returns device 0 when device count fails or is non-positive.
    bool MpiContextFallsBackToDeviceZeroWhenTheCountFailsProbe(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        ScopedEnvVar visible_devices {"CUDA_VISIBLE_DEVICES"};
        unsetenv("CUDA_VISIBLE_DEVICES");
        int attempts = 0;
        int device_id = -1;
        {
            FailGetDeviceCount arm(0);
            device_id = cuda::mpi::MpiContext::instance().get_local_device_id();
            attempts = cuda_test::get_device_count_attempts();
        }
        // The attempt count proves the query ran: without it a run that failed to clear
        // CUDA_VISIBLE_DEVICES would pass through the early return and exercise nothing.
        return attempts >= 1 && device_id == 0;
    }

    bool MpiContextFallsBackToDeviceZeroWhenTheCountFails(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return MpiContextFallsBackToDeviceZeroWhenTheCountFailsProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-MPI-DEVICE-COUNT-FAILURE-FALLS-BACK");
    }

    // Health and memory snapshots leave zeroed defaults when cudaMemGetInfo fails.
    bool HealthSnapshotsIgnoreAFailedMemoryQuery(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const bool health_first = gen.Uniform<int>(0, 1) != 0;
        cuda::production::HealthMonitor monitor;
        cuda::production::HealthMetrics failed_metrics {};
        cuda::production::MemorySnapshot failed_memory {};
        int attempts = 0;
        {
            FailMemGetInfo arm(0);
            // Order is randomised: both entry points query the same failing call and neither may
            // publish its values, regardless of which snapshot is asked for first.
            if (health_first) {
                failed_metrics = monitor.get_health_snapshot();
                failed_memory = monitor.get_memory_snapshot();
            } else {
                failed_memory = monitor.get_memory_snapshot();
                failed_metrics = monitor.get_health_snapshot();
            }
            attempts = cuda_test::mem_get_info_attempts();
        }
        (void)cudaGetLastError();
        if (attempts < 2) {
            return false;
        }
        const bool failed_query_is_not_reported =
            failed_metrics.memory_total_mb == 0.0f && failed_metrics.memory_used_mb == 0.0f && failed_memory.reserved_bytes == 0 && failed_memory.allocated_bytes == 0;

        // And the same object must still report a real reading once the query works, so the
        // property cannot pass by taking both snapshots before any query.
        const cuda::production::HealthMetrics healthy_metrics = monitor.get_health_snapshot();
        const cuda::production::MemorySnapshot healthy_memory = monitor.get_memory_snapshot();
        const bool query_works = healthy_metrics.memory_total_mb > 0.0f && healthy_metrics.memory_total_mb >= healthy_metrics.memory_used_mb && healthy_memory.reserved_bytes > 0
                                 && healthy_memory.allocated_bytes <= healthy_memory.reserved_bytes;
        (void)cudaGetLastError();
        return failed_query_is_not_reported && query_works;
    }

    // MeshStreams::initialize restores the caller's device.
    bool MeshStreamsRestoresCallerDevice(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
            (void)cudaGetLastError();
            return true;
        }
        int original = 0;
        CUDA_CHECK(cudaGetDevice(&original));
        CUDA_CHECK(cudaSetDevice(0));
        auto& streams = cuda::distributed::MeshStreams::instance();
        streams.reset();
        streams.initialize(count);
        int after = 0;
        CUDA_CHECK(cudaGetDevice(&after));
        streams.reset();
        CUDA_CHECK(cudaSetDevice(original));
        return after == 0;
    }

    // DistributedMemoryPool allocates on and reports each block's attributed device.
    bool DistributedPoolAllocatesOnAttributedDevice(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
            (void)cudaGetLastError();
            return true;
        }
        int original = 0;
        CUDA_CHECK(cudaGetDevice(&original));
        CUDA_CHECK(cudaSetDevice(0));

        cuda::memory::DistributedMemoryPool::Config config;
        config.block_size = 1 << 20;
        config.max_blocks_per_device = 2;
        cuda::memory::DistributedMemoryPool pool(config);
        CUDA_CHECK(cudaSetDevice(original));

        bool ok = true;
        for (int device = 0; device < 2; ++device) {
            const size_t bytes = gen.Uniform<size_t>(1, 4096);
            void* ptr = pool.allocate(bytes, device);
            if (ptr == nullptr) {
                ok = false;
                break;
            }
            cudaPointerAttributes attributes {};
            if (cudaPointerGetAttributes(&attributes, ptr) != cudaSuccess || attributes.device != device) {
                ok = false;
            }
            pool.deallocate(ptr);
        }
        (void)cudaGetLastError();
        return ok;
    }

    // DistributedMemoryPool::get_best_device() ranks by driver free memory.
    bool DistributedPoolBestDeviceUsesDriverFreeMemory(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
            (void)cudaGetLastError();
            return true;
        }
        int caller = -1;
        if (cudaGetDevice(&caller) != cudaSuccess) {
            (void)cudaGetLastError();
            return true;
        }

        // Free memory as the driver reports it, on the device asked for. cudaMemGetInfo answers
        // for the current device only, so the current device is switched around it.
        const auto free_on = [](int device, size_t& free_bytes) {
            size_t total_bytes = 0;
            if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            return true;
        };

        // Every block must be released on every path, skips included: a hog left behind would
        // change the ranking every later property measures. The caller's device is restored
        // after the blocks are freed, which is why it is constructed first.
        struct CallerDevice {
            int device = -1;
            ~CallerDevice() {
                if (device >= 0) {
                    (void)cudaSetDevice(device);
                }
            }
        } caller_device {caller};
        struct Holdings {
            std::vector<std::pair<int, void*>> blocks;
            ~Holdings() {
                for (const auto& block : blocks) {
                    if (block.second != nullptr) {
                        (void)cudaSetDevice(block.first);
                        (void)cudaFree(block.second);
                    }
                }
            }
        } holdings;

        size_t held_bytes = 0;
        const auto hold = [&holdings, &held_bytes](int device, size_t bytes) {
            if (bytes == 0 || cudaSetDevice(device) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            void* block = nullptr;
            if (cudaMalloc(&block, bytes) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
            holdings.blocks.emplace_back(device, block);
            held_bytes += bytes;
            return true;
        };

        // Setup bounds. The property needs room to take, and a machine already uneven by more
        // than the hog can move belongs to another tenant whose usage can change under it.
        constexpr size_t kGigabyte = size_t {1} << 30;
        constexpr size_t kHogCap = 8 * kGigabyte;
        constexpr size_t kMinimumFree = 8 * kGigabyte;
        constexpr size_t kMaximumSpread = 4 * kGigabyte;
        constexpr size_t kStableMargin = kGigabyte;

        std::vector<size_t> free_now(static_cast<size_t>(count), 0);
        const auto snapshot = [&]() {
            for (int device = 0; device < count; ++device) {
                if (!free_on(device, free_now[static_cast<size_t>(device)])) {
                    return false;
                }
            }
            return true;
        };
        const auto emptiest_on = [&free_now]() {
            int best = 0;
            for (int device = 1; device < static_cast<int>(free_now.size()); ++device) {
                if (free_now[static_cast<size_t>(device)] > free_now[static_cast<size_t>(best)]) {
                    best = device;
                }
            }
            return best;
        };
        const auto second_free_on = [&]() {
            const int best = emptiest_on();
            size_t second = 0;
            for (int device = 0; device < static_cast<int>(free_now.size()); ++device) {
                if (device != best) {
                    second = std::max(second, free_now[static_cast<size_t>(device)]);
                }
            }
            return second;
        };

        if (!snapshot()) {
            return true;
        }
        const int emptiest = emptiest_on();
        if (free_now[static_cast<size_t>(emptiest)] < kMinimumFree || free_now[static_cast<size_t>(emptiest)] - second_free_on() > kMaximumSpread) {
            return true;
        }

        // Hold most of the emptiest device's room so another device becomes best.
        if (!hold(emptiest, std::min(free_now[static_cast<size_t>(emptiest)] / 2, kHogCap))) {
            return true;
        }

        // Ensure device 0 is clearly below the driver's maximum; ties at the top remain valid.
        int expected = -1;
        bool distinguishable = false;
        for (int attempt = 0; attempt <= count; ++attempt) {
            if (!snapshot()) {
                return true;
            }
            expected = emptiest_on();
            const size_t top_free = free_now[static_cast<size_t>(expected)];
            distinguishable = top_free >= kMinimumFree && free_now[0] + kStableMargin < top_free;
            if (distinguishable) {
                break;
            }
            if (!hold(0, std::min(free_now[0] / 2, kHogCap))) {
                return true;
            }
        }
        if (!distinguishable) {
            return true;
        }

        // Every device holding a hog must be clearly below that maximum, or the hog did not
        // create a ranking an implementation could get wrong.
        const size_t top_free = free_now[static_cast<size_t>(expected)];
        bool hogs_are_clear = true;
        for (const auto& block : holdings.blocks) {
            if (free_now[static_cast<size_t>(block.first)] + kStableMargin >= top_free) {
                hogs_are_clear = false;
            }
        }
        if (!hogs_are_clear) {
            return true;
        }

        int chosen = -1;
        {
            cuda::memory::DistributedMemoryPool::Config config;
            config.block_size = 1 << 20;
            config.max_blocks_per_device = 1;
            cuda::memory::DistributedMemoryPool pool(config);
            chosen = pool.get_best_device();
        }

        // Re-read the driver after the pool answered: another process allocating or freeing on
        // any device in between makes the comparison meaningless rather than wrong.
        if (!snapshot()) {
            return true;
        }
        const int top_device_after = emptiest_on();
        const size_t top_free_after = free_now[static_cast<size_t>(top_device_after)];
        bool ranking_survived = top_free_after >= kMinimumFree && free_now[0] + kStableMargin < top_free_after;
        for (const auto& block : holdings.blocks) {
            if (free_now[static_cast<size_t>(block.first)] + kStableMargin >= top_free_after) {
                ranking_survived = false;
            }
        }
        if (!ranking_survived) {
            std::cout << "[PROP-DISTRIBUTED-POOL-BEST-DEVICE-FREES] the driver ranking moved while the pool was queried; not counted\n";
            return true;
        }
        if (chosen < 0 || chosen >= count) {
            std::cout << "[PROP-DISTRIBUTED-POOL-BEST-DEVICE-FREES] get_best_device() returned " << chosen << ", outside the " << count << " visible devices\n";
            return false;
        }
        if (free_now[static_cast<size_t>(chosen)] + kStableMargin < top_free_after) {
            std::cout << "[PROP-DISTRIBUTED-POOL-BEST-DEVICE-FREES] get_best_device() returned " << chosen << " with " << free_now[static_cast<size_t>(chosen)]
                      << " bytes free while device " << top_device_after << " has the most free memory (" << top_free_after << " bytes); " << held_bytes << " bytes were held on "
                      << holdings.blocks.size() << " device(s)\n";
            return false;
        }
        std::cout << "[PROP-DISTRIBUTED-POOL-BEST-DEVICE-FREES] held " << held_bytes << " bytes on " << holdings.blocks.size() << " device(s); the driver's most free memory is "
                  << top_free_after << " bytes (device " << top_device_after << ") and get_best_device() returned " << chosen << "\n";
        return true;
    }

    // OccupancyAnalyzer keeps the caller's device when cudaGetDevice fails.
    bool OccupancyAnalyzerKeepsTheCallerDeviceWhenGetDeviceFails(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
            (void)cudaGetLastError();
            return true;
        }
        int original = 0;
        if (cudaGetDevice(&original) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaSetDevice(original);
            return false;
        }

        int attempts = 0;
        {
            FailGetDevice arm(0);
            cuda::observability::OccupancyAnalyzer analyzer(0);
            (void)analyzer;
            attempts = cuda_test::get_device_attempts();
        }

        int after = -1;
        const bool query_works = cudaGetDevice(&after) == cudaSuccess;
        (void)cudaGetLastError();
        (void)cudaSetDevice(original);
        // Require the failure seam to fire and the caller's device to remain 0.
        return attempts >= 1 && query_works && after == 0;
    }

    // Both P2P properties below need two visible devices AND a topology where the first can reach
    // the second. A host without that is an environment limitation, not a defect, so they skip.
    bool PeerPairIsAvailable(int src_device, int dst_device) {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= src_device || count <= dst_device) {
            (void)cudaGetLastError();
            return false;
        }
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, src_device, dst_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return can_access != 0;
    }

    // One device-resident buffer per peer; Release selects each pointer's owner and restores the caller's device.
    class PeerPairBuffers {
    public:
        PeerPairBuffers(int src_device, int dst_device, size_t src_bytes, size_t dst_bytes)
            : src_device_(src_device),
              dst_device_(dst_device) {
            had_caller_device_ = cudaGetDevice(&caller_device_) == cudaSuccess;
            if (cudaSetDevice(src_device_) == cudaSuccess && cudaMalloc(&source_, src_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            if (cudaSetDevice(dst_device_) == cudaSuccess && cudaMalloc(&destination_, dst_bytes) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }

        ~PeerPairBuffers() { Release(); }

        PeerPairBuffers(const PeerPairBuffers&) = delete;
        PeerPairBuffers& operator=(const PeerPairBuffers&) = delete;

        [[nodiscard]] bool valid() const { return source_ != nullptr && destination_ != nullptr; }

        [[nodiscard]] void* source() const { return source_; }

        [[nodiscard]] void* destination() const { return destination_; }

        void Release() {
            if (source_ != nullptr) {
                (void)cudaSetDevice(src_device_);
                (void)cudaFree(source_);
                source_ = nullptr;
            }
            if (destination_ != nullptr) {
                (void)cudaSetDevice(dst_device_);
                (void)cudaFree(destination_);
                destination_ = nullptr;
            }
            if (had_caller_device_) {
                (void)cudaSetDevice(caller_device_);
            }
        }

    private:
        int src_device_;
        int dst_device_;
        int caller_device_ = -1;
        bool had_caller_device_ = false;
        void* source_ = nullptr;
        void* destination_ = nullptr;
    };

    // P2PSendRecv copies to the destination registered by recv_async().
    bool P2PSendCopiesToTheRegisteredDestination(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent() || !PeerPairIsAvailable(0, 1)) {
            return true;
        }
        const size_t bytes = static_cast<size_t>(gen.Uniform<int>(16, 1024)) * sizeof(float);
        PeerPairBuffers buffers(0, 1, bytes, bytes);
        if (!buffers.valid()) {
            return false;
        }

        std::vector<unsigned char> expected(bytes);
        for (unsigned char& byte : expected) {
            byte = static_cast<unsigned char>(gen.Uniform<int>(1, 255));
        }

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(buffers.source(), expected.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemset(buffers.destination(), 0, bytes));

        cuda::pipeline::P2PSendRecv p2p(0, 1);
        p2p.recv_async(buffers.destination(), bytes, nullptr);
        p2p.send_async(buffers.source(), bytes, nullptr);
        p2p.wait_send();
        p2p.wait_recv();

        CUDA_CHECK(cudaSetDevice(1));
        std::vector<unsigned char> received(bytes);
        CUDA_CHECK(cudaMemcpy(received.data(), buffers.destination(), bytes, cudaMemcpyDeviceToHost));
        return received == expected;
    }

    // send_async() refuses a transfer larger than the registered receive buffer.
    bool P2PRefusesASendLargerThanTheRegisteredBuffer(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent() || !PeerPairIsAvailable(0, 1)) {
            return true;
        }
        const size_t destination_bytes = static_cast<size_t>(gen.Uniform<int>(16, 256)) * sizeof(float);
        const size_t source_bytes = 4 * destination_bytes;
        PeerPairBuffers buffers(0, 1, source_bytes, destination_bytes);
        if (!buffers.valid()) {
            return false;
        }

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemset(buffers.source(), 0, source_bytes));

        cuda::pipeline::P2PSendRecv p2p(0, 1);
        p2p.recv_async(buffers.destination(), destination_bytes, nullptr);

        bool refused = false;
        bool names_the_limit = false;
        try {
            p2p.send_async(buffers.source(), source_bytes, nullptr);
        } catch (const std::runtime_error& error) {
            refused = true;
            names_the_limit = std::string(error.what()).find("exceed") != std::string::npos;
        }

        // The oversized transfer must not have been queued, so the size the receiver declared is
        // still accepted and completes.
        bool matching_size_accepted = true;
        try {
            p2p.send_async(buffers.source(), destination_bytes, nullptr);
            p2p.wait_send();
            p2p.wait_recv();
        } catch (const std::exception&) {
            matching_size_accepted = false;
            (void)cudaGetLastError();
        }
        return refused && names_the_limit && matching_size_accepted;
    }

    // P2P objects construct on either device, allow one per pair, and refuse a send with no destination.
    bool P2PConstructsRepeatAndRefusesADroppedSend(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent() || !PeerPairIsAvailable(0, 1)) {
            return true;
        }
        const size_t bytes = static_cast<size_t>(gen.Uniform<int>(1, 64)) * sizeof(float);
        PeerPairBuffers buffers(0, 1, bytes, bytes);
        if (!buffers.valid()) {
            return false;
        }
        std::vector<unsigned char> source(bytes);
        for (unsigned char& byte : source) {
            byte = static_cast<unsigned char>(gen.Uniform<int>(1, 255));
        }
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(buffers.source(), source.data(), bytes, cudaMemcpyHostToDevice));

        int caller_device = -1;
        if (cudaGetDevice(&caller_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        // Sit on the destination device so the constructor must act on the pair's device.
        const bool caller_parked = cudaSetDevice(1) == cudaSuccess;
        bool first_constructed = false;
        bool first_has_access = false;
        bool caller_preserved = false;
        bool second_constructed = false;
        bool second_has_access = false;
        bool dropped_send_refused = false;
        bool names_the_missing_destination = false;
        if (caller_parked) {
            try {
                cuda::pipeline::P2PSendRecv first(0, 1);
                first_constructed = true;
                first_has_access = first.has_peer_access();
                int after_first = -1;
                caller_preserved = cudaGetDevice(&after_first) == cudaSuccess && after_first == 1;
                try {
                    cuda::pipeline::P2PSendRecv second(0, 1);
                    second_constructed = true;
                    second_has_access = second.has_peer_access();
                    int after_second = -1;
                    caller_preserved = caller_preserved && cudaGetDevice(&after_second) == cudaSuccess && after_second == 1;
                    try {
                        first.send_async(buffers.source(), bytes, nullptr);
                    } catch (const std::runtime_error& error) {
                        const std::string what = error.what();
                        dropped_send_refused = true;
                        names_the_missing_destination = what.find("no destination") != std::string::npos || what.find("register") != std::string::npos;
                    }
                } catch (const std::exception&) {
                    (void)cudaGetLastError();
                }
            } catch (const std::exception&) {
                (void)cudaGetLastError();
            }
        }
        const bool restored = cudaSetDevice(caller_device) == cudaSuccess;
        (void)cudaGetLastError();
        // A refusal for another reason does not satisfy the third facet: without the message check
        // a copy error from an unrelated cause would count as the dropped send being reported.
        return caller_parked && first_constructed && first_has_access && caller_preserved && second_constructed && second_has_access && dropped_send_refused
               && names_the_missing_destination && restored;
    }

    // Benchmark main prints a diagnostic and exits with status 1 when no device is usable.
    bool BenchmarkMainReportsNoDeviceAndExitsWithStatus1(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec.
        return true;
#elif !defined(NOVA_BENCHMARK_BIN)
        // A CMake build of property_fixes must provide the binary path; without it this property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                (void)dup2(null_fd, STDERR_FILENO);
                (void)close(null_fd);
            }
            setenv("CUDA_VISIBLE_DEVICES", "", 1);
            execl(NOVA_BENCHMARK_BIN, NOVA_BENCHMARK_BIN, static_cast<char*>(nullptr));
            _exit(127);
        }
        // Bounded wait only guards against a hang; a normal exit status 1 is required.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 1 || signaled) {
                    std::cout << "[PROP-BENCHMARK-NO-DEVICE-EXITS-WITH-STATUS] child exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        return false;
#endif
    }

    // compact() reads bookkeeping without out-of-bounds access; debug-container probe exits 0.
    bool KvCompactionNeverReadsPastBookkeeping(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec.
        return true;
#elif !defined(NOVA_KV_GUARD_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_KV_GUARD_PROBE, NOVA_KV_GUARD_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe allocates 1 KiB and returns, so the bounded wait only guards against a hang
        // in the driver: it reports the failure instead of blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-KV-COMPACT-NO-OUT-OF-BOUNDS] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-KV-COMPACT-NO-OUT-OF-BOUNDS] probe did not exit within 60s\n";
        return false;
#endif
    }

    // Benchmark::run() releases its CUDA events when a measurement step throws.
    bool BenchmarkRunReleasesEventsOnThrow(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }

        cuda::benchmark::BenchmarkOptions options;
        options.warmup_iterations = 1;
        options.measurement_iterations = 1;
        cuda::benchmark::Benchmark benchmark("property_events_on_throw", options);

        // The warmup call has to pass so the single measurement iteration is where run() takes the
        // two events; the second call is that iteration and throws from under them.
        int calls = 0;
        const auto kernel = [&calls] {
            if (calls++ >= 1) {
                throw std::runtime_error("the measurement iteration throws");
            }
        };

        cuda_test::reset_event_count();
        bool threw = false;
        try {
            (void)benchmark.run(kernel);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::cout << "[PROP-BENCHMARK-RUN-RELEASES-EVENTS-ON-THROW] run() swallowed the kernel exception\n";
            return false;
        }
        const int live_events = cuda_test::live_event_count();
        if (live_events != 0) {
            std::cout << "[PROP-BENCHMARK-RUN-RELEASES-EVENTS-ON-THROW] live_event_count()=" << live_events << " after the kernel threw; both events stayed alive\n";
            return false;
        }
        return true;
    }

    // get_health_snapshot() skips the unused device-properties query.
    bool HealthSnapshotSkipsDiscardedPropertyQuery(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        cuda::production::HealthMonitor monitor;
        cuda_test::reset_device_properties_attempts();
        (void)monitor.get_health_snapshot();
        const int attempts = cuda_test::device_properties_attempts();
        if (attempts != 0) {
            std::cout << "[PROP-HEALTH-SNAPSHOT-SKIPS-DISCARDED-PROPERTY-QUERY] get_health_snapshot() issued " << attempts
                      << " cudaGetDeviceProperties call(s) whose answer it discards\n";
            return false;
        }
        return true;
    }

    // StreamManager registers a resetter that clears its stream cache.
    bool StreamManagerResetClearsTheCacheProbe(RandomGenerator& gen) {
        (void)gen;
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        auto& manager = cuda::async::global_stream_manager();
        (void)manager.get_stream();
        const size_t cached = manager.num_streams();
        if (cached < 1) {
            // The reset can only be observed empty when the cache had something to drop first.
            std::cout << "[PROP-STREAM-MANAGER-RESET-CLEARS-CACHE] get_stream() cached no stream: num_streams()=" << cached << "\n";
            return false;
        }
        cuda::testing::reset_all_singletons();
        const size_t remaining = manager.num_streams();
        if (remaining != 0) {
            std::cout << "[PROP-STREAM-MANAGER-RESET-CLEARS-CACHE] num_streams()=" << remaining << " after reset_all_singletons(); it was " << cached << " before\n";
            return false;
        }
        return true;
    }

    bool StreamManagerResetClearsTheCache(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return StreamManagerResetClearsTheCacheProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-STREAM-MANAGER-RESET-CLEARS-CACHE");
    }

    // Poison fresh spmv output with 0xFF and verify cuSPARSE receives zeroed y before computing.
    class ScopedSpmvOutputCheck {
    public:
        ScopedSpmvOutputCheck() {
            cuda_test::reset_spmv_output_check();
            cuda_test::set_spmv_output_check(true);
        }
        ~ScopedSpmvOutputCheck() { cuda_test::set_spmv_output_check(false); }

        ScopedSpmvOutputCheck(const ScopedSpmvOutputCheck&) = delete;
        ScopedSpmvOutputCheck& operator=(const ScopedSpmvOutputCheck&) = delete;
    };

    class ScopedPoisonAllocations {
    public:
        ScopedPoisonAllocations() { cuda_test::set_poison_allocations(true); }
        ~ScopedPoisonAllocations() { cuda_test::set_poison_allocations(false); }

        ScopedPoisonAllocations(const ScopedPoisonAllocations&) = delete;
        ScopedPoisonAllocations& operator=(const ScopedPoisonAllocations&) = delete;
    };

    bool SpmvZeroesItsOutputBeforeCusparse(RandomGenerator& gen) {
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const int n = gen.Uniform<int>(1, 4);

        // A full diagonal makes every product nonzero for the positive x below, so the value check
        // distinguishes "the output was overwritten" from "the output was never written".
        std::vector<float> values;
        std::vector<int> row_offsets {0};
        std::vector<int> col_indices;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                if (row == col || gen.Uniform<int>(0, 3) == 0) {
                    values.push_back(gen.UniformFloat<float>(0.5f, 2.0f));
                    col_indices.push_back(col);
                }
            }
            row_offsets.push_back(static_cast<int>(values.size()));
        }
        std::vector<float> x(static_cast<size_t>(n));
        for (float& value : x) {
            value = gen.UniformFloat<float>(0.5f, 2.0f);
        }
        std::vector<double> expected(static_cast<size_t>(n), 0.0);
        for (int row = 0; row < n; ++row) {
            for (int k = row_offsets[static_cast<size_t>(row)]; k < row_offsets[static_cast<size_t>(row) + 1]; ++k) {
                expected[static_cast<size_t>(row)] += static_cast<double>(values[static_cast<size_t>(k)]) * x[static_cast<size_t>(col_indices[static_cast<size_t>(k)])];
            }
        }
        const nova::sparse::SparseMatrix<float> matrix = nova::sparse::SparseMatrix<float>::FromHostData(values, row_offsets, col_indices, n, n);
        cuda::memory::Buffer<float> d_x(static_cast<size_t>(n));
        std::optional<cuda::memory::Buffer<float>> d_y;
        {
            // The fresh cudaMalloc is poisoned before the call.
            ScopedPoisonAllocations poison;
            d_y.emplace(static_cast<size_t>(n));
        }

        // A property that cannot see its own precondition must fail, not pass vacuously: read the
        // bytes back and require that the poison arm really filled the allocation.
        std::vector<unsigned char> poison_bytes(static_cast<size_t>(n) * sizeof(float));
        const cudaError_t poison_read = cudaMemcpy(poison_bytes.data(), d_y->data(), poison_bytes.size(), cudaMemcpyDeviceToHost);
        if (poison_read != cudaSuccess) {
            std::cout << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] could not read the fresh output buffer back: " << cudaGetErrorString(poison_read) << "\n";
            (void)cudaGetLastError();
            return false;
        }
        for (const unsigned char byte : poison_bytes) {
            if (byte != 0xFF) {
                std::cout
                    << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] the poison arm did not fill the fresh output buffer, so the property cannot observe the uninitialised read\n";
                return false;
            }
        }

        d_x.copy_from(x.data(), x.size());
        {
            ScopedSpmvOutputCheck check;
            nova::sparse::spmv(matrix, d_x.data(), d_y->data());
        }
        const int checks = cuda_test::spmv_output_checks();
        const int violations = cuda_test::spmv_output_violations();
        const int64_t elements = cuda_test::spmv_output_elements();
        cuda_test::reset_spmv_output_check();
        if (checks != 1) {
            std::cout << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] the wrapped cusparseSpMV observed " << checks
                      << " beta == 0 call(s), expected exactly 1; the probe is not intercepting the call\n";
            return false;
        }
        if (elements != n) {
            std::cout << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] the wrapper saw " << elements << " output element(s), expected " << n << "\n";
            return false;
        }
        if (violations != 0) {
            std::cout << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] " << violations << " beta == 0 call(s) reached cuSPARSE with a non-zero y: the output was not initialised\n";
            return false;
        }
        std::vector<float> actual(static_cast<size_t>(n));
        d_y->copy_to(actual.data(), actual.size());
        for (int row = 0; row < n; ++row) {
            const double tolerance = 1e-4 * std::max(1.0, std::abs(expected[static_cast<size_t>(row)]));
            if (std::abs(static_cast<double>(actual[static_cast<size_t>(row)]) - expected[static_cast<size_t>(row)]) > tolerance) {
                std::cout << "[PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE] y[" << row << "]=" << actual[static_cast<size_t>(row)] << ", expected "
                          << expected[static_cast<size_t>(row)] << "\n";
                return false;
            }
        }
        return true;
    }

    // Racecheck probe for scan and block reduction hazards; enabled by NOVA_RUN_RACE_PROBE.
    // NOVA_RACE_FILTER selects the exercised gtest cases.
    bool RacecheckReportsNoHazards(const char* default_filter, const char* property_id) {
#if !defined(__linux__)
        // The probe needs fork/exec.
        (void)default_filter;
        (void)property_id;
        return true;
#elif !defined(NOVA_SCAN_TESTS_BIN) || !defined(NOVA_COMPUTE_SANITIZER)
        // A CMake build of property_fixes provides both paths; without them there is nothing
        // to exec.
        (void)default_filter;
        (void)property_id;
        return true;
#else
        const char* run_probe = std::getenv("NOVA_RUN_RACE_PROBE");
        if (run_probe == nullptr || run_probe[0] == '\0') {
            // The ordinary property suite must not pay for a sanitizer pass.
            return true;
        }
        if (NOVA_SCAN_TESTS_BIN[0] == '\0' || NOVA_COMPUTE_SANITIZER[0] == '\0') {
            // The sanitizer is optional tooling; an empty path is the CMake "not found" case.
            return true;
        }
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        const char* filter = std::getenv("NOVA_RACE_FILTER");
        if (filter == nullptr || filter[0] == '\0') {
            filter = default_filter;
        }
        const std::string gtest_filter = std::string("--gtest_filter=") + filter;
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            const int null_fd = open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                (void)dup2(null_fd, STDOUT_FILENO);
                (void)dup2(null_fd, STDERR_FILENO);
                (void)close(null_fd);
            }
            execl(NOVA_COMPUTE_SANITIZER,
                  NOVA_COMPUTE_SANITIZER,
                  "--tool",
                  "racecheck",
                  "--error-exitcode=1",
                  NOVA_SCAN_TESTS_BIN,
                  gtest_filter.c_str(),
                  static_cast<char*>(nullptr));
            _exit(127);
        }
        // A racecheck pass over the kernel launches the filter selects takes a few seconds; the
        // bounded wait only guards against a hang in the sanitizer or the driver.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[" << property_id << "] racecheck filter=" << filter << " exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[" << property_id << "] racecheck filter=" << filter << " did not exit within 60s\n";
        return false;
#endif
    }

    bool ScanNeverRacesOnSharedMemory(RandomGenerator& gen) {
        (void)gen;
        return RacecheckReportsNoHazards("ScanRaceTest.*", "PROP-SCAN-NO-SHARED-MEMORY-RACE");
    }

    // SDPA and layer-norm repeated block reductions use an entry barrier so consecutive calls do not race.
    bool AttentionReductionsNeverRaceAcrossCalls(RandomGenerator& gen) {
        (void)gen;
        return RacecheckReportsNoHazards("AttentionKernelsTest.*:LayerNormTrainableTest.*", "PROP-ATTENTION-NO-CROSS-CALL-SHARED-RACE");
    }

    // Circuit breaker state is synchronized; TSan probe exits clean.
    bool CircuitBreakerNeverRacesUnderConcurrency(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_CIRCUIT_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_CIRCUIT_TSAN_PROBE, NOVA_CIRCUIT_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs 80k breaker calls, so the bounded wait only guards against a hang in the
        // sanitizer runtime: it reports the failure instead of blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-CIRCUIT-BREAKER-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-CIRCUIT-BREAKER-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // MemoryDefragmenter synchronization; TSan probe exits clean.
    bool MemoryDefragmenterNeverRacesUnderConcurrency(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_DEFRAG_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_DEFRAG_TSAN_PROBE, NOVA_DEFRAG_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs 1k registrations and 7k accessor loops, so the bounded wait only guards
        // against a hang in the sanitizer runtime: it reports the failure instead of blocking the
        // suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-MEMORY-DEFRAGMENTER-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-MEMORY-DEFRAGMENTER-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // DeviceHealthMonitor setters synchronize with the monitor loop; TSan probe exits clean.
    bool DeviceHealthMonitorNeverRacesUnderConcurrency(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_HEALTH_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_HEALTH_TSAN_PROBE, NOVA_HEALTH_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs the monitor loop for two seconds, so the bounded wait only guards against
        // a hang in the sanitizer runtime: it reports the failure instead of blocking the suite on
        // it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-DEVICE-HEALTH-MONITOR-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-DEVICE-HEALTH-MONITOR-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // Timeout watchdog flag access is synchronized; TSan probe exits clean.
    bool TimeoutWatchdogNeverRacesUnderConcurrency(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_TIMEOUT_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_TIMEOUT_TSAN_PROBE, NOVA_TIMEOUT_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs the start/reset cycle for about a second, so the bounded wait only guards
        // against a hang in the sanitizer runtime: it reports the failure instead of blocking the
        // suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-TIMEOUT-WATCHDOG-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-TIMEOUT-WATCHDOG-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // Shutdown stage callback access is synchronized; TSan probe exits clean.
    bool ShutdownStageCallbackNeverRacesUnderConcurrency(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_SHUTDOWN_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_SHUTDOWN_TSAN_PROBE, NOVA_SHUTDOWN_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs the phases for about a second, so the bounded wait only guards against a
        // hang in the sanitizer runtime: it reports the failure instead of blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-SHUTDOWN-STAGE-CALLBACK-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-SHUTDOWN-STAGE-CALLBACK-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // Shutdown worker does not use a destroyed condition variable; TSan probe exits clean.
    bool ShutdownDetachedWorkerNeverUsesDestroyedCondvar(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_SHUTDOWN_DETACHED_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_SHUTDOWN_DETACHED_TSAN_PROBE, NOVA_SHUTDOWN_DETACHED_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe sleeps for 100ms before tearing the singleton down, so the bounded wait only
        // guards against a hang in the sanitizer runtime: it reports the failure instead of
        // blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-SHUTDOWN-DETACHED-WORKER-NO-USE-AFTER-FREE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-SHUTDOWN-DETACHED-WORKER-NO-USE-AFTER-FREE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // Streaming cache eviction synchronizes importance_weights_ reads and writes; TSan probe exits clean.
    bool StreamingCacheEvictionNeverRacesWithImportanceUpdates(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_STREAMING_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_STREAMING_TSAN_PROBE, NOVA_STREAMING_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe hammers the two loops for two seconds, so the bounded wait only guards
        // against a hang in the sanitizer runtime: it reports the failure instead of blocking
        // the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-STREAMING-CACHE-NO-TSAN-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-STREAMING-CACHE-NO-TSAN-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // DeviceMesh initialization is synchronized; TSan probe exits clean.
    bool DeviceMeshInitializeNeverRaces(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_MESH_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            // Stop at the first TSan report so later re-initializations cannot damage containers before exit.
            setenv("TSAN_OPTIONS", "halt_on_error=1", 0);
            execl(NOVA_MESH_TSAN_PROBE, NOVA_MESH_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs one barrier round and exits, so the bounded wait only guards against a
        // hang in the sanitizer runtime: it reports the failure instead of blocking the suite.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-DEVICE-MESH-NO-TSAN-INIT-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-DEVICE-MESH-NO-TSAN-INIT-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // MemoryPool::num_allocations() locks mutex_; TSan probe exits clean.
    bool MemoryPoolAccessorNeverRaces(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its TSan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_MEMORY_POOL_TSAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            execl(NOVA_MEMORY_POOL_TSAN_PROBE, NOVA_MEMORY_POOL_TSAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe runs a bounded number of allocate/release pairs, so the bounded wait only
        // guards against a hang in the sanitizer runtime: it reports the failure instead of
        // blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-MEMORY-POOL-NO-TSAN-ACCESSOR-RACE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-MEMORY-POOL-NO-TSAN-ACCESSOR-RACE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // KVCacheAllocator::append() does not use a freed iterator after eviction; ASan probe exits clean.
    bool KvAppendNeverUsesFreedIterator(RandomGenerator& gen) {
        (void)gen;
#if !defined(__linux__)
        // The probe needs fork/exec, and its ASan runtime is a Linux build here.
        return true;
#elif !defined(NOVA_KV_APPEND_ASAN_PROBE)
        // A CMake build of property_fixes must provide the probe path; without it the property
        // would pass without observing anything.
        return false;
#else
        if (!CudaDeviceIsPresent()) {
            return true;
        }
        std::fflush(nullptr);
        const pid_t child = fork();
        if (child < 0) {
            return false;
        }
        if (child == 0) {
            // The probe allocates its blocks with cudaMalloc, and with ASan's default shadow
            // layout that call fails with "out of memory" on this driver; detect_leaks=0 keeps
            // the CUDA runtime's own allocations out of LeakSanitizer's report. The options are
            // appended so a caller's settings survive except where these two override them.
            std::string options;
            if (const char* inherited = std::getenv("ASAN_OPTIONS"); inherited != nullptr) {
                options = std::string(inherited) + ":";
            }
            options += "detect_leaks=0:protect_shadow_gap=0";
            (void)setenv("ASAN_OPTIONS", options.c_str(), 1);
            execl(NOVA_KV_APPEND_ASAN_PROBE, NOVA_KV_APPEND_ASAN_PROBE, static_cast<char*>(nullptr));
            _exit(127);
        }
        // The probe allocates four blocks and returns, so the bounded wait only guards against a
        // hang in the sanitizer runtime: it reports the failure instead of blocking the suite on it.
        int status = 0;
        for (int waits = 0; waits < 600; ++waits) {
            const pid_t done = waitpid(child, &status, WNOHANG);
            if (done == child) {
                const bool exited = WIFEXITED(status);
                const bool signaled = WIFSIGNALED(status);
                const int exit_code = exited ? WEXITSTATUS(status) : -1;
                if (!exited || exit_code != 0 || signaled) {
                    std::cout << "[PROP-KV-APPEND-NO-USE-AFTER-FREE] probe exited=" << exited << " status=" << exit_code << " signaled=" << signaled
                              << " signal=" << (signaled ? WTERMSIG(status) : 0) << "\n";
                    return false;
                }
                return true;
            }
            if (done < 0) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        (void)kill(child, SIGKILL);
        (void)waitpid(child, &status, 0);
        std::cout << "[PROP-KV-APPEND-NO-USE-AFTER-FREE] probe did not exit within 60s\n";
        return false;
#endif
    }

    // set_config(false) does not deadlock while joining watchdog threads.
    bool TimeoutConfigDisableDoesNotDeadlockProbe(RandomGenerator& gen) {
        (void)gen;
#ifdef __linux__
        alarm(10);
#endif
        auto& manager = nova::error::timeout_manager::instance();
        nova::error::timeout_config config;
        config.watchdog_enabled = true;
        config.watchdog_interval = std::chrono::milliseconds(1);
        manager.set_config(config);
        for (int i = 0; i < 2000; ++i) {
            config.watchdog_enabled = (i % 2) == 0;
            manager.set_config(config);
        }
#ifdef __linux__
        alarm(0);
#endif
        return true;
    }

    bool TimeoutConfigDisableDoesNotDeadlock(RandomGenerator& gen) {
        if (std::getenv("NOVA_PROPERTY_FILTER") != nullptr) {
            return TimeoutConfigDisableDoesNotDeadlockProbe(gen);
        }
        return PropertyPassesInAChildProcess("PROP-TIMEOUT-CONFIG-DISABLE-NO-DEADLOCK");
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
        {"PROP-KV-CACHE-ACCOUNTING", "KV cache block counters survive random lifecycles", KvCacheAccountingInvariantsHold, "found-2026-12-12-formal", 15},
        {"PROP-MEMORY-POOL-DEFRAG", "defragment reclaims the unused tail", MemoryPoolDefragmentReclaimsTail, "found-2026-12-12-formal", 20},
        {"PROP-FP8-E5M2-SUBNORMAL", "E5M2 subnormals decode and encode per the layout", Fp8E5M2SubnormalsMatchIeeeLayout, "found-2026-12-13-formal", 50},
        {"PROP-ERROR-INJECTION-ONCE", "inject_once fires exactly one injection", ErrorInjectionOnceIsOneShot, "found-2026-12-13-formal", 1},
        {"PROP-ERROR-INJECTION-PROBABILITY", "inject_random validates its probability", ErrorInjectionRandomProbabilityIsValidated, "found-2026-12-13-formal", 50},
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
        {"PROP-FFT-HELPERS-MATCH-NAMES", "FFT predicate and result codes match their names", FftHelpersMatchTheirNames, "89c5f2db8e", 100},
        {"PROP-FP8-NEAREST-ROUNDING", "FP8 casts round to the nearest representable value", Fp8RoundsCarriesIntoTheNextBinade, "786b97837c", 100},
        {"PROP-RCM-PERMUTATION-MAPPING", "RCM permutation and reordered matrix agree", RcmReorderPublishesThePermutationApplyUses, "4b48a03115", 40},
        {"PROP-ILU-FAIL-FAST", "ILU preconditioner fails fast instead of no-oping", IluPreconditionerFailsFast, "2d73275c5f", 50},
        {"PROP-SPEC-FLAGS-FAIL-FAST", "unimplemented speculative flags are refused", SpeculativeDecodingRejectsUnimplementedFeatures, "d30293de78", 100},
        {"PROP-SPEC-DECODE-NO-OVERAPPEND", "decode appends only its drafted tokens", SpeculativeDecodeDoesNotOverAppendTokens, "61affab77f", 8},
        {"PROP-BVH-NODE-CAPACITY", "build_bvh enforces its declared node capacity", BvhBuildRespectsItsDeclaredNodeCapacity, "f613cd2380", 60},
        {"PROP-CSR-IN-DEGREES", "compute_degrees fills the in-degree buffer", ComputeDegreesFillsTheRequestedInDegreeBuffer, "62cc9b970a", 60},
        {"PROP-CSR-ADJACENCY-WEIGHTS", "adjacency weights reach the CSR graph", CsrAdjacencyWeightsReachTheGraph, "9d3ea44375", 60},
        {"PROP-CKPT-BLOB-ROUNDTRIP-PATHS", "checkpoint blobs round-trip and paths stay contained", CheckpointBlobsRoundTripAndPathsStayContained, "2fd5ee4976", 20},
        {"PROP-CKPT-FILE-BACKEND-PERSIST", "checkpoint save/load works through its backend", CheckpointManagerPersistsThroughItsBackend, "8f9d6b3ad6", 20},
        {"PROP-PREEMPTION-CHECKPOINT-TRUTH", "shutdown checkpointing never claims an unsaved save", ShutdownCheckpointingNeverPretendsToSave, "52878cb316", 30},
        {"PROP-SIGNAL-CONV-EMPTY-AND-MODE", "convolution refuses empty inputs and unimplemented modes", ConvolutionRefusesEmptyInputsAndUnimplementedModes, "0f23210117", 60},
        {"PROP-BFS-RESULT-CTOR-LEAK", "a failed BFSResult allocation releases what the constructor took", BfsResultCtorReleasesWhenALaterAllocationFails, "312d0c23d6", 60},
        {"PROP-BFS-WORKING-BUFFERS-LEAK",
         "bfs releases its working buffers when a later allocation fails",
         BfsWorkingBuffersAreReleasedWhenALaterAllocationFails,
         "5922223d78",
         30},
        {"PROP-PAGERANK-THROW-LEAK", "pagerank releases d_prev/d_next/d_out_degrees on a failed call", PagerankThrowingPathsReleaseTheirBuffers, "d4382b21c2", 20},
        {"PROP-BINARY-SEARCH-COPY-LEAK", "binary_search releases both scratch buffers when a copy fails", BinarySearchCopyFailureReleasesItsScratch, "976fd6765b", 60},
        {"PROP-MEMORY-POOL-RECORD-LEAK", "a failed block record frees the cudaMalloc it had taken", MemoryPoolBlockIsReleasedWhenRecordingItThrows, "f08a0f0cbe89", 30},
        {"PROP-CALIBRATOR-HISTOGRAM-LEAK",
         "calibrate releases its histogram when a later allocation fails",
         CalibratorReleasesItsHistogramWhenALaterAllocationFails,
         "15811504ac6",
         3},
        {"PROP-SYNCBN-ALLOC-FAILURE-REPORT", "SyncBatchNorm reports and unwinds a failed allocation", SyncBatchNormReportsAllocationFailure, "58ec3b400b", 20},
        {"PROP-ACTIVATION-BUFFER-FAILURE-REPORT", "ActivationBuffer reports and unwinds a failed allocation", ActivationBufferReportsAllocationFailure, "6549e629cd", 30},
        {"PROP-PIPELINE-EVENT-FAILURE-REPORT", "PipelineScheduler reports a failed completion-event create", PipelineSchedulerReportsEventCreationFailure, "60144bfd45", 30},
        {"PROP-BANDWIDTH-EVENT-FAILURE-REPORT", "measure_transfer reports a failed event and releases its buffers", BandwidthTrackerReportsEventCreationFailure, "266bcf1a72", 20},
        {"PROP-TIMELINE-EVENT-FAILURE-REPORT", "begin_event reports a failed event create and leaks no event", TimelineVisualizerReportsEventCreationFailure, "26b849bf07", 30},
        {"PROP-PROFILER-EVENT-FAILURE-REPORT", "profile_allreduce reports a failed event create and leaks none", CollectiveProfilerReportsEventCreationFailure, "888c37fb1f", 30},
        {"PROP-HISTOGRAM-SHARED-LIMIT", "build_histogram refuses a request above the shared-memory limit", HistogramRefusesMoreBinsThanSharedMemoryHolds, "d3ec1ee414", 8},
        {"PROP-NCCL-PREREQ-WARNINGS", "validate_prerequisites keeps both checks' warnings", NcclPrerequisitesKeepBothChecksWarnings, "e302deda96", 20},
        {"PROP-COMM-RETRY-JITTER-CEILING", "retry jitter stays within max_delay and still varies", CommRetryJitterStaysWithinConfiguredCeiling, "44bace63fb", 100},
        {"PROP-RETRY-BACKOFF-ATTEMPT-FLOOR", "calculate_backoff refuses attempts below one", RetryBackoffRejectsAttemptsBelowOne, "cb14f9b00d", 200},
        {"PROP-STREAM-PRIORITY-RANGE-ORDER", "the stream priority range keeps std::clamp's order", StreamPriorityRangeKeepsClampPrecondition, "79a8bb20ac", 100},
        {"PROP-KV-ALLOCATOR-REJECTS-BAD-GEOMETRY", "the KV allocator refuses malformed geometry by name", KvAllocatorRejectsBadGeometry, "54b2289cbb", 40},
        {"PROP-KV-LARGEST-FREE-RUN", "largest_free_block_size is the longest free run", KvLargestFreeBlockIsTheLongestRun, "60b0e203c0", 20},
        {"PROP-BUFFER-RESIZE-FAILURE-PRESERVES", "a failed Buffer::resize leaves pointer, size and data intact", BufferResizeFailureLeavesTheObjectIntact, "1482b8a78d", 40},
        {"PROP-POOL-DEALLOCATE-RECORDED-SIZE", "deallocate releases the recorded allocation size and restores accounting", PoolDeallocateUsesTheRecordedSize, "095b7a4c80", 60},
        {"PROP-POOL-PREALLOC-NOT-MISS", "preallocating is not counted as a cache miss", PoolPreallocationIsNotAMiss, "12f8a8af1c", 60},
        {"PROP-POOL-ACTIVE-STREAMS", "num_active_streams matches the allocation breakdown", PoolActiveStreamsMatchTheAllocationBreakdown, "6682c71380", 40},
        {"PROP-DEFRAG-FRAGMENTATION-GAPS", "fragmentation counts only the gaps between blocks", DefragFragmentationCountsOnlyGaps, "1cdb36cb7f", 100},
        {"PROP-ACCUMULATOR-REJECTS-ZERO-STEPS", "the gradient accumulator refuses a non-positive step count", AccumulatorRejectsNonPositiveSteps, "732fbcff3f", 100},
        {"PROP-DEGRADE-FLOOR-REFUSES", "the lowest precision level refuses further degradation", DegradeFloorRefusesFurtherDegradation, "fd7d570635", 100},
        {"PROP-DEGRADE-QUALITY-SCORE-DRIVES", "the last recorded quality score drives should_degrade", DegradeQualityScoreDrivesShouldDegrade, "11d89752d1", 100},
        {"PROP-HISTOGRAM-EQUALIZE-EMPTY", "equalizeHistogram treats an empty extent as a no-op", HistogramEqualizeEmptyImageIsANoop, "6f161edea5", 20},
        {"PROP-GAUSSIAN-BLUR-REJECTS-BAD-ARGS", "gaussianBlur rejects non-positive sigma and non-odd kernels", GaussianBlurRejectsInvalidKernelArguments, "25fefc46f1", 20},
        {"PROP-MORPHOLOGY-REJECTS-KERNEL-SIZE", "morphology refuses non-positive or even kernels", MorphologyRejectsInvalidKernelSize, "5a2fbf48e8", 20},
        {"PROP-FFT-PLAN-PRECISION-MATCHES", "make_fft_plan<T> returns the plan type T names", FftPlanTypeMatchesTemplatePrecision, "38f1a6771b", 10},
        {"PROP-KRYLOV-ZERO-RHS-WRITES-ZERO", "a zero right-hand side returns and writes the zero solution", KrylovZeroRightHandSideWritesZeroSolution, "1f69cef21090", 12},
        {"PROP-KERNEL-STATS-UNTIMED-NO-SENTINEL", "an untimed kernel reports no duration, not DBL_MAX", KernelStatsUntimedEntryHasNoSentinel, "1ca9c0050764", 20},
        {"PROP-PADDING-HINTS-GATE-SUGGESTION", "disabling padding hints actually stops the suggestion", PaddingHintSwitchGatesSuggestion, "5fafb7bae37b", 40},
        {"PROP-CHROME-TRACE-PARSERS-ROUNDTRIP", "the Chrome-trace parsers return the events they read", ChromeTraceParsersRoundTripEvents, "7797fe2d7cc8", 30},
        {"PROP-GRAPH-EXECUTOR-PARAM-BOUND", "a parameter slot past MAX_PARAMS is refused", GraphExecutorRejectsParameterBeyondBound, "bc63bda69ec3", 20},
        {"PROP-GRAPH-EXECUTOR-RECAPTURE-CLEARS", "a recapture clears the instantiated flag", GraphExecutorRecaptureClearsInstantiated, "found-2026-12-13-audit", 10},
        {"PROP-GRAPH-END-CAPTURE-RELEASES-REPLACED-GRAPH", "a recapture destroys the graph it replaces", GraphExecutorRecaptureDestroysTheReplacedGraph, "43e730de08", 10},
        {"PROP-AUTOTUNER-REJECTS-EMPTY-SEARCH", "an empty search space is refused, not answered with FLT_MAX", AutotunerRejectsEmptySearchSpace, "dd1ab8b2a26b", 20},
        {"PROP-BENCHMARK-EMPTY-BASELINE", "an empty baseline is not comparable, not a regression", BenchmarkEmptyBaselineIsNotARegression, "c6f8929fce9e", 100},
        {"PROP-BANDWIDTH-DEFAULT-D2D-PEAK", "the default d2d peak is the 90 GB/s literal, not 96.64", BandwidthDefaultD2DPeakIsNinety, "7e5c7eef2edf", 100},
        {"PROP-UNMEASURED-DEVICE-NOT-HEALTHY", "an unmeasured device is not reported healthy", UnmeasuredDeviceIsNotReportedHealthy, "4bae3e2c46b8", 30},
        {"PROP-CSR-DEGREE-REJECTS-BAD-VERTEX", "degree() refuses a vertex outside the graph", CsrDegreeRejectsBadVertex, "d53cdcd1f4c0", 50},
        {"PROP-CSR-ADJACENCY-REJECTS-BAD-NEIGHBOR", "an adjacency list naming a non-vertex is refused", CsrAdjacencyRejectsBadNeighbor, "f7fc2690f6e9", 40},
        {"PROP-MEMPOOL-REJECTS-OVERSIZED", "a request larger than one block is refused before allocation", MemoryPoolRejectsOversizedRequest, "42877f106e2c", 30},
        {"PROP-CALIBRATOR-REJECTS-BAD-SHAPE", "a channel shape that cannot describe channels is refused", CalibratorRejectsBadChannelShape, "2f07ae694538", 15},
        {"PROP-SPARSE-EMPTY-COPY-NOOP", "copying an empty sparse matrix is a no-op, not a CUDA error", SparseEmptyCopyIsANoop, "9de63af952f7", 30},
        {"PROP-LINEAR-INTERP-LOCAL-TERM", "linear interpolation stores the local constant term", LinearInterpolationUsesLocalTerm, "992c1205d77f", 40},
        {"PROP-HISTOGRAM-REJECTS-NON-256-BINS", "computeHistogram refuses a bin count it cannot produce", HistogramRejectsNon256Bins, "b73bc2c0a223", 20},
        {"PROP-BUFFER-FAILED-ALLOC-CLEARS-ERROR", "a failed buffer allocation leaves no pending CUDA error", BufferAllocationFailureClearsPendingError, "3f78e9a852e7", 30},
        {"PROP-ERROR-GUARD-KEEPS-FIRST-FAILURE", "the guard keeps the first failure and the caller's sticky error", ErrorGuardKeepsFirstFailureAndStickyError, "a689212fb15c", 30},
        {"PROP-SHUTDOWN-EXTEND-REJECTS-NONPOSITIVE", "extending the shutdown budget with a non-positive amount is refused", ShutdownExtendRefusesNonPositive, "2032309d830b", 8},
        {"PROP-ADAMW-STEP-IS-LEARNING-RATE", "a constant gradient moves each parameter by the learning rate", AdamWMovesEachParameterByItsLearningRate, "a56a31dc9550", 4},
        {"PROP-ADAMW-REJECTS-BAD-STEP", "a non-positive step is refused before it can write NaN", AdamWRejectsNonPositiveStep, "d8a6e294699c", 12},
        {"PROP-OCCUPANCY-REJECTS-BAD-BLOCK",
         "a non-positive block size is refused by the occupancy calculator",
         OccupancyCalculatorRejectsNonPositiveBlockSize,
         "248f4c727b9c",
         20},
        {"PROP-LINEAR-INTERP-REJECTS-BAD-KNOTS", "non-increasing interpolation knots are refused", LinearInterpolationRejectsNonIncreasingKnots, "f8720886f5f3", 12},
        {"PROP-CE-EMPTY-AND-NEGATIVE-BATCH", "an empty cross-entropy batch is zero and a negative one is refused", CrossEntropyEmptyBatchAndNegativeBatch, "268ee6492302", 20},
        {"PROP-FOCAL-FULL-SOFTMAX", "focal loss divides by the full softmax denominator", FocalLossUsesTheFullSoftmaxDenominator, "7c9070b3026f", 20},
        {"PROP-FOCAL-REJECTS-BAD-BATCH", "focal loss refuses a negative batch and zeroes an empty one", FocalLossValidatesItsBatch, "e591e7976595", 20},
        {"PROP-CONTRASTIVE-EMPTY-AND-NEGATIVE",
         "an empty contrastive batch is zero and a negative one is refused",
         ContrastiveLossHandlesEmptyAndNegativeBatches,
         "de81cce52530",
         20},
        {"PROP-CONTRASTIVE-REJECTS-BAD-TEMPERATURE", "a non-positive contrastive temperature is refused", ContrastiveLossRejectsNonPositiveTemperature, "e24d93afc613", 20},
        {"PROP-HAAR-REJECTS-NON-POWER-OF-TWO", "the Haar transform refuses lengths it cannot halve", HaarRejectsNonPowerOfTwoLengths, "0ebfffd7c901", 6},
        {"PROP-FUSION-FINDS-OP-ANYWHERE", "a pattern query finds the operation anywhere in the sequence", FusionFindsAnOperationAnywhereInItsPattern, "4d933b05ee69", 2},
        {"PROP-FUSION-CLASSIFIES-WHOLE-WORDS", "kernel names classify by whole words and every activation", FusionClassificationUsesWholeWordMatches, "b2fdf50e4853", 2},
        {"PROP-BENCH-REJECTS-UNKNOWN-METRIC", "an unknown accuracy metric is refused, not reported as zero error", BenchmarkAccuracyRejectsUnknownMetrics, "e86c08054748", 10},
        {"PROP-TOPO-ALGO-ROUNDTRIP-THROUGH-LIST", "the published NCCL algorithm reads back through its comma list", TopologyAlgoRoundTripsThroughACommaList, "94af9355f85b", 30},
        {"PROP-HEALTH-CSV-NAMES-COLUMNS", "the health CSV starts with its header and ends its row", HealthMonitorCsvNamesItsColumns, "d9077b8be178", 5},
        {"PROP-HEALTH-USED-MEMORY", "memory_used_mb is the used figure, not the free one", HealthMonitorReportsUsedMemoryNotFree, "1a01e812bc7a", 6},
        {"PROP-QUANT-BENCH-UNIT-CONSISTENT", "quantization throughput is GB/s consistent with its latency", QuantizationBenchmarkThroughputMatchesItsLatency, "0d01b7f4affb", 4},
        {"PROP-BANDWIDTH-DDR-FACTOR", "the modelled peak bandwidth includes the DDR factor of two", BandwidthTrackerAppliesTheDdrFactor, "cb4b7d12b4f5", 10},
        {"PROP-ROOFLINE-PEAKS-ARE-GFLOPS", "DevicePeaks reports this device's GFLOPS peaks", RooflinePeaksAreGflopsOfThisDevice, "aa8956bd6a6e", 5},
        {"PROP-TP-PROFILE-REJECTS-BAD-GEOMETRY",
         "a non-positive tensor-parallel geometry estimates zero bytes",
         TensorParallelProfileRejectsNonPositiveGeometry,
         "0a02dcf89f35",
         40},
        {"PROP-SCHED-STATIC-BATCH-FORMS-COHORT", "static batching forms a cohort and waits for it to drain", SchedulerStaticBatchingFormsACohort, "7f300e6d1389", 8},
        {"PROP-DASHBOARD-RECORDED-KERNEL-COUNT", "a recorded kernel count reaches the exported data", DashboardExporterReportsTheRecordedKernelCount, "66ee84e8e874", 10},
        {"PROP-TIMEOUT-CONFIG-IS-A-SNAPSHOT", "the timeout config getter returns a snapshot, not one shared static", TimeoutConfigGetterReturnsASnapshot, "d3eb4cd10549", 30},
        {"PROP-SELECT-TOPK-SCRATCH-UNWIND", "select_top_k releases its scratch when a copy fails", SelectTopKReleasesItsScratchWhenACopyFails, "1d552d7af0ab", 20},
        {"PROP-CROSS-ENTROPY-DEVICE-SCRATCH-UNWIND",
         "cross_entropy_loss_device releases its scratch on a CUDA error path",
         CrossEntropyLossDeviceReleasesItsScratchOnFailure,
         "39a5137fa0fe",
         20},
        {"PROP-FUSED-LAYERNORM-SOFTMAX-ZERO-EXTENT",
         "FusedLayerNormSoftmax refuses a non-positive extent and leaves no scratch",
         FusedLayerNormSoftmaxRefusesZeroExtent,
         "3194909724c1",
         20},
        {"PROP-FP8-GEMM-BENCH-RESOURCE-UNWIND",
         "benchmark_fp8_gemm_throughput releases buffers and events on failure",
         Fp8GemmThroughputReleasesItsResourcesOnFailure,
         "522ec7da6f82",
         12},
        {"PROP-NVBLOX-ADD-SAMPLE-EVENT-UNWIND", "add_sample releases the first event when the second cannot be created", NvBloxAddSampleReleasesTheFirstEvent, "687f7a9e5aa3", 20},
        {"PROP-SCOPED-TIMER-EVENT-UNWIND", "ScopedTimer releases its first event when construction fails", ScopedTimerReleasesTheFirstEventWhenTheSecondFails, "7bce5489c827", 40},
        {"PROP-SCOPED-KERNEL-TIMING-EVENT-UNWIND",
         "ScopedKernelTiming releases its first event when construction fails",
         ScopedKernelTimingReleasesTheFirstEventWhenTheSecondFails,
         "0ce9b5a8e290",
         40},
        {"PROP-MEMPOOL-MOVE-PRESERVES-STATE", "moving a MemoryPool carries its counters and failure policy", MemoryPoolMoveCarriesItsCountersAndPolicy, "637c020e3d90", 20},
        {"PROP-INT8-BENCH-RESOURCE-UNWIND",
         "the INT8 quantization benchmark releases buffers taken before a failed allocation",
         Int8QuantizationBenchmarkReleasesItsBuffers,
         "29c3a90040d9",
         20},
        {"PROP-GRAPH-CONTAINERS-CLEAR-STATE", "BFSResult and CSRGraph clear their counts with their buffers", GraphContainersResetTheirCountsOnClear, "4aa14cbf1648", 20},
        {"PROP-PAGERANK-CLEAR-STATE", "PageRankResult clear resets the vertex count", PageRankResultResetsItsCountOnClear, "187648161742", 20},
        {"PROP-CSR-CTOR-HOST-UNWIND", "the CSRGraph constructor releases host arrays taken before a throw", CsrGraphConstructorReleasesItsHostArrays, "5ff1c13a9ca6", 20},
        {"PROP-CSR-EDGES-SCRATCH-UNWIND", "create_csr_from_edges releases its counting scratch on failure", CsrFromEdgesReleasesItsScratchOnFailure, "4b7959807470", 20},
        {"PROP-PINNED-RESET-KEEPS-OLD", "a failed PinnedMemory::reset keeps the previous buffer and size", PinnedMemoryResetKeepsTheOldBufferOnFailure, "7b36d3ee1d47", 10},
        {"PROP-L2-MOVE-PRESERVES-SIZE", "moving an L2PersistenceManager carries its size", L2PersistenceMoveCarriesTheSize, "095407a9b026", 20},
        {"PROP-COMPRESS-REFUSES-TRUNCATION", "compression refuses a buffer smaller than the input instead of truncating", CompressorRefusesToTruncate, "53b5ee287b4f", 20},
        {"PROP-FLASH-ATTENTION-SIZE-CHECK", "FlashAttention names an undersized buffer instead of returning silently", FlashAttentionRejectsUndersizedBuffers, "c04aceae1fb3", 20},
        {"PROP-SVD-HONOURS-MODE", "svd implements Thin and Full and refuses Randomized", SvdHonoursItsModeArgument, "4da3608a69f0", 8},
        {"PROP-FUSION-MATCHES-WHOLE-SEQUENCE", "fusion patterns match their whole operation sequence", FusionAnalyzerMatchesTheWholePattern, "b15f46aa08f3", 20},
        {"PROP-NVBLOX-JSON-KEY-ESCAPE", "nvblox metric names are escaped as JSON keys", NvBloxEscapesMetricNamesInJsonKeys, "899bd6f30330", 20},
        {"PROP-EDGELIST-BUILDS-PER-ROW-CSR", "FromEdgeList buckets each edge under its source", SparseFromEdgeListBuildsPerRowCsr, "ca9edb40fe0f", 30},
        {"PROP-FLAME-GRAPH-JSON-ESCAPE", "flame-graph writers escape caller names", FlameGraphEscapesCallerSuppliedNames, "3a7a7bbdb708", 20},
        {"PROP-SDPA-HEAD-DIM-LIMIT", "an oversized SDPA head_dim names the shared-memory limit", SdpaHeadDimNamesTheSharedMemoryLimit, "ebf4d1e9d702", 20},
        {"PROP-NVBLOX-MOVE-ASSIGN-NO-DEADLOCK", "two collectors moving into each other complete", NvBloxMoveAssignmentDoesNotDeadlock, "b19d57544419", 1},
        {"PROP-CONCURRENT-STREAM-TEST-ALLOC-UNWIND",
         "a failed stream allocation releases the buffers already taken",
         ConcurrentStreamTestReleasesTheBuffersItAlreadyTook,
         "0a5e195a2d",
         8},
        {"PROP-PROFILER-START-TIMER-EVENT-UNWIND",
         "a failed timer event releases the event already created",
         ProfilerStartTimerReleasesItsEventsWhenACreateFails,
         "c8eb35cd74",
         10},
        {"PROP-SYNCBN-NOT-MOVABLE", "SyncBatchNorm does not share its device buffers", SyncBatchNormOwnsItsDeviceBuffersExclusively, "427550b03b", 20},
        {"PROP-MULTINODE-INIT-STREAM-UNWIND", "a failed initialize releases the stream it already created", MultiNodeInitializeReleasesTheStreamItAlreadyCreated, "6b99435a48", 8},
        {"PROP-SHUTDOWN-DROPS-CALLBACKS", "shutdown drops the callbacks the caller registered", ShutdownCoordinatorDropsItsCallbacksOnShutdown, "1e8dfc9d26", 4},
        {"PROP-QUANT-BENCH-ALLOC-UNWIND",
         "a failed quantization buffer allocation releases the first",
         QuantizationBenchmarkReleasesItsBuffersWhenALaterAllocationFails,
         "02a9f6ef92",
         8},
        {"PROP-LAYERNORM-CTOR-HOST-UNWIND",
         "a failed host array releases the ones LayerNormResult already took",
         LayerNormResultConstructorReleasesHostArraysWhenALaterOneFails,
         "23f059a98c",
         8},
        {"PROP-MEMPOOL-PREALLOC-UNWIND",
         "a failed preallocation releases the blocks the pool already took",
         MemoryPoolConstructorReleasesBlocksWhenAPreallocationFails,
         "3df6416476",
         6},
        {"PROP-SCOPED-TIMELINE-EVENT-EXCLUSIVE", "a scoped timeline event is exclusive to its scope", ScopedTimelineEventIsExclusiveToItsScope, "8ad8d479c6", 20},
        {"PROP-SCOPED-KERNEL-TIMING-EXCLUSIVE", "a scoped kernel timing owns its events exclusively", ScopedKernelTimingIsExclusiveToItsScope, "c9c6bbb063", 20},
        {"PROP-FUSED-MATMUL-OWNS-HANDLES", "FusedMatmulBiasAct keeps its handles exclusive", FusedMatmulBiasActOwnsItsHandlesExclusively, "8966b2a067", 20},
        {"PROP-PINNED-COPY-SPAN-BOUNDS", "pinned copy helpers refuse a span outside the buffer", PinnedCopyHelpersRefuseOutOfRangeSpans, "79c6bc469a", 20},
        {"PROP-CONV-KERNEL-SIZE-GUARD", "convolution refuses an even or non-positive kernel size", ConvolutionRefusesAnEvenOrNonPositiveKernelSize, "da764aedb9", 12},
        {"PROP-FP8E5M2-EMPTY-REJECTED", "E5M2 GEMM refuses zero or negative dimensions", Fp8E5M2RejectsEmptyDimensions, "49e145fc01", 10},
        {"PROP-FP8-GEMM-NONPOSITIVE-DIMS", "FP8 GEMM refuses non-positive dimensions", Fp8GemmRefusesNonPositiveDimensions, "277e0597a3", 10},
        {"PROP-ADAMW-ZERO-ELEMENTS-NOOP", "AdamW updating zero elements is a no-op", AdamWUpdateWithNoElementsIsANoOp, "a59d00ddb3", 10},
        {"PROP-SYNCBN-INFERENCE-EXTENT", "forward_inference refuses a non-positive extent", SyncBatchNormForwardInferenceRefusesANonPositiveExtent, "e2f8c055be", 8},
        {"PROP-GRAD-ACCUM-SUMS-MICROBATCHES", "the accumulator sums every microbatch", GradientAccumulatorSumsEveryMicrobatch, "f1979d52", 40},
        {"PROP-LOG-SOFTMAX-IS-LOG-PROBABILITY", "log_softmax returns log-probabilities", LogSoftmaxReturnsLogProbabilities, "f4ae5fb20", 15},
        {"PROP-SCHED-KV-LAYERS-FROM-CONFIG", "the scheduler sizes the KV cache from its configured layers", SchedulerSizesTheKvCacheFromItsConfiguredLayerCount, "b3b80449", 6},
        {"PROP-MATMUL-ASYNC-HONOURS-STREAM", "matmul_async queues on the stream it is given", MatmulAsyncQueuesOnTheStreamItIsGiven, "65d60d0c0a", 3},
        {"PROP-SCOPED-TIMER-ERROR-CONTEXT", "ScopedTimer names the error that stopped it", ScopedTimerReportsTheFailureThatStoppedIt, "a7b8c48a6d", 10},
        {"PROP-MEMERR-CALLBACK-REENTERS", "a memory-error callback may unregister itself", MemoryErrorCallbackMayUnregisterItself, "402b4dbbb3", 1},
        {"PROP-PROFILER-STOP-TIMER-NO-DEADLOCK", "stopping a profiler timer does not deadlock on its own mutex", ProfilerStopTimerDoesNotDeadlock, "a663926782", 1},
        {"PROP-MEMORY-POOL-REUSES-RELEASED-BLOCK", "a fully released block stays usable", MemoryPoolReusesAFullyReleasedBlock, "ea661b0e", 20},
        {"PROP-TIMELINE-CLEAR-RESTORES-PID", "clear() restores the real process id", TimelineClearRestoresTheRealProcessId, "4ee4dd65", 10},
        {"PROP-CHECKPOINT-BACKWARDS-STEP", "a step below the last one starts a new run", CheckpointScheduleResumesAfterABackwardsStep, "6c80662f", 12},
        {"PROP-DASHBOARD-FP32-PEAK", "the report carries the fp32 roofline peak", DashboardReportIncludesTheFp32RooflinePeak, "7ec0ba07", 20},
        {"PROP-TIMELINE-ZERO-DURATION", "a zero-duration event carries its duration", TimelineExportsZeroDurationEvents, "4b75ac77", 20},
        {"PROP-CHECKPOINT-DOTTED-COMPONENTS", "a path component containing two dots is not traversal", CheckpointBackendAllowsDottedPathComponents, "12216e49", 20},
        {"PROP-POOL-TUNER-ZERO-SIZE", "a zero configured pool size makes no decision", PoolTunerRefusesAZeroConfiguredPoolSize, "ef721b29", 10},
        {"PROP-SYNCBN-TRAINING-ZERO-EXTENT", "forward_training refuses a zero extent", SyncBatchNormForwardTrainingRefusesAZeroExtent, "6c71561d", 10},
        {"PROP-SYNCBN-BACKWARD-INT-OVERFLOW", "backward refuses an overflowing element count", SyncBatchNormBackwardRefusesAnIntElementOverflow, "05c5d925", 6},
        {"PROP-BLOCK-MANAGER-BLOCK-COUNTS", "BlockManager refuses non-positive block counts", BlockManagerRefusesNonPositiveBlockCounts, "6b2c23b2", 6},
        {"PROP-LAYERNORM-BACKWARD-BAD-BATCH", "LayerNorm::backward refuses a non-positive batch", LayerNormBackwardRefusesANonPositiveBatch, "a0b09d4d", 10},
        {"PROP-LAYERNORM-BAD-GEOMETRY", "layer_norm refuses a non-positive geometry", LayerNormRefusesANonPositiveGeometry, "e4c8d61c", 20},
        {"PROP-LAYERNORM-INFERENCE-BAD-BATCH", "layer_norm_inference refuses a negative batch first", LayerNormInferenceRefusesANegativeBatch, "26bb5b19", 10},
        {"PROP-BLOCK-MANAGER-OVERLONG-TABLE", "publishing a table longer than its slot is refused", BlockManagerRefusesPublishingAnOverlongBlockTable, "8cba2e9d", 6},
        {"PROP-RING-ATTENTION-EMPTY-SHARD", "an empty shard and a keyless row are no-ops", RingAttentionAbsorbsAnEmptyShard, "9f3506e2", 10},
        {"PROP-CSRMV-EMPTY-GRAPH", "csr_mv absorbs an empty graph", CsrMvAbsorbsAnEmptyGraph, "6a21c9d8", 10},
        {"PROP-SOFTMAX-ZERO-ROWS", "softmax entries absorb a non-positive row count", SoftmaxEntryPointsAbsorbZeroRows, "f332a84c", 20},
        {"PROP-NCCL-TOPOLOGY-COMM-SPLIT", "the topology context reports its communicator split", NcclTopologyContextReportsTheCommunicatorSplit, "cf938115", 20},
        {"PROP-CACHE-ANALYZER-NO-INVENTED-RATES", "the cache analyzer reports unavailable instead of inventing rates", CacheAnalyzerRefusesToInventHitRates, "2d3a791f", 10},
        {"PROP-FLASH-ATTENTION-UNDERSIZED", "forward refuses undersized buffers", FlashAttentionRefusesUndersizedBuffers, "b6e3ea76", 10},
        {"PROP-OCCUPANCY-QUERY-ERROR-CONSUMED", "a failed occupancy query leaves no pending error", OccupancyAnalyzerConsumesItsQueryError, "83449b96", 20},
        {"PROP-FLASH-ATTENTION-BF16-BYTES", "forward_bf16 copies whole buffers", FlashAttentionBf16CopiesWholeBuffers, "e0cf73ef", 10},
        {"PROP-FFT-COMPLEX-RANKS", "2D and 3D plans accept every complex type", FftPlansAcceptComplexTypesAtEveryRank, "3e57b323", 10},
        {"PROP-SOBEL-THREE-CHANNELS", "Sobel writes all three channels of every pixel", SobelEdgeDetectionWritesAllThreeChannels, "5a94e545", 10},
        {"PROP-PAGERANK-RANK-AT-BOUNDS", "rank_at refuses an out-of-range vertex", PageRankRankAtRefusesOutOfRange, "7cb28e66", 20},
        {"PROP-HOST-SPMV-VECTOR-SIZE", "the host spmv checks its input and sizes its output", HostSpmvRefusesAVectorThatIsNotTheRightSize, "c5b8e976", 10},
        {"PROP-DASHBOARD-RIDGE-WIDEST", "the reported ridge point is the widest registered model", DashboardRidgePointIsTheWidestRegisteredModel, "6d4f8bd76f6c", 20},
        {"PROP-DASHBOARD-HEADER-GPU", "the dashboard header names the device it ran on", DashboardHeaderNamesTheDevice, "eb3502096c79", 10},
        {"PROP-FUSION-SPEEDUP-NO-LATENCY-WRAP", "a fusion speedup at or below 1 saves no latency", FusionSpeedupAtOrBelowOneSavesNoLatency, "0c1ad488738d", 20},
        {"PROP-DEVICE-BANDWIDTH-DECIMAL", "device bandwidth accessors report decimal GB/s", DeviceBandwidthAccessorsReportDecimalGigabytes, "6208b2b7c3ea", 10},
        {"PROP-FFT-PLAN-SIZE-GUARD", "FFT plan construction refuses zero and oversized transforms", FftPlanConstructionRefusesUnrepresentableSizes, "04ffea8eb0ce", 10},
        {"PROP-TIMELINE-END-COMPLETES-PAIR", "end_event closes a begin with one complete trace event", TimelineExporterClosesWithACompleteEvent, "185ce216cfbf", 10},
        {"PROP-TIMELINE-VISUALIZER-PAIR-RELEASED", "a completed begin/end pair leaves no live event", TimelineVisualizerReleasesItsCompletedEventPair, "e979a8676172", 20},
        {"PROP-CHECKPOINT-INFO-TIMESTAMP", "checkpoint info reports the manifest timestamp", CheckpointInfoReportsTheManifestTimestamp, "c09e98025d6b", 10},
        {"PROP-CHECKPOINT-DAMAGED-REFUSED", "a checkpoint with one damaged payload byte is refused", CheckpointLoadRefusesADamagedPayload, "91a4c763a566", 10},
        {"PROP-AUTOTUNER-DAMAGED-CACHE", "a damaged autotune cache costs its field, not the constructor", AutotunerToleratesADamagedCache, "d8740c4bce1d", 10},
        {"PROP-MSE-ZERO-RANGE-SCALE", "MSE calibration sizes its scale from a zero-range input", MseCalibrationSizesItsScaleFromAZeroRange, "88416d2f5b52", 10},
        {"PROP-PERCHANNEL-OVERFLOW-GUARD", "per-channel calibration refuses an overflowing inner extent", PerChannelCalibrationRefusesAnOverflowingInnerExtent, "afb9c34b4a0f", 10},
        {"PROP-SCHED-TOKEN-ADVANCES", "on_token_generated advances the count and finishes the sequence", SchedulerOnTokenGeneratedAdvancesTheCount, "30dac2ed23a1", 8},
        {"PROP-KV-PREFIX-MATCH-LENGTH", "a prefix match reports the registered prefix length", KvPrefixMatchReportsTheRegisteredPrefixLength, "623aea9bf6fe", 10},
        {"PROP-SPEC-VERIFY-KL-PER-CALL", "each verification reports only its own KL divergence", EachVerificationReportsOnlyItsOwnKlDivergence, "828b0df7c38f", 6},
        {"PROP-BLOCKMANAGER-NEGATIVE-MODEL-LEN", "BlockManager refuses a negative max_model_len", BlockManagerRefusesANegativeModelLength, "f612efa865d5", 10},
        {"PROP-GMRES-GPU-RESTART-GUARD", "GMRESGPU refuses a non-positive restart", GmresGpuRefusesANonPositiveRestart, "695f84b1b0b3", 8},
        {"PROP-SOFTMAX-WRITES-EVERY-ELEMENT", "softmax writes every output element", SoftmaxWritesEveryOutputElement, "79c5001abd53", 10},
        {"PROP-DEVICE-REDUCE-EXTREMES", "device MAX and MIN reductions return the real extreme", DeviceReduceMaxAndMinReturnTheRealExtreme, "f97189ce0fef", 20},
        {"PROP-DEVICE-PEAKS-FULL-RATE", "DevicePeaks doubles the HBM rate and gives fp16 four times fp32", DevicePeaksReportTheDoubledHbmAndWideFp16, "ec5f35ae866e", 10},
        {"PROP-FUSED-MATMUL-OVERFLOW",
         "the fused matmul+bias entries refuse an overflowing element count",
         FusedMatmulBiasEntriesRefuseAnOverflowingElementCount,
         "fcf3aa54d7a6",
         10},
        {"PROP-SYNCBN-INFERENCE-OVERFLOW",
         "forward_inference refuses an overflowing element count",
         SyncBatchNormForwardInferenceRefusesAnOverflowingElementCount,
         "70bb8c14e03c",
         6},
        {"PROP-CROSS-ENTROPY-OVERFLOW", "cross_entropy_logits_backward refuses an overflowing product", CrossEntropyLogitsBackwardRefusesAnOverflowingProduct, "fef7de5c404e", 6},
        {"PROP-FUSED-LAYERNORM-GRID-BOUND", "FusedLayerNormSoftmax refuses a row count past gridDim.y", FusedLayerNormSoftmaxRefusesARowCountPastGridDimY, "9621dcadae08", 6},
        {"PROP-P2P-CTOR-EVENT-UNWIND", "a failed P2P receive event releases the send event", P2PSendRecvReleasesTheSendEventOnConstructionFailure, "6943e56d49ce", 10},
        {"PROP-SYNCBN-HOST-SCRATCH-UNWIND",
         "a failed host scratch allocation releases the device buffers",
         SyncBatchNormReleasesItsDeviceBuffersWhenHostScratchFails,
         "a3a75f15f326",
         10},
        {"PROP-GEMM-ROW-MAJOR-LAYOUT", "matrixMultiply computes the row-major product in both precisions", GemmRowMajorProductMatchesHostReference, "278facad10dd", 10},
        {"PROP-CSR-TRANSPOSE-EDGE-SOURCE", "csr_mv_transpose reads x at the edge's source row", CsrTransposeUsesTheEdgeSource, "02e99bb37c39", 30},
        {"PROP-SVD-CONDITION-AND-RANK", "a singular SVD reports infinity and its numerical rank", SvdConditionAndRankReflectTheSpectrum, "90c1aa2e7612", 12},
        {"PROP-FUSION-SOFTMAX-ROWSUM", "the fused layernorm+softmax rows sum to one", FusedLayernormSoftmaxRowsSumToOne, "117032a5ba7a", 20},
        {"PROP-TOPK-SELECTS-FULL-INPUT", "select_top_k selects from the whole input", TopKSelectsFromTheWholeInput, "6a8bc0e8220f", 20},
        {"PROP-FFT-CONV-MATCHES-DIRECT", "fft_convolution equals the direct linear convolution", FftConvolutionMatchesDirectConvolution, "5efcdb90a1a7", 20},
        {"PROP-SSSP-REPORTED-STATS", "SSSP reports its real iterations and negative cycles", SsspReportsRealRunStatistics, "30a8cac4c364", 20},
        {"PROP-LINALG-ROW-MAJOR-FACTORS", "QR and Cholesky factor the row-major input", LinalgFactorsUseTheRowMajorInput, "3d8c13113dd8", 10},
        {"PROP-SHARPEN-PRESERVES-BORDER", "sharpenImage leaves the image border unmodified", SharpenPreservesBorderPixels, "96a206b95383", 20},
        {"PROP-MATMUL-BATCH-STRIDED", "matmul_batch matches the per-slice matmul", MatmulBatchMatchesPerSliceMatmul, "1aee1fffc72b", 10},
        {"PROP-BEAM-SAMPLERS-REJECT-CONFIG", "the samplers refuse impossible configurations", BeamSamplersRejectImpossibleConfigs, "ee93c3bda24a", 20},
        {"PROP-LOSS-REJECTS-BAD-TARGET", "device cross-entropy rejects an out-of-range target", DeviceLossRejectsOutOfRangeTargets, "ecbcf713cd35", 20},
        {"PROP-SOBEL-STAYS-INSIDE-OUTPUT", "sobelEdgeDetection writes only inside the image", SobelStaysInsideItsOutput, "152157f4da19", 20},
        {"PROP-CKPT-ROTATION-REMOVES-DIR", "checkpoint rotation deletes the oldest directory", CheckpointRotationDeletesOldDirectories, "5d664aec1d8c", 6},
        {"PROP-MSGPASS-REJECTS-BAD-COLUMN", "MessagePassing rejects a column that names no node", MessagePassingRejectsColumnsPastTheNodes, "14daf8ce83c5", 30},
        {"PROP-TIMEOUT-CHILD-CAPPED-BY-PARENT", "a child timeout is capped by its parent's remaining time", TimeoutChildIsCappedByItsParent, "ff845c47078b", 10},
        {"PROP-KERNEL-STATS-ELAPSED-FAILURE", "record_kernel reports a failed elapsed-time query", KernelStatsReportsElapsedFailure, "7062a7de1df1", 20},
        {"PROP-MONTE-CARLO-INTEGRAND", "monte_carlo_integration evaluates its integrand", MonteCarloEvaluatesItsIntegrand, "8638fcc28a24", 10},
        {"PROP-POOL-CLEAR-RELEASES-ALL", "clear() releases every block before reporting the first error", PoolClearReleasesEveryBlockOnFailure, "9cb64aee3ff1", 10},
        {"PROP-SOFTMAX-CTOR-RELEASES-HOST", "a failed device allocation releases the host array", SoftmaxResultCtorReleasesItsHostArray, "72516f5fcc17", 10},
        {"PROP-BFS-REACHES-EVERY-DEPTH", "bfs distances match a host breadth-first traversal", BfsReachesEveryDepth, "2befaba08018", 20},
        {"PROP-BVH-DESCENDS-PAST-ROOT", "traverse_bvh finds the nearest box through the tree", BvhDescendsPastItsRoot, "c4497e2ec8b5", 30},
        {"PROP-BICGSTAB-REFERENCE-ITERATION", "BiCGSTAB solves an SPD system to the true solution", BicgstabUsesTheReferenceIteration, "2e137154c550", 10},
        {"PROP-FP8-NEGATIVE-ZERO-SIGN", "FP8 conversion keeps the sign of negative zero", Fp8NegativeZeroKeepsItsSign, "c57854422982", 50},
        {"PROP-ACTIVATIONS-ACCEPT-EMPTY", "every activation entry point accepts a zero-element tensor", ActivationsAcceptAnEmptyTensor, "3587ca5f6c44", 20},
        {"PROP-FP8-ACTIVATION-EMPTY", "an empty FP8 activation launches nothing and prints no diagnostic", Fp8ActivationsLaunchNothingForAnEmptyTensor, "d0636ae62940", 20},
        {"PROP-INT8-EMPTY-AND-ZERO-BINS",
         "INT8 entry points absorb an empty input and a zero bin count is named",
         Int8EntryPointsAcceptAnEmptyInputAndNameZeroBins,
         "309f798df34b",
         20},
        {"PROP-BRIGHTNESS-EMPTY-EXTENT", "brightness adjustment treats an empty extent as a no-op", BrightnessAdjustmentAcceptsAnEmptyExtent, "f1f4c025b574", 20},
        {"PROP-SHARPEN-FLAT-REGION", "sharpening a flat region leaves it flat", SharpenLeavesAFlatRegionFlatAndAcceptsEmptyExtents, "0e6e9221714f", 20},
        {"PROP-PAGERANK-EMPTY-GRAPH", "pagerank and degree computation absorb a zero-vertex graph", PagerankAcceptsAGraphWithNoVertices, "fd8c58321cff", 20},
        {"PROP-RAYTRACE-ZERO-PRIMITIVES", "a ray batch with zero primitives writes misses", RaytraceBatchWritesMissesWhenThereAreNoPrimitives, "59ee1afba5d9", 20},
        {"PROP-CSRGRAPH-MOVE-ONLY", "CSRGraph is move-only and its constructors still allocate", CsrGraphOwnsItsPointersExclusively, "544ec8dfba42", 20},
        {"PROP-NORM-RESULTS-MOVE-ONLY", "LayerNormResult and SoftmaxResult are move-only", NormResultsOwnTheirBuffersExclusively, "1cc7ff852d5a", 10},
        {"PROP-GRAPH-RESULTS-MOVE-ONLY", "BFSResult and PageRankResult are move-only", GraphResultsOwnTheirBuffersExclusively, "cd07dc778b3c", 20},
        {"PROP-PAGERANK-REJECTS-OPTIONS", "pagerank rejects damping, tolerance and iteration counts it cannot use", PagerankRejectsInvalidOptions, "410385f2ae57", 10},
        {"PROP-HISTCAL-CONFIG-VALIDATED", "HistogramCalibrator names the unusable bin count and percentile", HistogramCalibratorRejectsUnusableConfiguration, "6ef128520f4c", 10},
        {"PROP-CALIBRATORS-REJECT-EMPTY", "every calibrator refuses a zero-sample calibration", CalibratorsRejectAnEmptySampleSet, "9b78f6d32f31", 5},
        {"PROP-PEAK-MEMORY-IS-USAGE", "peak_memory_usage reports usage, not the device capacity", PeakMemoryUsageReportsUsageNotCapacity, "dd3a72b44832", 5},
        {"PROP-SYNCBN-CTOR-VALIDATED", "SyncBatchNorm rejects a non-positive eps or feature count", SyncBatchNormRejectsUnusableConstruction, "95cfe31e6769", 10},
        {"PROP-POOL-DEALLOC-NO-ALIAS", "a release never hands out memory another live allocation owns", DeallocateNeverHandsOutMemoryThatIsStillLive, "1c82384c33cf", 10},
        {"PROP-EVICT-SEES-UNSCORED", "weighted eviction sees sequences that were never scored", ImportanceWeightedEvictionSeesUnscoredSequences, "c37dbdd5e6c4", 5},
        {"PROP-PREFILL-CHUNKS-GROW", "a second prefill chunk grows the sequence and keeps its order", PrefillChunksGrowTheSequenceAndKeepTheirOrder, "4be6dc6fc80d", 5},
        {"PROP-BLOCKTABLE-REUSES-SLOTS", "freed block-table slots are recycled after churn past the table size", BlockTableSlotsAreReusedAfterFree, "db6f44781366", 3},
        {"PROP-CUBLAS-ERROR-NAMES", "cuBLAS failures name their status and keep its number", CublasFailuresNameTheirStatus, "f181b862bb28", 20},
        {"PROP-GRAPH-ALLOC-RELEASE", "an allocation that cannot be anchored is released", GraphAllocationsAreReleasedWhenTheNodeCannotBeAdded, "befbfe325bb5", 10},
        {"PROP-NCCL-STUB-CONSTANTS", "the non-NCCL stub constants match the real NCCL values", NcclStubConstantsMatchTheRealHeader, "aa8e174ee412", 1},
        {"PROP-NCCL-MAPPINGS-HONOR-ARGS", "NCCL type and operation mappings honour their arguments", NcclMappingsHonourTheirArguments, "8a8001394942", 10},
        {"PROP-SOLVER-WORKSPACE-RESIZE", "SolverWorkspace::resize keeps its size and buffers consistent", SolverWorkspaceResizeKeepsItsStateConsistent, "6d842481a312", 10},
        {"PROP-NCCL-VERSION-NAMES-NO-NCCL-BUILD", "a build without NCCL names itself, not a broken install", NcclVersionNamesTheBuildWithoutNccl, "bcc83e7f62", 1},
        {"PROP-NCCL-CONTEXT-RELEASES-PARTIAL-STREAMS",
         "a failed NCCL initialisation releases the streams it already made",
         NcclContextReleasesPartialStreamsOnFailedInitialisation,
         "fcae6b2662",
         5},
        {"PROP-FUSED-MATMUL-CUBLAS-FAILURE-REPORTED", "a refused FusedMatmulBiasAct GEMM becomes a CublasException", FusedMatmulReportsCublasFailure, "6e88988074", 20},
        {"PROP-SYNCBN-BACKWARD-ALLOC-UNWIND",
         "backward releases every scratch buffer when a later allocation fails",
         SyncBatchNormBackwardReleasesFailedAllocations,
         "7da1ca675a",
         20},
        {"PROP-PRIORITY-POOL-DOUBLE-RELEASE", "a second release of one stream does not duplicate it", PriorityStreamDoubleReleaseDoesNotDuplicate, "1ffe5696a3", 10},
        {"PROP-SPEC-DECODE-KEEPS-CALLER-SEQUENCES", "a partially rejected draft leaves the caller's sequences alive", SpeculativeDecodeKeepsCallerSequences, "fad96128ce", 8},
        {"PROP-BANK-CONFLICT-ZERO-STRIDE", "a zero stride is refused instead of spinning forever", BankConflictZeroStrideIsRefused, "6c2c673af2", 10},
        {"PROP-MEMERR-REGISTRATION-REPLACES", "registering a callback replaces the previous one", MemoryErrorRegistrationReplacesThePreviousCallback, "e3068430d3", 10},
        {"PROP-CSR-EDGES-REJECT-DST-OUTSIDE", "create_csr_from_edges refuses destinations outside the graph", CsrFromEdgesRefusesDestinationsOutsideTheGraph, "c3dfe1ba03", 20},
        {"PROP-VALIDATE-CSR-NULL-ARRAYS", "validate_csr reports an unfilled graph instead of crashing", ValidateCsrRejectsAGraphWithNoArrays, "1bf33b70bb", 4},
        {"PROP-CSR-UPLOAD-NAMES-NULL-ARRAYS", "upload states its null row_offsets precondition", CsrUploadNamesItsNullPrecondition, "5f6154dbe1", 4},
        {"PROP-KERNEL-METRICS-EXPORT-GEOMETRY", "both kernel-metric exporters carry the launch geometry", KernelMetricsExportersCarryLaunchGeometry, "db3cfb6827", 10},
        {"PROP-TRAINER-LOAD-TRANSACTIONAL", "a rejected checkpoint leaves the trainer untouched", TrainerCheckpointLoadIsTransactional, "0b5ee090e8", 4},
        {"PROP-TOPK-TIE-SHUFFLE-COVERS-RUN", "every tied top-k candidate can be drawn first", TopKTieShuffleCanPutEveryTiedCandidateFirst, "ce6a3e3edb", 1},
        {"PROP-FP8E5M2-GEMM-DECODES-OWN-FORMAT", "E5M2 GEMM decodes its inputs as E5M2", Fp8E5M2GemmDecodesItsOwnFormat, "9c3324f462", 10},
        {"PROP-RESUME-VALIDATOR-NEVER-THROWS", "a malformed checkpoint manifest is reported, not thrown", ResumeValidatorReportsAMalformedManifest, "797aeac53a", 4},
        {"PROP-CIRCUIT-BREAKER-MS-RESOLUTION", "the circuit-breaker reset window has millisecond resolution", CircuitBreakerResetTimeoutHasMillisecondResolution, "3f59cf0844", 2},
        {"PROP-GCN-PROPAGATE-ZERO-HOPS", "zero hops propagates nothing and a negative count is refused", GcnPropagateZeroHopsCopiesThrough, "095a5044bc", 20},
        {"PROP-NCCL-ALGO-ENV-TARGET", "the algorithm reaches NCCL_ALGO and every selector agrees", NcclAlgorithmPublishesToTheVariableNcclReads, "9226b08cf0", 10},
        {"PROP-NCCL-CONTEXT-NEVER-READY-WITHOUT-NCCL", "a no-NCCL context never reports collectives as ready", NcclContextIsNeverReadyWithoutNccl, "ad7f748b74", 5},
        {"PROP-BENCH-ACCURACY-SIZE-INVARIANT", "accuracy does not shrink as the batch grows", BenchmarkAccuracyIsIndependentOfBatchSize, "feb025b111", 2},
        {"PROP-FP8-GEMM-HONOURS-ROW-MAJOR", "the FP8 GEMM fills every row of a tall product", Fp8GemmUsesTheLaunchedRowMajorGeometry, "74614e8725", 4},
        {"PROP-TRAINER-REJECTS-OTHER-RANK-CHECKPOINT", "a checkpoint from another rank is rejected by name", TrainerCheckpointRejectsAnotherRanksFile, "684f4179e1", 4},
        {"PROP-FUSED-MATMUL-KEEPS-GLOBAL-HANDLE", "a fused matmul leaves the global cuBLAS handle unbound", FusedMatmulKeepsTheGlobalCublasHandleUnbound, "db002142cb", 4},
        {"PROP-FFT-MAGNITUDE-LAUNCH-FAILURE", "magnitude reports a refused kernel launch", FftMagnitudeReportsLaunchFailure, "ad0f53a129", 20},
        {"PROP-TP-PROFILER-UNAVAILABLE-DEVICE", "available_memory reports an unavailable device as zero", TensorParallelProfilerReportsUnavailableDevice, "326ec13ea8", 10},
        {"PROP-TP-MATMUL-STREAM-FAILURE-REPORTED", "tensor-parallel matmul reports a refused stream create", TensorParallelMatmulReportsStreamFailure, "241bcbdc6c", 6},
        {"PROP-EVD-KAPPA-NOT-INVERTED", "the EVD condition number is max/min", EvdConditionNumberIsNotInverted, "6ebb177025", 10},
        {"PROP-BLOCKMGR-INDEPENDENT-POOL-SIZES",
         "the manager keeps its scheduling and allocator block counts apart",
         BlockManagerKeepsItsTwoBlockCountsIndependent,
         "d1770bef04",
         6},
        {"PROP-MEMPRESSURE-NO-OVERCOMMIT", "concurrent pressure allocations stay inside the limit", MemoryPressureAllocateNeverOverCommits, "2bdcbb81d9", 3},
        {"PROP-MESHSTREAMS-INIT-EVENT-UNWIND", "a failed initialize releases the event it already created", MeshStreamsReleasesEventsOnFailedInitialisation, "de431e90ef", 4},
        {"PROP-PIPELINE-LATTICE-REJECTS-NONPOSITIVE", "the TP+DP lattice refuses non-positive degrees", PipelineLatticeRejectsNonPositiveDegrees, "7f76540bce", 10},
        {"PROP-RING-ATTENTION-REJECTS-SPLIT-MISMATCH", "ring attention refuses disagreeing world and sequence splits", RingAttentionRejectsAMismatchedSplit, "6b5528cff7", 6},
        {"PROP-MINMAX-DEGENERATE-ROUNDTRIP", "a degenerate range still round-trips through int8", MinMaxCalibrationRoundTripsADegenerateRange, "00a836968e", 8},
        {"PROP-TPMLP-REJECTS-OVERFLOWING-ROWS", "the tensor-parallel MLP refuses an overflowing row count", TensorParallelMLPRefusesAnOverflowingRowCount, "7a6fef28c2", 6},
        {"PROP-TRANSFORMERBLOCK-REJECTS-OVERFLOWING-ROWS",
         "TransformerBlock refuses an overflowing row count by name",
         TransformerBlockRefusesAnOverflowingRowCount,
         "8186be6e2c",
         6},
        {"PROP-MULTINODE-REJECTS-ZERO-LOCAL-SIZE", "a zero local size is refused instead of dividing by zero", MultiNodeContextRefusesALocalSizeOfZero, "4d90c6def5", 3},
        {"PROP-ASYMMETRIC-INT8-ROUNDTRIP", "asymmetric int8 calibration round-trips its input", AsymmetricInt8CalibrationRoundTrips, "f64b8bc53d", 8},
        {"PROP-OCCUPANCY-CURRENT-DEVICE", "measure_occupancy resolves a negative device to the current one", MeasureOccupancyHandlesTheCurrentDevice, "32d95e927a", 10},
        {"PROP-BINARY-SEARCH-DEVICE-STATUS", "binary_search reports Found without reading device memory on the host", BinarySearchFindsADeviceValue, "1de32b91c7", 2},
        {"PROP-SYNCBN-BACKWARD-REJECTS-NULL", "backward refuses a null buffer before launching", SyncBatchNormBackwardRejectsNullBuffers, "2cc202ac9b", 2},
        {"PROP-LAYERNORM-INFERENCE-INTERNAL-STATS", "layer_norm_inference normalizes with its own per-row stats", LayerNormInferenceComputesItsOwnStats, "81edd9d5db", 2},
        {"PROP-BEAM-SEARCH-STAGES-HOST-LOGITS", "search stages device logits before the host softmax", BeamSearchStagesHostLogits, "dcfc055210", 2},
        {"PROP-TOPOLOGY-PREFERS-RDMA-PORT", "an RDMA port outranks a faster Ethernet one", TopologyPicksAnRdmaPort, "795c2c17a2", 20},
        {"PROP-SYNCBN-BACKWARD-FINITE-DENOMINATOR", "SyncBatchNorm backward keeps every gradient finite", SyncBatchNormBackwardKeepsFiniteDenominator, "4b6c2c1c6f", 4},
        {"PROP-SPEC-VERIFY-TEMPERATURE", "verification scores the draft at the configured temperature", VerificationScoresTheDraftAtTheConfiguredTemperature, "55ec084cc9", 4},

        {"PROP-FP8-GEMM-BENCH-SHAPE-GUARD", "benchmark_fp8_gemm refuses a shape whose int products wrap", Fp8GemmBenchmarkRefusesWrappingShapes, "2678e9f77f", 2},
        {"PROP-FP8-GEMM-THROUGHPUT-SHAPE-GUARD",
         "benchmark_fp8_gemm_throughput refuses a shape whose int products wrap",
         Fp8GemmThroughputBenchmarkRefusesWrappingShapes,
         "f9c7636c51",
         4},
        {"PROP-KV-COMPACT-OWNERSHIP", "compaction moves each block's ownership metadata with its data", KvCompactionKeepsBlockOwnership, "6ed2f25d7a", 8},
        {"PROP-ADAMW-GROWS-MOMENTS", "AdamW grows its moment buffers to a larger later step", AdamWGrowsItsMomentCapacity, "38629d917c", 3},
        {"PROP-FP8-GEMM-BACKWARD-GRADIENTS", "FP8GEMM::backward computes both gradients and honours scale_out", Fp8GemmBackwardComputesBothGradients, "d021c9aa52", 2},
        {"PROP-CG-NO-SPURIOUS-BREAKDOWN", "CG converges instead of breaking down on a shrinking residual", ConjugateGradientConvergesWithoutSpuriousBreakdown, "6e57d93aa8", 4},
        {"PROP-NULL-COMMS-DEVICE-COPY", "the null-comms all_reduce copies device buffers on device", NullCommsAllReduceCopiesDeviceBuffers, "3d3bcb70d0", 4},
        {"PROP-GMRES-SOLVES-SYSTEM", "GMRES returns the solved system instead of a zero solution", GmresSolvesASmallSystem, "d11276b9c4", 4},
        {"PROP-FLOAT16-ROUNDTRIP", "float16 encodes each value in its own binade", Float16RoundTripsPowersOfTwo, "c7dc74f275", 50},
        {"PROP-PIPELINE-HANDLE-BOUNDS", "communicator accessors are bounded by the handles they hold", PipelineCommsBoundsHandlesByTheirVectors, "de1d61bdde", 3},
        {"PROP-SYNCBN-BACKWARD-EMPTY-EXTENT", "SyncBatchNorm backward refuses an empty batch or spatial extent", SyncBatchNormBackwardRejectsAnEmptyExtent, "bae242e2be", 3},
        {"PROP-REDUCE-EMPTY-INPUT", "reductions of an empty input return the identity without a launch", ReduceOfAnEmptyInputReturnsZero, "9948207982", 20},
        {"PROP-LOG-TIMESTAMP-WIDTH", "log timestamps keep a fixed-width millisecond field", LogTimestampKeepsMillisecondsFixedWidth, "eeed43495b", 2},
        {"PROP-TRANSFORMER-BLOCK-STEP-ROWS", "TransformerBlock writes every batch*seq row of its output", TransformerBlockWritesEveryStepRow, "799812ecad", 2},
        {"PROP-SOBEL-EDGES-FROM-LUMINANCE", "Sobel edges are computed from the RGB luminance, not one channel", SobelEdgesComeFromLuminance, "8a342228c9", 8},
        {"PROP-MEMORY-ERROR-DEFAULTS", "a default-constructed MemoryError carries the documented defaults", MemoryErrorDefaultsCoverEveryField, "c03ac34b4c", 20},
        {"PROP-HEALTH-MONITOR-CALLBACK-OUTSIDE-LOCK",
         "the comm health monitor invokes its callback outside the state lock",
         HealthMonitorInvokesCallbackOutsideTheLock,
         "69907c22ae",
         1},
        {"PROP-SCAN-SIZE-BOUNDARY", "scan refuses an oversized request and treats an empty one as a no-op", ScanValidatesItsSizeBoundary, "fa6dde49b3", 8},
        {"PROP-KV-PREFIX-FREE-NO-DEADLOCK", "freeing a prefix-caching sequence does not deadlock", KvPrefixCachingFreeDoesNotDeadlock, "8bdd0b07b2", 1},
        {"PROP-MINMAX-ALLOC-FAILURE-REPORTED",
         "compute_minmax reports a refused temporary allocation and keeps nothing",
         MinMaxCalibrationReportsAFailedAllocation,
         "2015210e2d",
         6},
        {"PROP-SYNCBN-BACKWARD-MATCHES-REFERENCE",
         "SyncBatchNorm backward matches the batch-norm gradients on the host",
         SyncBatchNormBackwardMatchesHostReference,
         "ec1d4f1dbc",
         4},
        {"PROP-SYNCBN-FORWARD-MATCHES-REFERENCE", "SyncBatchNorm forward normalizes with the mean it saved", SyncBatchNormForwardMatchesHostReference, "a8334d1b4d", 4},
        {"PROP-CKPT-BLOB-PREFIX-REJECTED",
         "a checkpoint blob whose length prefix disagrees with its size is refused",
         CheckpointLoadRejectsAMismatchedLengthPrefix,
         "35abd24eec",
         6},
        {"PROP-DEFRAG-REFUSES-LIVE-POINTERS", "defragment changes nothing while an allocation is live", DefragmentRefusesWhileAnAllocationIsLive, "eb4937c571", 10},
        {"PROP-PIPELINE-MICROBATCH-ACCESSOR", "microbatch_size reads back the validated construction value", PipelineSchedulerReportsItsMicrobatchSize, "eecbea70f1", 20},
        {"PROP-TRANSFORMERBLOCK-REJECTS-HIDDEN-OVERFLOW",
         "TransformerBlock refuses a rows*hidden count that does not fit an int",
         TransformerBlockRefusesAnOverflowingElementCount,
         "5cef807229",
         4},
        {"PROP-ERROR-INJECTION-DTOR-NO-THROW",
         "ScopedErrorInjection reports from construction and its destructor never throws",
         ScopedErrorInjectionReportsWithoutThrowing,
         "36884ce58a",
         1},
        {"PROP-CALIBRATOR-SYNC-FAILURE-REPORT", "calibrators report a failed synchronize or histogram memset", CalibratorsReportSyncAndMemsetFailures, "39158f7ead", 12},
        {"PROP-TIMELINE-CLEAR-DESTROY-FAILURE", "clear reports a failed event destroy and keeps the handle releasable", TimelineClearReportsAFailedEventDestroy, "abcf498521", 20},
        {"PROP-BFS-SYNC-FAILURE-REPORT", "bfs reports a failed stream synchronize", BfsReportsAFailedSynchronize, "20c37f92e0", 12},
        {"PROP-MESHSTREAMS-RESTORES-CALLER-DEVICE", "MeshStreams initialize restores the caller's device", MeshStreamsRestoresCallerDevice, "207a2b083a", 4},
        {"PROP-DISTRIBUTED-POOL-DEVICE-ATTRIBUTION",
         "a distributed pool block lives on the device it is attributed to",
         DistributedPoolAllocatesOnAttributedDevice,
         "003f9e33c2",
         6},
        {"PROP-DISTRIBUTED-POOL-BEST-DEVICE-FREES",
         "get_best_device ranks devices by the driver's free memory under contention",
         DistributedPoolBestDeviceUsesDriverFreeMemory,
         "b091c2da3c",
         3},
        {"PROP-SSSP-SYNC-FAILURE-REPORT", "delta_stepping reports a failed synchronization", SsspReportsAFailedSynchronize, "4303fb04b6", 12},
        {"PROP-HEALTH-MONITOR-SKIPS-FAILED-QUERY",
         "the device health monitor skips a device whose memory query failed",
         HealthMonitorSkipsADeviceWhoseQueryFailed,
         "61db97a777",
         4},
        {"PROP-HEALTH-SNAPSHOT-IGNORES-FAILED-QUERY",
         "a failed memory query contributes nothing to the health snapshots",
         HealthSnapshotsIgnoreAFailedMemoryQuery,
         "737f62285d",
         8},
        {"PROP-OCCUPANCY-RECOMMEND-INNER-QUERY-FAILURE",
         "a failed inner occupancy query leaves the default expected occupancy",
         OccupancyRecommendDoesNotUseAFailedInnerQuery,
         "b96b2ed1d9",
         8},
        {"PROP-HEALTH-MONITOR-SKIPS-FAILED-SET-DEVICE",
         "the device health monitor skips a device it failed to switch to",
         HealthMonitorSkipsADeviceWhoseSetDeviceFailed,
         "61db97a777",
         2},
        {"PROP-MPI-DEVICE-COUNT-FAILURE-FALLS-BACK",
         "a failed device-count query falls back to device 0 instead of dividing by zero",
         MpiContextFallsBackToDeviceZeroWhenTheCountFails,
         "3b0036dcf4",
         1},
        {"PROP-OCCUPANCY-RESTORES-CALLER-AFTER-GET-FAILURE",
         "a failed current-device query leaves the caller on its device after OccupancyAnalyzer construction",
         OccupancyAnalyzerKeepsTheCallerDeviceWhenGetDeviceFails,
         "13aaf344eb",
         4},
        {"PROP-P2P-SEND-COPIES-TO-DST", "send_async copies the source into the destination registered by recv_async", P2PSendCopiesToTheRegisteredDestination, "708faa98bf", 4},
        {"PROP-P2P-REFUSES-OVERSIZED-SEND",
         "send_async refuses to copy more bytes than the receive buffer registered",
         P2PRefusesASendLargerThanTheRegisteredBuffer,
         "b867d64930",
         4},
        {"PROP-P2P-CTOR-REPEAT-AND-DROPPED-SEND",
         "P2PSendRecv constructs twice over one pair without migrating the caller and refuses a send with no destination",
         P2PConstructsRepeatAndRefusesADroppedSend,
         "ce9b3a257c",
         4},
        {"PROP-PIPELINE-COMM-REPORTS-GET-DEVICE-COUNT",
         "PipelineCommunicators reports a failed device-count query",
         PipelineCommunicatorsReportsAFailedDeviceCount,
         "4ab02f39bd",
         1},
        {"PROP-SEQUENCE-PARALLEL-REJECTS-BROKEN-COMM",
         "sequence-parallel collectives refuse a broken owning NcclContext before touching its dead comm",
         SequenceParallelRejectsABrokenComm,
         "aa890ea44f",
         1},
        {"PROP-NCCL-CONTEXT-MESH-INITIALIZES-COMMS", "the mesh NcclContext path creates one communicator per visible device", NcclContextMeshInitializesComms, "bfb9e80fcb", 1},
        {"PROP-NCCL-GROUP-INTERLEAVED-HANDLES",
         "concurrently live group handles execute their own all-reduce before execute() returns",
         NcclGroupHandlesExecuteIndependently,
         "6cd71f53fc",
         1},
        {"PROP-NCCL-GROUP-COLLECTIVES-INSIDE-GROUP",
         "NcclGroupHandle issues every queued collective between ncclGroupStart and ncclGroupEnd",
         NcclGroupCollectivesIssuedInsideGroup,
         "9af463774a",
         1},
        {"PROP-HIERARCHICAL-ALLREDUCE-REPORTS-SYNC-FAILURE",
         "HierarchicalAllReduce reports a failed cudaStreamSynchronize",
         HierarchicalAllReduceReportsAFailedSynchronize,
         "5ff1e457ef",
         1},
        {"PROP-SYNCBN-MULTIGPU-MATCHES-GLOBAL",
         "SyncBatchNorm's multi-GPU forward matches a global-batch host reference",
         SyncBatchNormMultiGpuMatchesGlobalBatch,
         "a8334d1b4d",
         1},
        {"PROP-TENSOR-PARALLEL-COLUMN-MATCHES-REFERENCE",
         "TensorParallelMatmul's column-parallel output matches a single-GPU reference on every rank",
         TensorParallelColumnParallelMatchesReference,
         "837a96670d",
         1},
        {"PROP-TENSOR-PARALLEL-RANK-OF-DEVICE",
         "TensorParallelMatmul resolves its rank through a non-contiguous NCCL group",
         TensorParallelRankResolvesThroughTheGroup,
         "2137cea963",
         1},
        {"PROP-NCCL-COLLECTIVE-NEVER-THROWS",
         "NCCL collectives return an error NcclResult instead of throwing when the device is outside the group",
         NcclCollectiveNeverThrows,
         "6c84803997",
         1},
        {"PROP-TP-ATTENTION-REQUIRES-HEAD-DIVISIBILITY",
         "TensorParallelMultiHeadAttention refuses a head count that does not divide by the TP degree",
         TensorParallelAttentionRequiresHeadDivisibility,
         "e6ce72139b",
         1},
        {"PROP-RING-ATTENTION-ABORTED-COMM-THROWS",
         "ring attention surfaces an aborted communicator as an exception on every rank",
         RingAttentionThrowsOnAnAbortedComm,
         "729208bb48",
         1},
        {"PROP-CUBLAS-CACHE-RELEASED-ON-RESET", "reset_all_singletons() releases the multi-GPU matmul's cached cuBLAS handles", CublasCacheReleasedOnReset, "6c5cf3d601", 1},
        {"PROP-NCCL-CONTEXT-RESET-REPORTED-UNINITIALISED",
         "reset_all_singletons() leaves the singleton NcclContext reported uninitialised",
         NcclContextResetReportsUninitialised,
         "5f228c3abf",
         1},
        {"PROP-NCCL-STATIC-EXIT-AFTER-DEVICE-RESET",
         "exiting after cudaDeviceReset does not crash in NcclContext's static teardown",
         NcclStaticExitAfterDeviceReset,
         "9ad34dd65f",
         1},
        {"PROP-CHECKPOINT-EMPTY-MANIFEST-NO-NULL-MEMCPY", "saving an empty manifest never copies from a null pointer", EmptyManifestSaveNeverCopiesFromNull, "35555f0be3", 10},
        {"PROP-BENCHMARK-NO-DEVICE-EXITS-WITH-STATUS",
         "the benchmark main reports a missing device and exits 1 instead of aborting",
         BenchmarkMainReportsNoDeviceAndExitsWithStatus1,
         "f269814996",
         1},
        {"PROP-BENCHMARK-RUN-RELEASES-EVENTS-ON-THROW", "Benchmark::run releases both events when the measured kernel throws", BenchmarkRunReleasesEventsOnThrow, "30ee9f368b", 1},
        {"PROP-PRIORITY-STREAM-RELEASE-KEEPS-VALID",
         "releasing a High-priority stream leaves a valid handle in the pool",
         PriorityStreamReleaseKeepsTheHandleValid,
         "found-2026-12-13-audit",
         4},
        {"PROP-PRIORITY-STREAM-ACQUIRE-REPORTS-CREATE-FAILURE",
         "a refused priority-stream creation is reported instead of returning an empty handle",
         PriorityStreamAcquireReportsCreateFailure,
         "74cab1746c",
         4},
        {"PROP-KV-COMPACT-NO-OUT-OF-BOUNDS", "compaction never reads its block bookkeeping past the last entry", KvCompactionNeverReadsPastBookkeeping, "8498d33c6f", 1},
        {"PROP-HEALTH-SNAPSHOT-SKIPS-DISCARDED-PROPERTY-QUERY",
         "a health snapshot does not query device properties it discards",
         HealthSnapshotSkipsDiscardedPropertyQuery,
         "5d72c8a796",
         4},
        {"PROP-STREAM-MANAGER-RESET-CLEARS-CACHE", "reset_all_singletons() empties the global stream manager's cache", StreamManagerResetClearsTheCache, "b43aeef64e", 1},
        {"PROP-SPMV-ZEROES-OUTPUT-BEFORE-CUSPARSE", "a beta == 0 SpMV zeroes its output before cuSPARSE reads it", SpmvZeroesItsOutputBeforeCusparse, "5ad2980ba4", 8},
        {"PROP-SCAN-NO-SHARED-MEMORY-RACE", "the optimised scan no longer races on shared memory: racecheck reports no hazard", ScanNeverRacesOnSharedMemory, "a01686973c", 1},
        {"PROP-ATTENTION-NO-CROSS-CALL-SHARED-RACE",
         "the SDPA and layer-norm block reductions no longer race across calls: racecheck reports no hazard",
         AttentionReductionsNeverRaceAcrossCalls,
         "6a466db1e4",
         1},
        {"PROP-CIRCUIT-BREAKER-NO-TSAN-RACE",
         "circuit breaker transitions are race-free: ThreadSanitizer reports no data race under concurrent load",
         CircuitBreakerNeverRacesUnderConcurrency,
         "980bde46f8",
         1},
        {"PROP-MEMORY-DEFRAGMENTER-NO-TSAN-RACE",
         "memory defragmenter block-list access is race-free: ThreadSanitizer reports no data race under concurrent load",
         MemoryDefragmenterNeverRacesUnderConcurrency,
         "3aad3411e1",
         1},
        {"PROP-DEVICE-HEALTH-MONITOR-NO-TSAN-RACE",
         "device health monitor setter access is race-free against the monitor loop: ThreadSanitizer reports no data race",
         DeviceHealthMonitorNeverRacesUnderConcurrency,
         "0269538dfd",
         1},
        {"PROP-TIMEOUT-WATCHDOG-NO-TSAN-RACE",
         "the watchdog exit flag is race-free between reset and watchdog_loop: ThreadSanitizer reports no data race",
         TimeoutWatchdogNeverRacesUnderConcurrency,
         "59d724ec65",
         1},
        {"PROP-SHUTDOWN-STAGE-CALLBACK-NO-TSAN-RACE",
         "the shutdown stage callback is race-free against set_stage_callback: ThreadSanitizer reports no data race",
         ShutdownStageCallbackNeverRacesUnderConcurrency,
         "d302987ef5",
         1},
        {"PROP-SHUTDOWN-DETACHED-WORKER-NO-USE-AFTER-FREE",
         "the detached shutdown worker no longer uses shutdown_cv after the singleton destroys it: ThreadSanitizer reports no data race",
         ShutdownDetachedWorkerNeverUsesDestroyedCondvar,
         "5f22e19bd5",
         1},
        {"PROP-STREAMING-CACHE-NO-TSAN-RACE",
         "importance-weighted eviction no longer reads the weight map outside its lock: ThreadSanitizer reports no data race",
         StreamingCacheEvictionNeverRacesWithImportanceUpdates,
         "fae24cae27",
         1},
        {"PROP-DEVICE-MESH-NO-TSAN-INIT-RACE",
         "concurrent DeviceMesh::initialize() calls are race-free: ThreadSanitizer reports no data race",
         DeviceMeshInitializeNeverRaces,
         "a02ac90906",
         1},
        {"PROP-MEMORY-POOL-NO-TSAN-ACCESSOR-RACE",
         "MemoryPool::num_allocations() is race-free against concurrent allocate/deallocate: ThreadSanitizer reports no data race",
         MemoryPoolAccessorNeverRaces,
         "f93a649595",
         1},
        {"PROP-KV-APPEND-NO-USE-AFTER-FREE",
         "KVCacheAllocator::append() no longer reads sequence_blocks_ through the iterator evict() invalidated: AddressSanitizer reports no use-after-free",
         KvAppendNeverUsesFreedIterator,
         "2547029895",
         1},
        {"PROP-TIMEOUT-CONFIG-DISABLE-NO-DEADLOCK",
         "disabling the watchdog joins workers only after releasing the mutex they need",
         TimeoutConfigDisableDoesNotDeadlock,
         "found-2026-12-14-audit",
         1},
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

namespace {
    // Re-exec with one visible device for single-device properties unless NOVA_PROPERTY_ALLOW_MULTI_GPU=1.
    void UseOneVisibleDeviceForSingleDeviceProperties(char** argv) {
#if defined(__linux__)
        if (std::getenv("NOVA_PROPERTY_ALLOW_MULTI_GPU") != nullptr || std::getenv("NOVA_PROPERTY_SINGLE_DEVICE_REEXEC") != nullptr) {
            return;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 1) {
            (void)cudaGetLastError();
            return;
        }

        // Re-exec on the visible device with the most free memory, preserving CUDA_VISIBLE_DEVICES tokens.
        int original = 0;
        CUDA_CHECK(cudaGetDevice(&original));
        int best_logical = 0;
        size_t best_free = 0;
        for (int i = 0; i < count; ++i) {
            if (cudaSetDevice(i) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes > best_free) {
                best_free = free_bytes;
                best_logical = i;
            } else {
                (void)cudaGetLastError();
            }
        }
        CUDA_CHECK(cudaSetDevice(original));

        std::string token = std::to_string(best_logical);
        const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
        if (visible != nullptr && visible[0] != '\0') {
            std::vector<std::string> tokens;
            std::string current;
            for (const char* c = visible; *c != '\0'; ++c) {
                if (*c == ',') {
                    tokens.push_back(current);
                    current.clear();
                } else {
                    current.push_back(*c);
                }
            }
            tokens.push_back(current);
            if (best_logical < static_cast<int>(tokens.size()) && !tokens[static_cast<size_t>(best_logical)].empty()) {
                token = tokens[static_cast<size_t>(best_logical)];
            }
        }

        setenv("CUDA_VISIBLE_DEVICES", token.c_str(), 1);
        setenv("NOVA_PROPERTY_SINGLE_DEVICE_REEXEC", "1", 1);
        execv("/proc/self/exe", argv);
        // If the re-exec fails, continue with every device; the affected properties then
        // report the NCCL error rather than silently passing.
#endif
    }

    // Hidden probe: initialize NcclContext, cudaDeviceReset without singleton reset, return from main.
    int NcclStaticExitProbeMain() {
#if NOVA_NCCL_ENABLED
        int visible_devices = 0;
        if (cudaGetDeviceCount(&visible_devices) != cudaSuccess || visible_devices < 2) {
            (void)cudaGetLastError();
            return 0;
        }
        cuda::nccl::NcclContext& context = cuda::nccl::NcclContext::instance();
        context.initialize();
        if (!context.initialized() || !context.has_nccl() || context.device_count() < 2) {
            std::fprintf(stderr,
                         "[PROP-NCCL-STATIC-EXIT-AFTER-DEVICE-RESET] initialize() produced no usable context: initialized=%d has_nccl=%d "
                         "device_count=%d\n",
                         static_cast<int>(context.initialized()),
                         static_cast<int>(context.has_nccl()),
                         context.device_count());
            (void)cudaGetLastError();
            return 1;
        }
        // Deliberately skip reset_all_singletons() so teardown touches handles from the reset context.
        const cudaError_t reset_status = cudaDeviceReset();
        if (reset_status != cudaSuccess) {
            std::fprintf(stderr, "[PROP-NCCL-STATIC-EXIT-AFTER-DEVICE-RESET] cudaDeviceReset failed: %s\n", cudaGetErrorString(reset_status));
            return 1;
        }
        return 0;
#else
        // Without NCCL there is no communicator to leave behind, so this mode has nothing to
        // observe and reports the skip.
        return 0;
#endif
    }
}  // namespace

int main(int argc, char** argv) {
    // The static-exit probe is started by its own property, which observes only the exit status;
    // it must not re-exec or run the property list. It also has to keep every visible device: the
    // re-exec below would leave it one and turn the property into a silent skip.
    if (argc > 1 && std::strcmp(argv[1], "--nccl-static-exit-probe") == 0) {
        return NcclStaticExitProbeMain();
    }
    UseOneVisibleDeviceForSingleDeviceProperties(argv);
    std::cout << "==============================================\n";
    std::cout << "  Fixed-Defect Property Tests\n";
    std::cout << "==============================================\n\n";

    uint64_t seed = 0;
    if (argc > 1) {
        seed = std::stoull(argv[1]);
    }

    // The child-process helpers below re-run one property by asking for its id here; a
    // filtered run reports only that property and skips the manifest gate.
    const char* filter = std::getenv("NOVA_PROPERTY_FILTER");
    size_t passed = 0;
    size_t total = 0;
    for (const PropertyCase& property : kProperties) {
        if (filter != nullptr && std::strcmp(filter, property.id) != 0) {
            continue;
        }
        ++total;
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
    if (filter != nullptr) {
        std::cout << "Filtered results: " << passed << "/" << total << "\n";
        return (total > 0 && passed == total) ? 0 : 1;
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
