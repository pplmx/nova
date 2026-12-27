#include <cuda/utility/json_escape.h>
#include "cuda/tools/bank_conflict_analyzer.h"
#include "cuda/tools/timeline_visualizer.h"
#include "cuda/performance/device_info.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <array>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace cuda::tools {

    BankConflictResult analyze_bank_conflicts(const void* shared_mem_ptr, size_t data_size, const BankConflictConfig& config) {
        BankConflictResult result;

        int num_banks = 32;
        int bank_width = 4;

        int elements_per_bank = static_cast<int>(data_size / bank_width) / num_banks;
        int stride = config.num_threads > 0 ? config.num_threads : config.block_size;

        if (stride > 1 && elements_per_bank > 0) {
            result.potential_conflicts = std::gcd(stride, num_banks);
        }

        result.suggested_padding = bank_width;

        if (config.check_padding) {
            int optimal_stride = 1;
            for (int s = 1; s <= 16; ++s) {
                if (elements_per_bank % s != 0) {
                    optimal_stride = s;
                    break;
                }
            }
            if (optimal_stride > 1) {
                result.suggested_padding = optimal_stride * bank_width;
            }
        }

        std::ostringstream oss;
        oss << "Bank conflict analysis:\n";
        oss << "  Data size: " << data_size << " bytes\n";
        oss << "  Stride: " << stride << "\n";
        oss << "  Potential conflicts: " << result.potential_conflicts << "\n";
        oss << "  Suggested padding: " << result.suggested_padding << " bytes\n";
        result.analysis = oss.str();

        return result;
    }

    int detect_bank_conflicts(const void* shared_mem_ptr, int num_elements, int stride) {
        (void)shared_mem_ptr;
        // Stride <= 0 would loop forever or walk backwards out of bounds.
        if (stride <= 0) {
            throw std::invalid_argument("detect_bank_conflicts: stride must be positive");
        }
        if (num_elements <= 0) {
            return 0;
        }

        constexpr int num_banks = 32;
        int conflicts = 0;

        // Each warp's lanes access element (lane * stride); a bank conflict is a lane
        // serialized behind another lane in the same bank. Sum the extra transactions.
        for (int base = 0; base < num_elements; base += num_banks) {
            const int lanes = std::min(num_banks, num_elements - base);
            std::array<bool, num_banks> used {};
            int distinct_banks = 0;
            for (int lane = 0; lane < lanes; ++lane) {
                const long long element = static_cast<long long>(base + lane) * static_cast<long long>(stride);
                const int bank = static_cast<int>((element % num_banks + num_banks) % num_banks);
                if (!used[static_cast<size_t>(bank)]) {
                    used[static_cast<size_t>(bank)] = true;
                    ++distinct_banks;
                }
            }
            conflicts += lanes - distinct_banks;
        }

        return conflicts;
    }

    SharedMemoryAnalyzer& SharedMemoryAnalyzer::instance() {
        static SharedMemoryAnalyzer analyzer;
        return analyzer;
    }

    void SharedMemoryAnalyzer::set_config(const BankConflictConfig& config) {
        config_ = config;
    }

    BankConflictConfig SharedMemoryAnalyzer::get_config() const {
        return config_;
    }

    BankConflictResult SharedMemoryAnalyzer::analyze(const void* ptr, size_t size) {
        return analyze_bank_conflicts(ptr, size, config_);
    }

    int SharedMemoryAnalyzer::suggest_padding(int data_type_size, int num_elements) {
        // When hints are disabled, suggest no padding.
        if (!padding_hints_enabled_) {
            return 0;
        }
        if (data_type_size <= 0 || num_elements <= 0) {
            throw std::invalid_argument("SharedMemoryAnalyzer::suggest_padding: data_type_size and num_elements must be positive");
        }

        constexpr int num_banks = 32;
        constexpr int bank_width = 4;
        // Choose the smallest element padding so the row byte stride is bank-aligned
        // and its stride in banks is coprime to the bank count. Using 64-bit
        // arithmetic avoids overflow for large element counts.
        for (int padding_elements = 0; padding_elements <= num_banks * bank_width; ++padding_elements) {
            const long long row_bytes = (static_cast<long long>(num_elements) + padding_elements) * static_cast<long long>(data_type_size);
            if (row_bytes % bank_width != 0) {
                continue;
            }
            const long long stride_banks = row_bytes / bank_width;
            if (std::gcd(stride_banks, static_cast<long long>(num_banks)) != 1) {
                continue;
            }
            const long long padding_bytes = static_cast<long long>(padding_elements) * static_cast<long long>(data_type_size);
            if (padding_bytes > std::numeric_limits<int>::max()) {
                return 0;
            }
            return static_cast<int>(padding_bytes);
        }
        return 0;
    }

    void SharedMemoryAnalyzer::enable_padding_hints(bool enable) {
        padding_hints_enabled_ = enable;
    }

    TimelineVisualizer& TimelineVisualizer::instance() {
        static TimelineVisualizer visualizer;
        return visualizer;
    }

    void TimelineVisualizer::begin_event(const std::string& name) {
        if (!enabled_) {
            return;
        }

        // Replace an active timer with the same name without leaking its old events.
        const auto old_start_it = start_events_.find(name);
        const auto old_end_it = end_events_.find(name);
        cudaEvent_t old_start = old_start_it != start_events_.end() ? old_start_it->second : nullptr;
        cudaEvent_t old_end = old_end_it != end_events_.end() ? old_end_it->second : nullptr;
        if (old_start_it != start_events_.end()) {
            start_events_.erase(old_start_it);
        }
        if (old_end_it != end_events_.end()) {
            end_events_.erase(old_end_it);
        }
        cpu_starts_.erase(name);
        if (old_start != nullptr) {
            (void)cudaEventDestroy(old_start);
        }
        if (old_end != nullptr) {
            (void)cudaEventDestroy(old_end);
        }

        // Hand each event to the map only after every insertion succeeds, so a throw
        // cannot leak the new events or leave partial ownership.
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        struct PendingEvent {
            cudaEvent_t& event;
            bool handed_off = false;
            ~PendingEvent() noexcept {
                if (!handed_off && event != nullptr) {
                    (void)cudaEventDestroy(event);
                }
            }
        } pending_start {start};
        struct PendingEventEnd {
            cudaEvent_t& event;
            bool handed_off = false;
            ~PendingEventEnd() noexcept {
                if (!handed_off && event != nullptr) {
                    (void)cudaEventDestroy(event);
                }
            }
        } pending_end {end};

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&end));
        CUDA_CHECK(cudaEventRecord(start));

        const auto start_time = std::chrono::steady_clock::now();
        try {
            start_events_.emplace(name, start);
            end_events_.emplace(name, end);
            cpu_starts_.emplace(name, start_time);
        } catch (...) {
            start_events_.erase(name);
            end_events_.erase(name);
            cpu_starts_.erase(name);
            throw;
        }
        pending_start.handed_off = true;
        pending_end.handed_off = true;

        if (base_timestamp_ == 0) {
            base_timestamp_ = std::chrono::duration_cast<std::chrono::microseconds>(start_time.time_since_epoch()).count();
        }
    }

    void TimelineVisualizer::end_event(const std::string& name) {
        if (!enabled_) {
            return;
        }

        auto it = start_events_.find(name);
        if (it == start_events_.end()) {
            return;
        }
        const auto end_it = end_events_.find(name);
        const auto cpu_it = cpu_starts_.find(name);

        // Remove both handles from the maps first; the guard below now owns and destroys them.
        const cudaEvent_t start = it->second;
        const cudaEvent_t end = end_it != end_events_.end() ? end_it->second : nullptr;
        const auto cpu_start = cpu_it != cpu_starts_.end() ? cpu_it->second : std::chrono::steady_clock::now();
        start_events_.erase(it);
        if (end_it != end_events_.end()) {
            end_events_.erase(end_it);
        }
        if (cpu_it != cpu_starts_.end()) {
            cpu_starts_.erase(cpu_it);
        }

        struct EventPairGuard {
            cudaEvent_t start;
            cudaEvent_t end;
            ~EventPairGuard() noexcept {
                if (start != nullptr) {
                    (void)cudaEventDestroy(start);
                }
                if (end != nullptr) {
                    (void)cudaEventDestroy(end);
                }
            }
        } guard {start, end};

        // begin_event() always inserts both handles; missing end means inconsistent state.
        if (end == nullptr) {
            throw std::runtime_error("TimelineVisualizer::end_event: no end event is held for \"" + name + "\"");
        }

        CUDA_CHECK(cudaEventRecord(end));
        CUDA_CHECK(cudaEventSynchronize(end));

        float duration;
        CUDA_CHECK(cudaEventElapsedTime(&duration, start, end));

        KernelEvent event;
        event.name = name;
        event.cpu_start = cpu_start;
        event.cpu_end = std::chrono::steady_clock::now();
        event.gpu_duration_ms = duration;

        events_.push_back(event);
    }

    void TimelineVisualizer::record_kernel(const std::string& name, float duration_ms) {
        if (!enabled_) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        KernelEvent event;
        event.name = name;
        event.gpu_duration_ms = duration_ms;
        event.cpu_start = now;
        events_.push_back(event);
        if (base_timestamp_ == 0) {
            base_timestamp_ = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
        }
    }

    void TimelineVisualizer::record_memory_op(const std::string& name, size_t bytes, float duration_ms) {
        if (!enabled_) {
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        KernelEvent event;
        event.name = name;
        event.bytes_transferred = bytes;
        event.gpu_duration_ms = duration_ms;
        event.bandwidth_gbps = bytes > 0 && duration_ms > 0 ? (bytes / (1e9)) / (duration_ms / 1e3) : 0.0f;
        event.cpu_start = now;
        events_.push_back(event);
        if (base_timestamp_ == 0) {
            base_timestamp_ = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
        }
    }

    std::vector<TimelineVisualizer::TraceEvent> TimelineVisualizer::get_trace_events() const {
        std::vector<TraceEvent> traces;

        long long base_ts = base_timestamp_;
        if (base_ts == 0 && !events_.empty()) {
            base_ts = std::chrono::duration_cast<std::chrono::microseconds>(events_.front().cpu_start.time_since_epoch()).count();
        }
        if (base_ts == 0) {
            base_ts = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        for (const auto& event : events_) {
            // Use aggregate initialization: gcc -O3 otherwise warns about uninitialized padding.
            long long start_us = std::chrono::duration_cast<std::chrono::microseconds>(event.cpu_start.time_since_epoch()).count();
            const TraceEvent trace {
                event.name, event.bytes_transferred > 0 ? "memory" : "kernel", "X", 1, 0, start_us - base_ts, static_cast<long long>(event.gpu_duration_ms * 1000)};

            traces.push_back(trace);
        }

        return traces;
    }

    void TimelineVisualizer::export_chrome_trace(const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            return;
        }

        file << "[\n";

        auto traces = get_trace_events();
        for (size_t i = 0; i < traces.size(); ++i) {
            const auto& t = traces[i];
            file << "  {\n";
            file << "    \"name\": \"" << utility::escape_json_string(t.name) << "\",\n";
            file << "    \"cat\": \"" << utility::escape_json_string(t.cat) << "\",\n";
            file << "    \"ph\": \"" << utility::escape_json_string(t.ph) << "\",\n";
            file << "    \"pid\": " << t.pid << ",\n";
            file << "    \"tid\": " << t.tid << ",\n";
            file << "    \"ts\": " << t.ts << ",\n";
            file << "    \"dur\": " << t.dur << "\n";
            file << "  }";
            if (i < traces.size() - 1) {
                file << ",";
            }
            file << "\n";
        }

        file << "]\n";
    }

    void TimelineVisualizer::export_json(const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            return;
        }

        file << "{\n";
        file << "  \"events\": [\n";

        auto traces = get_trace_events();
        for (size_t i = 0; i < traces.size(); ++i) {
            const auto& t = traces[i];
            file << "    {\n";
            file << "      \"name\": \"" << utility::escape_json_string(t.name) << "\",\n";
            file << "      \"duration_ms\": " << std::fixed << std::setprecision(3) << (t.dur / 1000.0) << "\n";
            file << "    }";
            if (i < traces.size() - 1) {
                file << ",";
            }
            file << "\n";
        }

        file << "  ]\n";
        file << "}\n";
    }

    void TimelineVisualizer::clear() {
        cudaError_t first_error = cudaSuccess;
        const auto drain = [&](auto& events) {
            for (auto it = events.begin(); it != events.end();) {
                const cudaError_t err = cudaEventDestroy(it->second);
                if (err == cudaSuccess) {
                    it = events.erase(it);
                } else {
                    if (first_error == cudaSuccess) {
                        first_error = err;
                    }
                    ++it;
                }
            }
        };

        drain(start_events_);
        drain(end_events_);

        if (first_error != cudaSuccess) {
            // Failed handles stay in their maps so a later clear() can retry them; the
            // handles that were destroyed have already been erased.
            throw ::cuda::device::CudaException(first_error, __FILE__, __LINE__);
        }

        cpu_starts_.clear();
        events_.clear();
        base_timestamp_ = 0;
    }

    void TimelineVisualizer::enable() {
        enabled_ = true;
    }

    BandwidthAnalyzer& BandwidthAnalyzer::instance() {
        static BandwidthAnalyzer analyzer;
        return analyzer;
    }

    void BandwidthAnalyzer::record_operation(const std::string& name, size_t bytes, float duration_ms) {
        BandwidthStats* stats = nullptr;

        for (auto& s : stats_) {
            if (s.name == name) {
                stats = &s;
                break;
            }
        }

        if (!stats) {
            BandwidthStats new_stats;
            new_stats.name = name;
            stats_.push_back(new_stats);
            stats = &stats_.back();
        }

        stats->total_bytes += bytes;
        stats->total_duration_ms += duration_ms;
        stats->operation_count++;

        if (stats->total_duration_ms > 0) {
            stats->bandwidth_gbps = (stats->total_bytes / (1e9)) / (stats->total_duration_ms / 1e3);
        }
    }

    std::vector<BandwidthAnalyzer::BandwidthStats> BandwidthAnalyzer::get_stats() const {
        return stats_;
    }

    void BandwidthAnalyzer::export_report(const std::string& filepath) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            return;
        }

        file << "# Memory Bandwidth Report\n\n";
        file << "| Operation | Bytes | Duration (ms) | Bandwidth (GB/s) | Count |\n";
        file << "|-----------|-------|--------------|------------------|-------|\n";

        for (const auto& s : stats_) {
            file << "| " << s.name << " | " << s.total_bytes << " | " << std::fixed << std::setprecision(3) << s.total_duration_ms << " | " << s.bandwidth_gbps << " | "
                 << s.operation_count << " |\n";
        }
    }

    void BandwidthAnalyzer::clear() {
        stats_.clear();
    }

    float BandwidthAnalyzer::get_device_bandwidth_gbps(int device_id) {
        return cuda::performance::get_memory_bandwidth_gbps(device_id);
    }

    float BandwidthAnalyzer::get_theoretical_bandwidth_gbps(int device_id) {
        return get_device_bandwidth_gbps(device_id);
    }

    float BandwidthAnalyzer::get_utilization_percentage(int device_id) {
        float theoretical = get_theoretical_bandwidth_gbps(device_id);
        if (theoretical <= 0) {
            return 0;
        }

        float max_observed = 0;
        for (const auto& s : stats_) {
            max_observed = std::max(max_observed, s.bandwidth_gbps);
        }

        return (max_observed / theoretical) * 100.0f;
    }

}  // namespace cuda::tools
