#include "cuda/tools/bank_conflict_analyzer.h"
#include "cuda/tools/timeline_visualizer.h"
#include "cuda/performance/device_info.h"
#include "cuda/device/error.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace cuda::tools {

    namespace {

        /// Escape a string so it can be written between the quotes of a JSON value.
        ///
        /// Both exporters below wrote event names straight into the document. A name holding a
        /// quote ended the value early, a backslash started an escape sequence JSON never asked
        /// for, and a newline split the object across lines -- the file then does not parse, and
        /// neither writer reported anything because both return void. Measured with the name
        /// `quote"inside\and<newline>newline`: the exporter emitted the three raw and the result
        /// is not JSON. The sibling exporter in src/observability/timeline.cpp escapes every
        /// string it writes; this mirrors that escaping rather than inventing a second one.
        std::string escape_json_string(const std::string& s) {
            std::string result;
            result.reserve(s.size());
            for (const char c : s) {
                switch (c) {
                    case '"':
                        result += "\\\"";
                        break;
                    case '\\':
                        result += "\\\\";
                        break;
                    case '\b':
                        result += "\\b";
                        break;
                    case '\f':
                        result += "\\f";
                        break;
                    case '\n':
                        result += "\\n";
                        break;
                    case '\r':
                        result += "\\r";
                        break;
                    case '\t':
                        result += "\\t";
                        break;
                    default:
                        if (c >= '\x00' && c <= '\x1f') {
                            std::ostringstream oss;
                            oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                            result += oss.str();
                        } else {
                            result += c;
                        }
                }
            }
            return result;
        }

    }  // namespace

    BankConflictResult analyze_bank_conflicts(const void* shared_mem_ptr, size_t data_size, const BankConflictConfig& config) {
        BankConflictResult result;

        int num_banks = 32;
        int bank_width = 4;

        int elements_per_bank = static_cast<int>(data_size / bank_width) / num_banks;
        int stride = config.num_threads > 0 ? config.num_threads : config.block_size;

        if (stride > 1 && elements_per_bank > 0) {
            result.potential_conflicts = (elements_per_bank / stride) * stride;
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
        // The outer loop advances by `stride`, so a stride of 0 never advances: measured, this
        // hung indefinitely (no return within 3 seconds, killed at exit 124) and a negative
        // stride walks backwards off the start of the array. Both are caller errors the
        // signature cannot prevent, so report them instead of looping or reading out of bounds.
        if (stride <= 0) {
            throw std::invalid_argument("detect_bank_conflicts: stride must be positive");
        }
        if (num_elements <= 0) {
            return 0;
        }

        int num_banks = 32;
        int bank_width = 4;

        int conflicts = 0;
        for (int i = 0; i < num_elements; i += stride) {
            int bank_idx = (i * bank_width) % (num_banks * bank_width) / bank_width;
            for (int j = i + 1; j < num_elements && j < i + stride; ++j) {
                int other_bank = (j * bank_width) % (num_banks * bank_width) / bank_width;
                if (bank_idx == other_bank) {
                    conflicts++;
                }
            }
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
        // The switch actually gates the suggestion. enable_padding_hints() used to store
        // the flag and nothing read it, so a caller who turned hints off still got a
        // padding figure back and had no way to tell the setting had not taken.
        if (!padding_hints_enabled_) {
            return 0;
        }

        int num_banks = 32;
        int stride = num_banks;
        int padding = 0;

        while ((num_elements * data_type_size) % (num_banks * stride) == 0 && stride < 1024) {
            stride *= 2;
        }

        if (stride > num_banks) {
            padding = stride - num_banks;
        }

        return padding * data_type_size;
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

        // Both creates, the record, and the three map inserts below can fail, and end_event() is the
        // only place that destroys anything -- so a throw before the map entries are all in place used
        // to leak whatever had been taken. The events were also uninitialised, so no cleanup could
        // have told which existed.
        //
        // Ordering matters: each event is transferred to the guard's counterpart right before the map
        // insert that makes end_event() responsible for it. That way a throw can never leave the maps
        // holding a handle this guard also destroys.
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        struct PendingStart {
            cudaEvent_t& event;
            bool handed_off = false;
            ~PendingStart() noexcept {
                if (!handed_off && event != nullptr) {
                    (void)cudaEventDestroy(event);
                }
            }
        } pending_start {start};
        struct PendingEnd {
            cudaEvent_t& event;
            bool handed_off = false;
            ~PendingEnd() noexcept {
                if (!handed_off && event != nullptr) {
                    (void)cudaEventDestroy(event);
                }
            }
        } pending_end {end};

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&end));
        CUDA_CHECK(cudaEventRecord(start));

        start_events_[name] = start;
        pending_start.handed_off = true;
        end_events_[name] = end;
        pending_end.handed_off = true;
        cpu_starts_[name] = std::chrono::steady_clock::now();

        if (base_timestamp_ == 0) {
            base_timestamp_ = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

        // Take both handles out of the maps before anything that can throw. From here this
        // function owns them, and the guard below is what releases them.
        //
        // They used to be copied into the KernelEvent appended to events_ and erased from
        // the maps, and nothing ever destroyed them: begin_event() creates two events per
        // pair and this was the only place that could have released them. Every completed
        // pair therefore leaked both for the life of the process, and clear() -- which
        // destroys what the two maps still hold -- could not recover them, because they
        // were no longer in either map. Measured: one begin/end pair left two live events,
        // and clearing afterwards still left two.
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

        // A pair with no end handle cannot be closed. begin_event() always inserts both, so
        // this only happens if a caller removed one behind our back; say so rather than
        // recording a duration measured against a null event.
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

        KernelEvent event;
        event.name = name;
        event.gpu_duration_ms = duration_ms;
        event.cpu_start = std::chrono::steady_clock::now();
        events_.push_back(event);
    }

    void TimelineVisualizer::record_memory_op(const std::string& name, size_t bytes, float duration_ms) {
        if (!enabled_) {
            return;
        }

        KernelEvent event;
        event.name = name;
        event.bytes_transferred = bytes;
        event.gpu_duration_ms = duration_ms;
        event.bandwidth_gbps = bytes > 0 && duration_ms > 0 ? (bytes / (1e9)) / (duration_ms / 1e3) : 0.0f;
        event.cpu_start = std::chrono::steady_clock::now();
        events_.push_back(event);
    }

    std::vector<TimelineVisualizer::TraceEvent> TimelineVisualizer::get_trace_events() const {
        std::vector<TraceEvent> traces;

        long long base_ts = base_timestamp_;
        if (base_ts == 0) {
            base_ts = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        for (const auto& event : events_) {
            TraceEvent trace;
            trace.name = event.name;
            trace.cat = event.bytes_transferred > 0 ? "memory" : "kernel";
            trace.ph = "X";
            trace.pid = 1;
            trace.tid = 0;

            long long start_us = std::chrono::duration_cast<std::chrono::microseconds>(event.cpu_start.time_since_epoch()).count();
            trace.ts = start_us - base_ts;
            trace.dur = static_cast<long long>(event.gpu_duration_ms * 1000);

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
            file << "    \"name\": \"" << escape_json_string(t.name) << "\",\n";
            file << "    \"cat\": \"" << escape_json_string(t.cat) << "\",\n";
            file << "    \"ph\": \"" << escape_json_string(t.ph) << "\",\n";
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
            file << "      \"name\": \"" << escape_json_string(t.name) << "\",\n";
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
        for (auto& [name, event] : start_events_) {
            CUDA_CHECK(cudaEventDestroy(event));
        }
        for (auto& [name, event] : end_events_) {
            CUDA_CHECK(cudaEventDestroy(event));
        }
        start_events_.clear();
        end_events_.clear();
        cpu_starts_.clear();
        events_.clear();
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
