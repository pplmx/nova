#include <cuda/utility/json_escape.h>
#include "cuda/observability/timeline.h"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace cuda::observability {

    namespace {

        struct OpenEvent {
            size_t index;
            uint64_t generation;
        };

        /// Open begin_event() records per thread, so concurrent threads cannot pop each
        /// other's events. Each entry remembers the clear() generation that created it.
        thread_local std::vector<OpenEvent> tls_event_stack;

    }  // namespace

    TimelineExporter::TimelineExporter(ProcessIdTag) {
        pid_ = detail::current_process_id();
    }

    TimelineExporter& TimelineExporter::instance() {
        static TimelineExporter instance {ProcessIdTag {}};
        return instance;
    }

    int64_t TimelineExporter::get_timestamp_ns() {
        auto now = std::chrono::system_clock::now();
        auto epoch = now.time_since_epoch();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(epoch).count();
    }

    void TimelineExporter::begin_event(const char* name, const char* category) {
        std::lock_guard<std::mutex> lock(mutex_);
        ChromeTraceEvent event;
        event.name = name;
        event.cat = category;
        event.ts = get_timestamp_ns();
        event.dur = 0;
        event.pid = pid_;
        event.tid = tid_;
        event.ph = 'B';
        event.args_empty = true;
        events_.push_back(event);
        tls_event_stack.push_back(OpenEvent {events_.size() - 1, generation_});
    }

    void TimelineExporter::end_event(const char* name, const char* category) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (tls_event_stack.empty()) {
            return;
        }
        // name/category are unused here; the stack record identifies the event.
        (void)name;
        (void)category;

        const OpenEvent open = tls_event_stack.back();
        tls_event_stack.pop_back();
        // A clear() from another thread may have dropped the record this scope opened.
        if (open.generation != generation_ || open.index >= events_.size()) {
            return;
        }
        const size_t idx = open.index;
        // Complete 'X' event carries both start and duration, so no B/E pairing is needed.
        events_[idx].dur = get_timestamp_ns() - events_[idx].ts;
        events_[idx].ph = 'X';
    }

    void TimelineExporter::clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.clear();
        ++generation_;
        tls_event_stack.clear();
        // Restore the default pid, discarding any set_process_id() override.
        pid_ = detail::current_process_id();
    }

    void TimelineExporter::record_event(const char* name, const char* category, int64_t duration_ns) {
        std::lock_guard<std::mutex> lock(mutex_);
        ChromeTraceEvent event;
        event.name = name;
        event.cat = category;
        event.ts = get_timestamp_ns();
        event.dur = duration_ns;
        event.pid = pid_;
        event.tid = tid_;
        event.ph = 'X';
        event.args_empty = true;
        events_.push_back(event);
    }

    bool TimelineExporter::export_to_file(const std::string& filepath) {
        std::lock_guard<std::mutex> lock(mutex_);

        std::ofstream file(filepath);
        if (!file.is_open()) {
            return false;
        }

        file << "{\n\"traceEvents\": [\n";

        for (size_t i = 0; i < events_.size(); ++i) {
            const auto& e = events_[i];
            file << "  {\n";
            file << "    \"name\": \"" << cuda::utility::escape_json_string(e.name) << "\",\n";
            file << "    \"cat\": \"" << cuda::utility::escape_json_string(e.cat) << "\",\n";
            file << "    \"ts\": " << e.ts << ",\n";
            // Always write dur, including zero, since 'X' events require a duration.
            file << "    \"dur\": " << e.dur << ",\n";
            file << "    \"pid\": " << e.pid << ",\n";
            file << "    \"tid\": " << e.tid << ",\n";
            file << "    \"ph\": \"" << e.ph << "\"\n";
            file << "  }";
            if (i < events_.size() - 1) {
                file << ",";
            }
            file << "\n";
        }

        file << "],\n";
        file << "\"metadata\": {\n";
        file << "    \"exporter\": \"Nova Timeline Exporter\",\n";
        file << "    \"version\": \"1.0\"\n";
        file << "  }\n";
        file << "}\n";

        file.close();
        return file.good();
    }

}  // namespace cuda::observability
