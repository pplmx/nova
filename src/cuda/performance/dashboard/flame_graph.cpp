#include <cuda/utility/json_escape.h>
#include <cuda/performance/dashboard/flame_graph.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <iomanip>

namespace cuda::performance::dashboard {

    namespace {

        void append_utf8(std::string& out, uint32_t codepoint) {
            if (codepoint <= 0x7Fu) {
                out.push_back(static_cast<char>(codepoint));
            } else if (codepoint <= 0x7FFu) {
                out.push_back(static_cast<char>(0xC0u | (codepoint >> 6)));
                out.push_back(static_cast<char>(0x80u | (codepoint & 0x3Fu)));
            } else if (codepoint <= 0xFFFFu) {
                out.push_back(static_cast<char>(0xE0u | (codepoint >> 12)));
                out.push_back(static_cast<char>(0x80u | ((codepoint >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (codepoint & 0x3Fu)));
            } else {
                out.push_back(static_cast<char>(0xF0u | (codepoint >> 18)));
                out.push_back(static_cast<char>(0x80u | ((codepoint >> 12) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | ((codepoint >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (codepoint & 0x3Fu)));
            }
        }

        int hex_value(char c) {
            if (c >= '0' && c <= '9') {
                return c - '0';
            }
            if (c >= 'a' && c <= 'f') {
                return 10 + (c - 'a');
            }
            if (c >= 'A' && c <= 'F') {
                return 10 + (c - 'A');
            }
            return -1;
        }

        /// Parse one JSON string literal, differing from raw by decoding escapes.
        bool parse_string_literal(const std::string& text, size_t& pos, std::string& out) {
            if (pos >= text.size() || text[pos] != '"') {
                return false;
            }
            ++pos;
            out.clear();
            while (pos < text.size()) {
                const unsigned char c = static_cast<unsigned char>(text[pos++]);
                if (c == '"') {
                    return true;
                }
                if (c != '\\') {
                    out.push_back(static_cast<char>(c));
                    continue;
                }
                if (pos >= text.size()) {
                    return false;
                }
                const char escape = text[pos++];
                switch (escape) {
                    case '"':
                        out.push_back('"');
                        break;
                    case '\\':
                        out.push_back('\\');
                        break;
                    case '/':
                        out.push_back('/');
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u': {
                        const auto read_hex4 = [&](uint32_t& value) {
                            if (pos + 4 > text.size()) {
                                return false;
                            }
                            value = 0;
                            for (int i = 0; i < 4; ++i) {
                                const int digit = hex_value(text[pos++]);
                                if (digit < 0) {
                                    return false;
                                }
                                value = value * 16u + static_cast<uint32_t>(digit);
                            }
                            return true;
                        };
                        uint32_t codepoint = 0;
                        if (!read_hex4(codepoint)) {
                            return false;
                        }
                        if (codepoint >= 0xD800u && codepoint <= 0xDBFFu && pos + 6 <= text.size() && text[pos] == '\\' && text[pos + 1] == 'u') {
                            const size_t saved = pos;
                            pos += 2;
                            uint32_t low = 0;
                            if (read_hex4(low) && low >= 0xDC00u && low <= 0xDFFFu) {
                                codepoint = 0x10000u + ((codepoint - 0xD800u) << 10) + (low - 0xDC00u);
                            } else {
                                pos = saved;
                            }
                        }
                        append_utf8(out, codepoint);
                        break;
                    }
                    default:
                        out.push_back(escape);
                        break;
                }
            }
            return false;
        }

        void skip_whitespace(const std::string& text, size_t& pos) {
            while (pos < text.size() && (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
                ++pos;
            }
        }

        void skip_json_value(const std::string& text, size_t& pos) {
            skip_whitespace(text, pos);
            if (pos >= text.size()) {
                return;
            }
            const char c = text[pos];
            if (c == '"') {
                std::string ignored;
                if (!parse_string_literal(text, pos, ignored)) {
                    ++pos;
                }
                return;
            }
            if (c == '{' || c == '[') {
                const char close = c == '{' ? '}' : ']';
                int depth = 0;
                while (pos < text.size()) {
                    const char ch = text[pos];
                    if (ch == '"') {
                        std::string ignored;
                        if (!parse_string_literal(text, pos, ignored)) {
                            ++pos;
                        }
                        continue;
                    }
                    if (ch == c) {
                        ++depth;
                    } else if (ch == close) {
                        --depth;
                        ++pos;
                        if (depth == 0) {
                            return;
                        }
                        continue;
                    }
                    ++pos;
                }
                return;
            }
            while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' && !std::isspace(static_cast<unsigned char>(text[pos]))) {
                ++pos;
            }
        }

        std::string trim_copy(const std::string& text) {
            size_t first = 0;
            while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
                ++first;
            }
            size_t last = text.size();
            while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
                --last;
            }
            return text.substr(first, last - first);
        }

        /// Parse the primitive fields of one flat JSON object.
        std::map<std::string, std::string> parse_object_fields(const std::string& object) {
            std::map<std::string, std::string> fields;
            size_t pos = 0;
            skip_whitespace(object, pos);
            if (pos >= object.size() || object[pos] != '{') {
                return fields;
            }
            ++pos;
            while (pos < object.size()) {
                skip_whitespace(object, pos);
                if (pos >= object.size()) {
                    break;
                }
                if (object[pos] == '}') {
                    break;
                }
                if (object[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (object[pos] != '"') {
                    skip_json_value(object, pos);
                    continue;
                }
                std::string key;
                if (!parse_string_literal(object, pos, key)) {
                    break;
                }
                skip_whitespace(object, pos);
                if (pos >= object.size() || object[pos] != ':') {
                    break;
                }
                ++pos;
                skip_whitespace(object, pos);
                if (pos < object.size() && object[pos] == '"') {
                    std::string value;
                    if (!parse_string_literal(object, pos, value)) {
                        break;
                    }
                    fields[key] = std::move(value);
                } else {
                    const size_t start = pos;
                    skip_json_value(object, pos);
                    fields[key] = trim_copy(object.substr(start, pos - start));
                }
            }
            return fields;
        }

        std::string field_string(const std::map<std::string, std::string>& fields, const std::string& key) {
            const auto it = fields.find(key);
            return it == fields.end() ? std::string() : it->second;
        }

        uint64_t field_uint64(const std::map<std::string, std::string>& fields, const std::string& key, uint64_t fallback) {
            const auto it = fields.find(key);
            if (it == fields.end() || it->second.empty()) {
                return fallback;
            }
            try {
                size_t consumed = 0;
                const long double value = std::stold(it->second, &consumed);
                if (consumed != it->second.size() || !std::isfinite(value) || value < 0.0L || value > static_cast<long double>(UINT64_MAX)) {
                    return fallback;
                }
                return static_cast<uint64_t>(value);
            } catch (const std::exception&) {
                return fallback;
            }
        }

        /// Find the matching close byte for an open brace/bracket, honouring strings.
        size_t find_matching(const std::string& text, size_t open, char open_char, char close_char) {
            int depth = 0;
            for (size_t i = open; i < text.size(); ++i) {
                const char c = text[i];
                if (c == '"') {
                    ++i;
                    while (i < text.size()) {
                        if (text[i] == '\\') {
                            ++i;
                        } else if (text[i] == '"') {
                            break;
                        }
                        ++i;
                    }
                    continue;
                }
                if (c == open_char) {
                    ++depth;
                } else if (c == close_char) {
                    --depth;
                    if (depth == 0) {
                        return i;
                    }
                }
            }
            return std::string::npos;
        }

        bool find_array_after_key(const std::string& json, const std::string& key, size_t& open_pos) {
            size_t pos = 0;
            while (pos < json.size()) {
                if (json[pos] != '"') {
                    ++pos;
                    continue;
                }
                std::string token;
                if (!parse_string_literal(json, pos, token)) {
                    ++pos;
                    continue;
                }
                if (token != key) {
                    continue;
                }
                size_t lookahead = pos;
                skip_whitespace(json, lookahead);
                if (lookahead >= json.size() || json[lookahead] != ':') {
                    continue;
                }
                ++lookahead;
                skip_whitespace(json, lookahead);
                if (lookahead < json.size() && json[lookahead] == '[') {
                    open_pos = lookahead;
                    return true;
                }
            }
            return false;
        }

        std::vector<std::string> array_element_objects(const std::string& json, size_t open, size_t close) {
            std::vector<std::string> objects;
            size_t pos = open + 1;
            while (pos < close) {
                skip_whitespace(json, pos);
                if (pos >= close) {
                    break;
                }
                if (json[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (json[pos] == '{') {
                    const size_t end = find_matching(json, pos, '{', '}');
                    if (end == std::string::npos || end > close) {
                        break;
                    }
                    objects.push_back(json.substr(pos, end - pos + 1));
                    pos = end + 1;
                } else {
                    skip_json_value(json, pos);
                }
            }
            return objects;
        }

        /// Top-level objects for concatenated-object traces.
        std::vector<std::string> top_level_objects(const std::string& json) {
            std::vector<std::string> objects;
            int depth = 0;
            size_t start = std::string::npos;
            bool in_string = false;
            for (size_t i = 0; i < json.size(); ++i) {
                const char c = json[i];
                if (in_string) {
                    if (c == '\\') {
                        ++i;
                    } else if (c == '"') {
                        in_string = false;
                    }
                    continue;
                }
                if (c == '"') {
                    in_string = true;
                } else if (c == '{') {
                    if (depth == 0) {
                        start = i;
                    }
                    ++depth;
                } else if (c == '}') {
                    if (depth > 0 && --depth == 0 && start != std::string::npos) {
                        objects.push_back(json.substr(start, i - start + 1));
                        start = std::string::npos;
                    }
                }
            }
            return objects;
        }

        std::vector<ChromeTraceEvent> parse_events(const std::string& json) {
            std::vector<std::string> objects;
            const size_t first = json.find_first_not_of(" \t\r\n");
            if (first != std::string::npos) {
                if (json[first] == '[') {
                    const size_t close = find_matching(json, first, '[', ']');
                    if (close != std::string::npos) {
                        objects = array_element_objects(json, first, close);
                    }
                } else {
                    size_t open = 0;
                    if (find_array_after_key(json, "traceEvents", open)) {
                        const size_t close = find_matching(json, open, '[', ']');
                        if (close != std::string::npos) {
                            objects = array_element_objects(json, open, close);
                        }
                    } else if (find_array_after_key(json, "events", open)) {
                        const size_t close = find_matching(json, open, '[', ']');
                        if (close != std::string::npos) {
                            objects = array_element_objects(json, open, close);
                        }
                    } else {
                        objects = top_level_objects(json);
                    }
                }
            }

            std::vector<ChromeTraceEvent> events;
            events.reserve(objects.size());
            for (const auto& object : objects) {
                const auto fields = parse_object_fields(object);
                ChromeTraceEvent e;
                e.name = field_string(fields, "name");
                // An object with no name is not an event; the array may carry metadata records.
                if (e.name.empty()) {
                    continue;
                }
                e.category = field_string(fields, "cat");
                e.ph = field_string(fields, "ph");
                e.ts = field_uint64(fields, "ts", 0);
                e.dur = field_uint64(fields, "dur", 0);
                e.pid = static_cast<int>(field_uint64(fields, "pid", 0));
                e.tid = static_cast<int>(field_uint64(fields, "tid", 0));
                events.push_back(std::move(e));
            }
            return events;
        }

    }  // namespace

    std::string FlameGraphNode::to_json(int indent) const {
        std::ostringstream oss;
        std::string pad(indent, ' ');

        oss << "{\n";
        oss << pad << "  \"name\": \"" << utility::escape_json_string(name) << "\",\n";
        oss << pad << "  \"value\": " << value << ",\n";
        oss << pad << "  \"self\": " << self_value << ",\n";

        if (!children.empty()) {
            oss << pad << "  \"children\": [\n";
            for (size_t i = 0; i < children.size(); ++i) {
                if (i > 0) {
                    oss << ",\n";
                }
                oss << pad << "    " << children[i].to_json(indent + 4);
            }
            oss << "\n" << pad << "  ]\n";
        } else {
            oss << pad << "  \"children\": []\n";
        }

        oss << pad << "}";
        return oss.str();
    }

    FlameGraphGenerator::FlameGraphGenerator() {}

    void FlameGraphGenerator::add_event(const ChromeTraceEvent& event) {
        events_.push_back(event);
    }

    void FlameGraphGenerator::add_events(const std::vector<ChromeTraceEvent>& events) {
        events_.insert(events_.end(), events.begin(), events.end());
    }

    void FlameGraphGenerator::clear() {
        events_.clear();
        aggregated_.clear();
    }

    size_t FlameGraphGenerator::event_count() const {
        return events_.size();
    }

    void FlameGraphGenerator::aggregate_events() {
        aggregated_.clear();
        for (const auto& event : events_) {
            aggregated_[event.name] += event.dur;
        }
    }

    FlameGraphNode FlameGraphGenerator::build_flame_graph() const {
        FlameGraphNode root;
        root.name = "root";
        root.value = 0;

        std::map<std::string, std::vector<ChromeTraceEvent>> by_category;
        for (const auto& event : events_) {
            if (event.ph == "X") {
                by_category[event.category].push_back(event);
                root.value += event.dur;
            }
        }

        for (const auto& [category, category_events] : by_category) {
            FlameGraphNode category_node;
            category_node.name = category;
            category_node.value = 0;

            std::map<std::string, uint64_t> by_name;
            for (const auto& event : category_events) {
                by_name[event.name] += event.dur;
                category_node.value += event.dur;
            }

            for (const auto& [name, duration] : by_name) {
                FlameGraphNode name_node;
                name_node.name = name;
                name_node.value = duration;
                name_node.self_value = duration;
                category_node.children.push_back(name_node);
            }

            root.children.push_back(category_node);
        }

        return root;
    }

    std::string FlameGraphGenerator::to_json() const {
        auto flame_graph = build_flame_graph();
        return flame_graph.to_json();
    }

    std::string FlameGraphGenerator::to_chrome_trace() const {
        std::ostringstream oss;
        oss << "[\n";

        for (size_t i = 0; i < events_.size(); ++i) {
            const auto& e = events_[i];
            if (i > 0) {
                oss << ",\n";
            }
            oss << "    {\n";
            oss << "      \"name\": \"" << utility::escape_json_string(e.name) << "\",\n";
            oss << "      \"cat\": \"" << utility::escape_json_string(e.category) << "\",\n";
            oss << "      \"ph\": \"" << utility::escape_json_string(e.ph) << "\",\n";
            oss << "      \"ts\": " << e.ts << ",\n";
            oss << "      \"dur\": " << e.dur << ",\n";
            oss << "      \"pid\": " << e.pid << ",\n";
            oss << "      \"tid\": " << e.tid << "\n";
            oss << "    }";
        }

        oss << "\n  ]\n";
        return oss.str();
    }

    FlameGraphGenerator FlameGraphGenerator::from_chrome_trace(const std::string& trace_json) {
        FlameGraphGenerator generator;
        generator.add_events(parse_events(trace_json));
        return generator;
    }

    NVTraceParser::NVTraceParser() {}

    std::vector<ChromeTraceEvent> NVTraceParser::parse_file(const std::string& path) const {
        // A missing or unreadable file yields an empty vector.
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return {};
        }
        std::ostringstream buffer;
        buffer << in.rdbuf();
        return parse_events(buffer.str());
    }

    std::vector<ChromeTraceEvent> NVTraceParser::parse_json(const std::string& json) const {
        return parse_events(json);
    }

    std::string NVTraceParser::get_nvtx_domain(const std::string& category) {
        if (category.find("memory") != std::string::npos) {
            return "nova.memory";
        }
        if (category.find("device") != std::string::npos) {
            return "nova.device";
        }
        if (category.find("algo") != std::string::npos) {
            return "nova.algo";
        }
        if (category.find("nvblox") != std::string::npos) {
            return "nova.performance.nvblox";
        }
        if (category.find("fusion") != std::string::npos) {
            return "nova.performance.fusion";
        }
        if (category.find("bandwidth") != std::string::npos) {
            return "nova.performance.bandwidth";
        }
        if (category.find("performance") != std::string::npos) {
            return "nova.performance";
        }
        return "nova.api";
    }

}  // namespace cuda::performance::dashboard
