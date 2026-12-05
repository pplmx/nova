#pragma once

/**
 * @file json_escape.h
 * @brief The one place a string is made safe to write into JSON or CSV
 *
 * Four modules grew their own copy of this function: the timeline exporter, the observability
 * tools, the flame-graph writer and the fusion profitability report. Three were byte-identical
 * and the fourth was the same logic as a member function. Each was added to fix the same real
 * defect -- a caller-supplied name streamed straight between quotes produces a document that is
 * not JSON, and the reader on the other side then stops the value at the embedded quote.
 *
 * Keeping four copies means a fifth writer starts from whichever one its author happens to find,
 * and a fix to one does not reach the others. This header is the single definition; callers
 * include it rather than carrying their own.
 *
 * Host-only, and self-contained: nothing here needs CUDA.
 */

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>

namespace cuda::utility {

    /**
     * @brief Escape @p s so it can be placed between the quotes of a JSON string value
     *
     * Handles the seven escapes JSON defines by name (quote, reverse solidus, backspace, form
     * feed, newline, carriage return, tab) and the remaining C0 control characters, which become
     * \u00XX. Every other byte, including all of UTF-8, is passed through unchanged: JSON strings
     * are UTF-8, so multi-byte sequences need no escaping of their own.
     *
     * @param s the raw string
     * @return the same text with the characters above escaped
     */
    inline std::string escape_json_string(const std::string& s) {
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
                        std::ostringstream esc;
                        esc << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                        result += esc.str();
                    } else {
                        result += c;
                    }
            }
        }

        return result;
    }

    /**
     * @brief Quote @p field for CSV, doubling any double quote inside it
     *
     * RFC 4180 escapes a literal quote by doubling it, and requires a field containing a quote, a
     * comma or a newline to be wrapped in quotes. Wrapping without doubling -- which two exporters
     * did -- lets a quote in the field close it early and shifts every later column by one. The
     * field here is a caller-supplied kernel name.
     *
     * Commas and newlines are covered by the wrapping alone; only the quote needs the doubling.
     *
     * @param field the raw field text
     * @return the field with surrounding quotes and inner quotes doubled
     */
    inline std::string csv_quote_field(const std::string& field) {
        std::string result;
        result.reserve(field.size() + 2);
        result += '"';
        for (const char c : field) {
            if (c == '"') {
                result += '"';
            }
            result += c;
        }
        result += '"';
        return result;
    }

}  // namespace cuda::utility
