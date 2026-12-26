#pragma once

/**
 * @file json_escape.h
 * @brief Shared helpers for writing strings into JSON or CSV
 *
 * Host-only and self-contained: nothing here needs CUDA.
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
     * RFC 4180 escapes a literal quote by doubling it. Every field is wrapped in quotes so
     * callers do not need to decide which ones require them.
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
