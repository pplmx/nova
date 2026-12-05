/**
 * @file json_escape_test.cpp
 * @brief Contracts for the shared JSON string escaper
 *
 * include/cuda/utility/json_escape.h exists because four modules grew their own copy of the same
 * function -- the timeline exporter, the observability tools, the flame-graph writer and the fusion
 * profitability report. Three were byte-identical and the fourth was the same logic as a member
 * function, and each had been added to fix the same real defect: a caller-supplied name streamed
 * straight between JSON quotes produces a document that is not JSON, and the reader on the other
 * side then stops the value at the embedded quote.
 *
 * Four copies means a fifth writer starts from whichever one its author happens to find, and a fix
 * to one does not reach the others. The header is now the single definition. These cases pin the
 * behaviour all four callers relied on, so an edit to that one copy is checked.
 */

#include <cuda/utility/json_escape.h>

#include <gtest/gtest.h>

#include <string>

namespace cuda::utility::test {

    TEST(JsonEscapeTest, EscapesTheSevenNamedJsonCharacters) {
        EXPECT_EQ(escape_json_string("a\"b"), "a\\\"b");
        EXPECT_EQ(escape_json_string("a\\b"), "a\\\\b");
        EXPECT_EQ(escape_json_string("a\bb"), "a\\bb");
        EXPECT_EQ(escape_json_string("a\fb"), "a\\fb");
        EXPECT_EQ(escape_json_string("a\nb"), "a\\nb");
        EXPECT_EQ(escape_json_string("a\rb"), "a\\rb");
        EXPECT_EQ(escape_json_string("a\tb"), "a\\tb");
    }

    TEST(JsonEscapeTest, EscapesTheRemainingControlCharactersAsUnicode) {
        EXPECT_EQ(escape_json_string(std::string("a\x01z", 3)), "a\\u0001z");
        EXPECT_EQ(escape_json_string(std::string("\x1f", 1)), "\\u001f");
    }

    // Everything else passes through: JSON strings are UTF-8, so multi-byte sequences need no
    // escaping, and the printable ASCII range is untouched.
    TEST(JsonEscapeTest, LeavesOrdinaryTextAlone) {
        EXPECT_EQ(escape_json_string("matmul_kernel"), "matmul_kernel");
        EXPECT_EQ(escape_json_string("a b/c-d"), "a b/c-d");
        EXPECT_EQ(escape_json_string(""), "");

        // A UTF-8 sequence, written as bytes so the source file's encoding cannot affect the check.
        const std::string utf8 = "\xe6\xa0\xb8\xe5\xbf\x83";  // 核心
        EXPECT_EQ(escape_json_string(utf8), utf8) << "UTF-8 bytes must survive unchanged";
    }

    // A name carrying several hazards at once, which is what a round trip through a JSON reader has
    // to survive.
    TEST(JsonEscapeTest, HandlesAllHazardsTogether) {
        EXPECT_EQ(escape_json_string("a\"b\\c\nd\te"), "a\\\"b\\\\c\\nd\\te");
    }

    // ---- CSV quoting, the same hazard in a different format ----

    TEST(JsonEscapeTest, CsvQuotingDoublesInnerQuotes) {
        EXPECT_EQ(csv_quote_field("plain"), "\"plain\"");
        EXPECT_EQ(csv_quote_field("a\"b"), "\"a\"\"b\"") << "RFC 4180 doubles a literal quote";
        EXPECT_EQ(csv_quote_field(""), "\"\"");
        // A comma and a newline need no doubling, only the surrounding quotes the helper adds.
        EXPECT_EQ(csv_quote_field("a,b"), "\"a,b\"");
        EXPECT_EQ(csv_quote_field("a\nb"), "\"a\nb\"");
    }

}  // namespace cuda::utility::test
