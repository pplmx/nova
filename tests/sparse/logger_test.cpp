/**
 * @file logger_test.cpp
 * @brief Contracts for the structured logging helpers
 */

#include <cuda/logging/logger.hpp>

#include <gtest/gtest.h>

#include "test_temp_paths.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace nova::logging::test {

    namespace {

        // Use a unique filename (pid + counter): a fixed name collides under parallel ctest runs.
        std::string capture_log(const std::function<void()>& emit) {
            static std::atomic<unsigned> counter {0};

            const auto path = nova::test::temp_dir() / ("nova_logger_test." + std::to_string(nova::test::process_id()) + "." + std::to_string(counter.fetch_add(1)) + ".log");

            std::fflush(stderr);
            FILE* saved = stderr;
            FILE* redirected = std::freopen(path.string().c_str(), "w", stderr);
            if (redirected == nullptr) {
                stderr = saved;
                return {};
            }

            emit();

            std::fflush(stderr);
            // freopen replaced the C stream backing stderr; point it back at the
            // original before reading the captured file.
            stderr = saved;

            std::ifstream input(path, std::ios::binary);
            const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            input.close();
            std::filesystem::remove(path);
            return contents;
        }

    }  // namespace

    // The header's documented streamed macro must compile and log.
    TEST(LoggerTest, DocumentedStreamingFormCompilesAndPrints) {
        const std::size_t size = 64;
        const std::string output = capture_log([&size] { NOVA_LOG_INFO("operation=allocate", "bytes=" << size); });

        EXPECT_NE(output.find("bytes=64"), std::string::npos) << output;
        EXPECT_NE(output.find("operation=allocate"), std::string::npos) << output;
        EXPECT_NE(output.find("[INFO]"), std::string::npos) << output;
    }

    TEST(LoggerTest, LevelControlGatesOutput) {
        // Default level is INFO, so DEBUG and TRACE are filtered out.
        if (get_log_level() == LogLevel::INFO) {
            const std::string output = capture_log([] {
                NOVA_LOG_DEBUG("ctx", "debug-message");
                NOVA_LOG_INFO("ctx", "info-message");
            });
            EXPECT_EQ(output.find("debug-message"), std::string::npos) << "DEBUG must be filtered at INFO level";
            EXPECT_NE(output.find("info-message"), std::string::npos) << output;
        }
    }

    TEST(LoggerTest, SeverityOrderingIsErrorFirst) {
        EXPECT_LT(static_cast<int>(LogLevel::ERROR), static_cast<int>(LogLevel::WARN));
        EXPECT_LT(static_cast<int>(LogLevel::WARN), static_cast<int>(LogLevel::INFO));
        EXPECT_LT(static_cast<int>(LogLevel::INFO), static_cast<int>(LogLevel::DEBUG));
        EXPECT_LT(static_cast<int>(LogLevel::DEBUG), static_cast<int>(LogLevel::TRACE));

        // should_log keeps everything at or below the active level.
        EXPECT_TRUE(should_log(LogLevel::ERROR));
        EXPECT_EQ(should_log(LogLevel::TRACE), get_log_level() == LogLevel::TRACE);
    }

    TEST(LoggerTest, LevelNamesAreStable) {
        EXPECT_STREQ(level_name(LogLevel::ERROR), "ERROR");
        EXPECT_STREQ(level_name(LogLevel::WARN), "WARN");
        EXPECT_STREQ(level_name(LogLevel::INFO), "INFO");
        EXPECT_STREQ(level_name(LogLevel::DEBUG), "DEBUG");
        EXPECT_STREQ(level_name(LogLevel::TRACE), "TRACE");
    }

    // Timestamp fraction must always be exactly three digits.
    TEST(LoggerTest, TimestampMillisecondsAreZeroPaddedToThreeDigits) {
        // Assert the invariant directly rather than waiting for a clock value below 100 ms.
        for (int attempt = 0; attempt < 2000; ++attempt) {
            const auto now = std::chrono::system_clock::now();
            const auto expected_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
            const std::string timestamp = format_timestamp();

            const auto dot = timestamp.rfind('.');
            ASSERT_NE(dot, std::string::npos) << timestamp;
            const std::string fraction = timestamp.substr(dot + 1);
            ASSERT_EQ(fraction.size(), 3u) << "milliseconds must be fixed width: " << timestamp;

            // Allow the clock to tick between the two reads; the width is the
            // property under test, and it held above.
            const int printed = std::stoi(fraction);
            const int actual = static_cast<int>(expected_ms.count());
            EXPECT_LE(std::abs(printed - actual), 5) << "printed " << printed << " ms, clock says " << actual;
            if (fraction[0] == '0') {
                return;  // observed a zero-padded value; the padding is real
            }
        }
    }

    TEST(LoggerTest, TimestampHasAnIso8601Shape) {
        const std::string timestamp = format_timestamp();

        // YYYY-MM-DDTHH:MM:SS.mmm
        EXPECT_EQ(timestamp.size(), 23u) << timestamp;
        EXPECT_EQ(timestamp[4], '-');
        EXPECT_EQ(timestamp[7], '-');
        EXPECT_EQ(timestamp[10], 'T');
        EXPECT_EQ(timestamp[13], ':');
        EXPECT_EQ(timestamp[16], ':');
        EXPECT_EQ(timestamp[19], '.');
    }

    TEST(LoggerTest, TimestampsAreNonDecreasing) {
        const std::string first = format_timestamp();
        const std::string second = format_timestamp();

        // Fixed width plus zero padding makes lexicographic order match time order.
        EXPECT_LE(first, second) << "a fixed-width timestamp must sort chronologically: " << first << " > " << second;
    }

    // Concurrent timestamp formatting must produce independent, well-formed strings.
    TEST(LoggerTest, ConcurrentFormattingProducesWellFormedTimestamps) {
        constexpr int kThreads = 8;
        constexpr int kIterations = 100;
        std::vector<std::thread> workers;
        std::atomic<int> malformed {0};

        for (int i = 0; i < kThreads; ++i) {
            workers.emplace_back([&malformed] {
                for (int iteration = 0; iteration < kIterations; ++iteration) {
                    const std::string timestamp = format_timestamp();
                    if (timestamp.size() != 23u || timestamp[10] != 'T' || timestamp[19] != '.') {
                        malformed.fetch_add(1);
                    }
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }

        EXPECT_EQ(malformed.load(), 0) << "concurrent formatting produced a bad timestamp";
    }

    TEST(LoggerTest, NullContextIsPrintedAsEmpty) {
        const std::string output = capture_log([] { NOVA_LOG_INFO(nullptr, "message-with-null-context"); });

        EXPECT_NE(output.find("message-with-null-context"), std::string::npos) << output;
        EXPECT_NE(output.find("[]"), std::string::npos) << output;
    }

    // Default level is INFO when no compile-time level macro is set.
    TEST(LoggerTest, TheDefaultLevelIsInfoAndLevelsAreOrdered) {
        EXPECT_EQ(get_log_level(), LogLevel::INFO) << "no level macro in this build";

        // Levels are ordered ERROR < WARN < INFO < DEBUG < TRACE.
        EXPECT_LT(static_cast<int>(LogLevel::ERROR), static_cast<int>(LogLevel::WARN));
        EXPECT_LT(static_cast<int>(LogLevel::WARN), static_cast<int>(LogLevel::INFO));
        EXPECT_LT(static_cast<int>(LogLevel::INFO), static_cast<int>(LogLevel::DEBUG));
        EXPECT_LT(static_cast<int>(LogLevel::DEBUG), static_cast<int>(LogLevel::TRACE));

        // At INFO, everything at or above it is admitted and nothing below.
        EXPECT_TRUE(should_log(LogLevel::ERROR));
        EXPECT_TRUE(should_log(LogLevel::WARN));
        EXPECT_TRUE(should_log(LogLevel::INFO));
        EXPECT_FALSE(should_log(LogLevel::DEBUG)) << "DEBUG is more verbose than INFO";
        EXPECT_FALSE(should_log(LogLevel::TRACE));
    }

    // Each log level must have its own non-empty name.
    TEST(LoggerTest, EveryLevelHasItsOwnName) {
        EXPECT_STREQ(level_name(LogLevel::ERROR), "ERROR");
        EXPECT_STREQ(level_name(LogLevel::WARN), "WARN");
        EXPECT_STREQ(level_name(LogLevel::INFO), "INFO");
        EXPECT_STREQ(level_name(LogLevel::DEBUG), "DEBUG");
        EXPECT_STREQ(level_name(LogLevel::TRACE), "TRACE");
    }

}  // namespace nova::logging::test
