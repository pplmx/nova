#pragma once

/**
 * @file test_temp_paths.h
 * @brief Portable process id and scratch paths for tests (Windows-compatible).
 */

#include <filesystem>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace nova::test {

    /// Current process id as int. _getpid() on Windows, getpid() elsewhere.
    inline int process_id() {
#if defined(_WIN32)
        return static_cast<int>(::_getpid());
#else
        return static_cast<int>(::getpid());
#endif
    }

    /// Directory to write scratch files to.
    inline std::filesystem::path temp_dir() {
        return std::filesystem::temp_directory_path();
    }

    /// A unique scratch file path: <temp_dir>/<prefix><pid>_<suffix>.
    inline std::string temp_path(const std::string& prefix, const std::string& suffix) {
        return (temp_dir() / (prefix + std::to_string(process_id()) + suffix)).string();
    }

}  // namespace nova::test
