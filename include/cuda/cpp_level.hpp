/**
 * @file cpp_level.hpp
 * @brief Single place that records which C++ standard each header may target
 *
 * Host code is compiled as C++23, but nvcc tops out at C++20, so anything a .cu file
 * can reach must stay C++20. The contract:
 *
 * 1. A .cu translation unit defines NOVA_DEVICE_REACHABLE (wired in
 *    CMakeLists.txt for the CUDA language).
 * 2. A host-only header that uses C++23 library facilities calls
 *    NOVA_REQUIRE_CPP23_HOST("<header name>") at namespace scope, right after
 *    its includes.
 *
 * Including such a header from device code then fails the build with a message naming
 * it. This header itself must not fire; only the marker call does.
 *
 * @note Stays C++17-clean and pulls in no other nova header. It does include
 *       <version> so the feature-test macros are visible.
 */

#ifndef NOVA_CUDA_CPP_LEVEL_HPP
#define NOVA_CUDA_CPP_LEVEL_HPP

#include <version>

// __cplusplus is not a reliable "has C++23" signal here: g++ 13 in -std=c++23
// mode reports 202100, and nvcc reports 202002 even for code the C++23 host
// compiler will process. Test for a C++23 library feature instead, which is
// what the host-only headers actually need.
#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L
#define NOVA_CPP23_HOST 1
#else
#define NOVA_CPP23_HOST 0
#endif

namespace nova::detail::cpp_level {
    /** Never true: the marker below names the real problem in its message. */
    inline constexpr bool device_may_not_include_cpp23 = false;
}  // namespace nova::detail::cpp_level

// NOVA_REQUIRE_CPP23_HOST(name) expands to a static_assert whose condition is
// always false when device code reaches it. The condition is written in terms
// of a macro, so it fires at definition time rather than on instantiation.
#if defined(NOVA_DEVICE_REACHABLE) && !NOVA_CPP23_HOST
#define NOVA_REQUIRE_CPP23_HOST(header_name)                               \
    static_assert(::nova::detail::cpp_level::device_may_not_include_cpp23, \
                  header_name                                              \
                  " requires host C++23 but was included from "            \
                  "device code. nvcc stops at C++20; keep this "           \
                  "header out of the .cu include graph.");
#else
#define NOVA_REQUIRE_CPP23_HOST(header_name)
#endif

#endif  // NOVA_CUDA_CPP_LEVEL_HPP
