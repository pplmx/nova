cmake_minimum_required(VERSION 4.0)

project(nova_benchmarks CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# CUDA 13 dropped offline compilation for Maxwell, Pascal and Volta.
set(CMAKE_CUDA_ARCHITECTURES 75 80 90)

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
FetchContent_Declare(
  googlebenchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.9.1
)
# BENCHMARK_ENABLE_GTEST_TESTS is not the switch that stops benchmark building its own
# test executables -- BENCHMARK_ENABLE_TESTING is, and it defaults to ON. Setting only the
# former left googlebenchmark-build/test/ in the tree, and under a sanitizer build one of
# those tests fails to compile:
#
#   googlebenchmark-build/test/.../output_test_helper.cc.o
#   error: ... std_function.h:405: 'may be used uninitialized'
#            [-Werror=maybe-uninitialized]
#
# which is a diagnostic inside libstdc++ against a third-party test this project never
# runs. With both off, the build no longer depends on code we do not execute.
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googlebenchmark)

set(BENCHMARK_SOURCES
    benchmark_kernels.cu
)

add_executable(nova_benchmarks ${BENCHMARK_SOURCES})

target_include_directories(nova_benchmarks PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(nova_benchmarks PRIVATE
    benchmark
    cuda_impl
    CUDA::cudart
    CUDA::cublas
    CUDA::cufft
)

# NVTX3 headers are not part of every CUDA 12.6 toolkit install: nvtx3.hpp
# ships with Nsight Compute or a standalone NVTX3 package, while the CUDA
# 12.6 cuda-nvtx package only has the older nvToolsExt headers. Enable the
# annotations only when the header is actually present.
find_path(NVTX3_INCLUDE_DIR
    NAMES nvtx3/nvtx3.hpp
    HINTS ${CUDAToolkit_INCLUDE_DIRS}
)
if(NVTX3_INCLUDE_DIR)
    target_include_directories(nova_benchmarks PRIVATE ${NVTX3_INCLUDE_DIR})
    target_compile_definitions(nova_benchmarks PRIVATE NOVA_NVTX_ENABLED=1)
else()
    message(STATUS "nvtx3/nvtx3.hpp not found; building benchmarks without NVTX annotations")
endif()

set_target_properties(nova_benchmarks PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

install(TARGETS nova_benchmarks DESTINATION bin)
