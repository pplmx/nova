# Quick Start Guide

## Prerequisites

- CUDA Toolkit 13.3+, CMake 4.0+, a C++23 host compiler matching the CUDA host
  compiler, OpenSSL development headers (`libssl-dev`), and a CUDA-capable GPU
- Optional: Ninja, NCCL 2.25+ for multi-GPU collectives, MPI 3.1+ for multi-node
  support

## Build

```sh
git clone https://github.com/pplmx/nova.git
cd nova
cmake -G Ninja -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
ctest --test-dir build -j16
```

## First Program

```cpp
#include <cuda/error/cuda_error.hpp>
#include <cuda/memory/buffer.h>
#include <cuda/algo/reduce.h>
#include <stdio.h>
#include <vector>

int main() {
    const size_t size = 1024;
    std::vector<float> host_input(size, 1.0f);

    cuda::memory::Buffer<float> input(size);
    input.copy_from(host_input.data(), size);

    const float sum = cuda::algo::reduce_sum(input.data(), size);
    printf("Sum: %f\n", sum);
    return 0;
}
```

Install the library and build the program with CMake so the static library's
device code is linked and its transitive CUDA dependencies are resolved (a bare
`g++` command does not perform CUDA device linking):

```sh
cmake --install build --prefix "$PWD/install"
```

Put the program in `hello_nova/hello_nova.cpp` and add
`hello_nova/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 4.0)
project(hello_nova LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)

find_package(nova REQUIRED)
add_executable(hello_nova hello_nova.cpp)
target_link_libraries(hello_nova PRIVATE Nova::cuda_impl)
set_target_properties(hello_nova PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```

Configure and build the consumer:

```sh
cmake -G Ninja -S hello_nova -B build-hello -DCMAKE_PREFIX_PATH="$PWD/install"
cmake --build build-hello --parallel
```

## Core Concepts

- `cuda::memory::Buffer<T>` owns device memory, is move-only, and exposes
  `data()`, `size()`, `copy_from()`, `copy_to()`, `fill()`, `resize()`, and `release()`.
- Use `CUDA_CHECK` from `<cuda/device/error.h>` for runtime calls.
- Algorithms live under `<cuda/algo/>`: `reduce_sum`/`reduce_max`, scan
  (`exclusiveScan`/`inclusiveScan`), `radix_sort_keys`/`radix_sort_pair`/`select_top_k`/`binary_search`,
  histogram, and `convolve2D`.

## Next Steps

- [Multi-GPU Tutorial](02-multi-gpu.md)
- [Checkpoint Tutorial](03-checkpoint.md)
- [Architecture](../ARCHITECTURE.md)
