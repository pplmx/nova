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

Link against the built library with CUDA device linking (for example via CMake):

```sh
g++ -std=c++23 -I include -I /usr/local/cuda/include \
    hello_nova.cpp -L build/lib -lcuda_impl -lcudart -o hello_nova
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
