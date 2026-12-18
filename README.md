# Nova CUDA Library

[![CI](https://github.com/pplmx/nova/workflows/CI/badge.svg)](https://github.com/pplmx/nova/actions)
[![Coverage](https://coveralls.io/repos/github/pplmx/nova/badge.svg?branch=main)](https://coveralls.io/github/pplmx/nova?branch=main)

A C++23 host / C++20 device library for sparse linear algebra, neural-network
primitives, quantization, multi-GPU collectives, and production tooling on CUDA 13.3+.

## Features

- Unified CSR sparse matrices with SpMV, Krylov solvers, preconditioners, and reordering
- Neural-network layers, tensor-parallel blocks, fusion, loss functions, and optimizers
- INT8 and FP8 quantization with calibration and QAT helpers
- NCCL/MPI collectives, distributed buffers, and peer-copy utilities
- Profiling, occupancy, bandwidth, fusion, and dashboard tooling
- Structured error handling, retry, timeout, and checkpoint support

## Quick Start

```sh
git clone https://github.com/pplmx/nova.git
cd nova
cmake -G Ninja -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
ctest --test-dir build -j16
```

```cpp
#include <cuda/algo/reduce.h>
#include <cuda/memory/buffer.h>
#include <cstdio>
#include <vector>

int main() {
    constexpr size_t n = 1024;
    std::vector<float> host(n, 1.0f);
    cuda::memory::Buffer<float> device(n);
    device.copy_from(host.data(), n);
    std::printf("sum = %f\n", cuda::algo::reduce_sum(device.data(), n));
    return 0;
}
```

Include Nova headers before any `<cuda/std/...>` or Thrust header; see
[docs/include-order.md](docs/include-order.md).

## Modules

| Module                             | Purpose                                                          | Documentation                                              |
| ---------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------- |
| `nova::sparse`                     | CSR matrix, SpMV, Krylov solvers, preconditioners, reordering    | [docs/SPARSE.md](docs/SPARSE.md)                           |
| `nova::quantize`                   | INT8/FP8 quantization, calibration, QAT                          | [docs/QUANTIZATION.md](docs/QUANTIZATION.md)               |
| `nova::gnn`                        | Host graph sampling, message passing, graph attention            | `include/cuda/gnn`                                         |
| `cuda::memory`                     | Buffer, unique_ptr, memory pools, distributed pools              | `include/cuda/memory`                                      |
| `nova::error`                      | Error categories, timeout, retry, degradation                    | [docs/PRODUCTION.md](docs/PRODUCTION.md)                   |
| `cuda::algo`                       | Reduce, scan, histogram, sort, convolution, SSSP, FlashAttention | `include/cuda/algo`                                        |
| `cuda::neural`                     | Layers, tensor-parallel attention/MLP/block, fusion, training    | `include/cuda/neural`                                      |
| `cuda::image`                      | Brightness, blur, Sobel edge, morphology                         | `include/cuda/image`                                       |
| `cuda::observability`              | Timeline, bandwidth, occupancy, kernel statistics                | [docs/PERFORMANCE_TOOLING.md](docs/PERFORMANCE_TOOLING.md) |
| `cuda::distributed` / `cuda::nccl` | Multi-GPU collectives and communicator management                | `include/cuda/distributed`, `include/cuda/nccl`            |
| `cuda::production`                 | Graph executor, health metrics, priority streams, injection      | `include/cuda/production`                                  |

Architecture, namespace rules, and dependency boundaries are described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Build Options

| Option                            | Default | Description                                       |
| --------------------------------- | ------- | ------------------------------------------------- |
| `NOVA_ENABLE_NCCL`                | ON      | Enable NCCL collectives                           |
| `NOVA_ENABLE_MPI`                 | OFF     | Enable MPI multi-node support                     |
| `NOVA_BUILD_TESTS_AND_BENCHMARKS` | ON      | Build examples, tests, and benchmarks             |
| `NOVA_ENABLE_UNITY_BUILD`         | OFF     | Tune unity batch size when `CMAKE_UNITY_BUILD=ON` |
| `NOVA_USE_CCACHE`                 | ON      | Use sccache/ccache when available                 |
| `NOVA_WARNINGS_AS_ERRORS`         | OFF     | Turn enabled compiler warnings into errors        |

Build-performance options are documented in
[docs/build-performance.md](docs/build-performance.md); CI checks are described in
[docs/ci.md](docs/ci.md).

## Installing and Consuming

```sh
cmake --install build --prefix /path/to/prefix
```

```cmake
cmake_minimum_required(VERSION 4.0)
project(app LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)

find_package(nova REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE Nova::cuda_impl)
set_target_properties(app PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```

`CUDA_SEPARABLE_COMPILATION` is required because the static library is device-linked.

## Language Standards

Host code uses C++23; device code uses C++20. `include/cuda/cpp_level.hpp` records the
split through `NOVA_CPP23_HOST`, `NOVA_DEVICE_REACHABLE`, and
`NOVA_REQUIRE_CPP23_HOST`.

## Requirements

- CUDA Toolkit 13.3+ (targets `sm_75`, `sm_80`, `sm_90`)
- CMake 4.0+
- C++23 host compiler matching the CUDA host compiler
- OpenSSL development headers (`libssl-dev`)
- CUDA-capable GPU
- Optional: Ninja, NCCL 2.25+, MPI 3.1+

## Examples

Runnable examples live in [examples/](examples/README.md). Tooling references are in
[docs/PERFORMANCE_TOOLING.md](docs/PERFORMANCE_TOOLING.md) and
[docs/tutorials/](docs/tutorials/).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

See [LICENSE.md](LICENSE.md).
