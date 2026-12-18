# Nova CUDA Library

[![CI](https://github.com/pplmx/nova/workflows/CI/badge.svg)](https://github.com/pplmx/nova/actions)
[![Coverage](https://coveralls.io/repos/github/pplmx/nova/badge.svg?branch=main)](https://coveralls.io/github/pplmx/nova?branch=main)

A production-ready CUDA library for sparse matrix operations, neural network inference optimization, and quantized computation. Built with a five-layer architecture supporting education, research, and production deployments.

## Key Features

- **Sparse Matrix Operations**: CSR, ELL, SELL formats with iterative solvers (CG, GMRES, BiCGSTAB)
- **Neural Network Inference**: KV cache management, quantization-aware operations, FP8 support
- **Quantization**: INT8 and FP8 quantization with calibration and QAT support
- **Multi-GPU Support**: NCCL collectives and distributed memory pools
- **Observability**: Structured logging, NVTX profiling, performance analysis tools

## Engineering results

The measured results and their limits are consolidated in
[docs/reports/final.md](docs/reports/final.md): odd-even sort is roughly 500x at
1024 elements and 2,000x at 16384 over the original implementation on pinned A100
runs; 588 net lines were deleted with the 50% target shown to be unreachable
while the test tree stays; the property suite maps the historical fixes it can
observe to mutation-verified properties, with the rest classified in
[docs/reports/property_gaps.md](docs/reports/property_gaps.md); and the formal
suite has 374 bounded checks over 34 modules, audited for whether each row proves
what it claims. Each topic report states its measurement conditions, reproduction
commands and explicit non-claims. Run the main gates with
`CUDA_VISIBLE_DEVICES=<idle> scripts/verify_engineering.sh`; set
`NOVA_FULL_SUITE=1` to include the full serial suite.

A follow-up hot-path round is recorded in
[docs/reports/hot_paths.md](docs/reports/hot_paths.md): against the
pre-optimization benchmark commit `ad9c003`, SDPA forward/backward improved
10-20x/8-14x, layer_norm 101-217x, softmax 8x-60x at the larger shapes, FP8 GEMM
4-20x, and the cuSPARSE SpMV wrapper 3.2x at 1M rows (1.6-1.8x at 4M).

A graph round is recorded in
[docs/reports/graph_paths.md](docs/reports/graph_paths.md): BFS is now a
compact cooperative frontier traversal and PageRank runs warp-per-row scatter
with on-device convergence; the report states the clean baseline and the
external-tenant caveat on the final A/B run.

## Quick Start

### Installation

```sh
git clone https://github.com/pplmx/nova.git
cd nova
cmake -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
```

> **Include order matters.** Put Nova's headers before any `<cuda/std/...>` or Thrust header in a
> translation unit. Nova declares its types inside `namespace cuda::`, and libcu++ also defines
> `cuda::std`, so a libcu++ include that comes first makes unqualified `std::` inside Nova resolve to
> `cuda::std` and the header stops compiling. See [docs/include-order.md](docs/include-order.md) for
> the reproduction, how many headers are affected, and the workaround.

### Basic Sparse Matrix-Vector Multiply

```cpp
#include "cuda/sparse/matrix.hpp"
#include "cuda/sparse/sparse_ops.hpp"

// Create sparse matrix from dense
auto matrix = nova::sparse::SparseMatrix<float>::FromDense(dense.data(), rows, cols);

// Perform SpMV: y = A * x
nova::sparse::spmv(*matrix, d_x, d_y);
```

### Quantized Inference

```cpp
#include "cuda/quantize/quantize_tensor.hpp"
#include "cuda/quantize/fp8_gemm.hpp"

// Calibrate and quantize weights
auto cal = MinMaxCalibrator{};
cal.collect_data(weights.data(), size);
auto result = cal.compute();

// Use FP8 GEMM for accelerated inference
FP8GEMM gemm;
gemm.forward(fp8_weights, d_x, d_y, config);
```

## Modules

| Module                  | Description                                                          | Documentation                                              |
| ----------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| **nova::sparse**        | Sparse matrix formats (CSR, ELL, SELL, HYB), SpMV, iterative solvers | [docs/SPARSE.md](docs/SPARSE.md)                           |
| **nova::quantize**      | INT8/FP8 quantization, calibration, QAT support                      | [docs/QUANTIZATION.md](docs/QUANTIZATION.md)               |
| **nova::gnn**           | Graph sampling, message passing, graph attention                     | See `include/cuda/gnn`                                     |
| **cuda::memory**        | Buffer, unique_ptr, MemoryPool, DistributedMemoryPool                | See `include/cuda/memory`                                  |
| **nova::error**         | Error handling, timeout management, retry logic                      | See `include/cuda/error`                                   |
| **cuda::observability** | Timeline, bandwidth, occupancy and kernel statistics                 | [docs/PERFORMANCE_TOOLING.md](docs/PERFORMANCE_TOOLING.md) |
| **nova::logging**       | Structured logging (`include/cuda/logging`)                          | See `include/cuda/logging`                                 |
| **cuda::image**         | Image filters (`include/cuda/image`)                                 | See `include/cuda/image`                                   |
| **cuda::algo**          | Reduce, scan, histogram, sort, conv2d, SpMV, SSSP, FlashAttention    | See `include/cuda/algo`                                    |
| **cuda::device**        | CUDA kernels, warp primitives                                        | See `include/cuda/device`                                  |

Layer-level design is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Architecture

### Five-Layer Design

```text
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: High-Level API (STL-style)                        │
│  cuda::algo::reduce_sum(), cuda::algo::bitonicSort()       │
└─────────────────────────────────────────────────────────────┘
                              ▲
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Algorithm Wrappers                                │
│  cuda::algo::reduce_sum(), memory management               │
└─────────────────────────────────────────────────────────────┘
                              ▲
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Device Kernels                                   │
│  Pure __global__ kernels, no memory allocation             │
└─────────────────────────────────────────────────────────────┘
                              ▲
┌─────────────────────────────────────────────────────────────┐
│  Layer 0: Memory Foundation                                │
│  Buffer<T>, unique_ptr<T>, MemoryPool, Allocator concepts   │
└─────────────────────────────────────────────────────────────┘
```

### Directory Structure

```text
include/cuda/
├── memory/               # Layer 0: Memory Foundation
├── device/               # Layer 1: Device Kernels
├── algo/                 # Layer 2: Algorithms (reduce, scan, histogram, sort, conv2d, spmv, fft-facing)
├── stream/               # Layer 3: Stream and event wrappers
├── image/                # Image filters (cuda::image)
├── logging/              # Structured logging (nova::logging)
├── sparse/               # Sparse matrices, solvers, preconditioners (nova::sparse)
├── quantize/             # INT8/FP8 quantization and GEMM (nova::quantize)
├── neural/               # Neural layers, attention, loss, optimizers
├── gnn/                  # Graph neural network primitives (nova::gnn)
├── graph/                # BFS, PageRank, CSR graphs
├── inference/            # KV cache, scheduler, speculative decoding
├── performance/          # Profiling, roofline, dashboards
├── production/           # Graph executor, persistence, health metrics
├── distributed/          # Multi-GPU collectives and memory pools
├── nccl/                 # NCCL context and collectives
├── error/                # Error handling and retries (nova::error)
├── observability/        # Timeline, bandwidth, occupancy and kernel statistics
└── ...                   # Other domain modules (fft, linalg, signal, ...)

src/cuda/                 # Implementations mirror include/cuda/<module>
src/main.cpp              # Demo executable
```

### Layer Responsibilities

| Layer       | Namespace                      | Purpose                               | Dependencies   |
| ----------- | ------------------------------ | ------------------------------------- | -------------- |
| **Layer 0** | `cuda::memory`                 | Memory allocation, RAII, pooling      | CUDA runtime   |
| **Layer 1** | `cuda::device`                 | Pure device kernels                   | Layer 0        |
| **Layer 2** | `cuda::algo`                   | Memory management, algorithms         | Layers 0, 1    |
| **Layer 3** | `cuda::stream`, `cuda::memory` | Stream/event wrappers; device buffers | Layers 0, 1, 2 |

## Building from Source

### Build (Make)

```sh
git clone https://github.com/pplmx/nova.git
cd nova
cmake -B build -DNOVA_ENABLE_NCCL=OFF
cmake --build build --parallel
```

### Build (Ninja - Faster)

```sh
cmake -G Ninja -B build-ninja -DNOVA_ENABLE_NCCL=OFF
cmake --build build-ninja --parallel
```

### Run Demo

```sh
./build/bin/nova  # or ./build-ninja/bin/nova
```

### Run Tests

```sh
cd build-ninja
ctest -j16        # Parallel tests (GPU memory limited to 16)
```

### Use from Another Project

Install the library and consume it with `find_package(nova)`:

```sh
cmake --install build-ninja --prefix /path/to/prefix
```

```cmake
cmake_minimum_required(VERSION 4.0)
project(app LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 20)

find_package(nova REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE Nova::cuda_impl)

# Required: the library is built with CUDA_SEPARABLE_COMPILATION, so a consumer
# linking its static archives has to device-link as well. Omitting this fails at
# link time with undefined `__cudaRegisterLinkedBinary_*` symbols.
set_target_properties(app PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```

Configure with `-DCMAKE_PREFIX_PATH=/path/to/prefix`. The package config pulls in
CUDAToolkit, OpenSSL and Threads itself.

## Usage Examples

### Layer 0: Memory Foundation

```cpp
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/memory/memory_pool.h"

// RAII memory management
cuda::memory::Buffer<int> buf(1024);
buf.copy_from(host_data.data(), 1024);

// Memory pool for efficiency. Config is not an aggregate (it declares a default
// constructor), so designated initialisers do not apply; set the fields and pass it in.
cuda::memory::MemoryPool::Config cfg;
cfg.block_size = 1 << 20;
cuda::memory::MemoryPool pool(cfg);
void* raw = pool.allocate(1024);
```

### Layer 2: Algorithm API

```cpp
#include "cuda/algo/reduce.h"

// Use layered API
int sum = cuda::algo::reduce_sum(d_input, N);
int max = cuda::algo::reduce_max(d_input, N);
```

### Layer 3: High-Level API

```cpp
#include "cuda/memory/buffer.h"
#include "cuda/memory/buffer-inl.h"
#include "cuda/stream/stream.h"
#include "cuda/algo/reduce.h"

// Device buffer - the container Layer 3 exposes. There is no DeviceVector in this
// tree; cuda::memory::Buffer is what every module uses.
cuda::memory::Buffer<float> d_vec(N);
d_vec.copy_from(input);                       // host -> device
float sum = cuda::algo::reduce_sum(d_vec.data(), d_vec.size());
float max = cuda::algo::reduce_max(d_vec.data(), d_vec.size());

// Stream - RAII async operations
cuda::stream::Stream stream;
stream.synchronize();
```

There is no algorithm-configuration type: `reduce_sum` and `reduce_max` take a pointer
and a length, and the "optimized" variants are separate functions
(`reduce_sum_optimized`).

## Module Reference

| Module                  | Description                                                          |
| ----------------------- | -------------------------------------------------------------------- |
| **nova::sparse**        | Sparse matrix formats (CSR, ELL, SELL, HYB), SpMV, iterative solvers |
| **nova::quantize**      | INT8/FP8 quantization, calibration, QAT support                      |
| **nova::gnn**           | Graph sampling, message passing, graph attention                     |
| **cuda::memory**        | Buffer, unique_ptr, MemoryPool, DistributedMemoryPool                |
| **nova::error**         | Error handling, timeout management, retry logic                      |
| **cuda::observability** | Timeline, bandwidth, occupancy and kernel statistics                 |
| **nova::logging**       | Structured logging                                                   |
| **cuda::image**         | Image filters                                                        |
| **cuda::algo**          | Parallel primitives (reduce, scan, histogram, sort, SpMV)            |
| **cuda::device**        | CUDA kernels, warp primitives                                        |

## v2.x Additions

The v2.x release adds production features for inference and scientific computing:

- **Sparse Iterative Solvers** (v2.10): CG, GMRES, BiCGSTAB with preconditioners
- **Quantization Infrastructure** (v2.12): FP8 support for H100/H200, calibration
- **Transformer Optimization** (v2.13): KV cache management, FP8 GEMM
- **Documentation Quality** (v2.14): API docs, code comments, guides

## Testing

Run `ctest -N` in the build directory for the current number of registered tests, or
`python3 scripts/property_state.py build-ninja` for the manifest mapping and a stale-
binary check.
The suites are:

```sh
# Full test suite
ctest -j16

# Single test
./bin/nova-tests --gtest_filter="BufferTest.*"

# v1.4 specific tests
./bin/nova-tests --gtest_filter="*MpiContext*:*TopologyMap*:*MultiNodeContext*"
```

### Test Configuration

| Option                    | Default | Description                                    |
| ------------------------- | ------- | ---------------------------------------------- |
| `NOVA_ENABLE_NCCL`        | ON      | Enable NCCL collectives (requires NCCL)        |
| `NOVA_ENABLE_MPI`         | OFF     | Enable MPI multi-node support                  |
| `NOVA_ENABLE_UNITY_BUILD` | ON      | Faster compilation via unity builds            |
| `CTEST_PARALLEL_LEVEL`    | NCPU    | Test parallelism (capped at 16 for GPU memory) |

## Development

### Build Options

| Generator | Command                   | Speed       |
| --------- | ------------------------- | ----------- |
| Ninja     | `cmake -G Ninja -B build` | **Fastest** |
| Make      | `cmake -B build`          | Standard    |

### Build Targets

| Target                | Description                                     |
| --------------------- | ----------------------------------------------- |
| `cmake --build <dir>` | Build project (use `--parallel` for multi-core) |
| `ctest -j<N>`         | Run tests in parallel                           |
| `make clean`          | Clean build artifacts                           |

## Language standard split

Host code builds as C++23 (`CMAKE_CXX_STANDARD 23`) and uses the C++23 standard
library: `std::expected`, concepts, `std::span`, monadic `std::optional`. Device
code does not: nvcc 12.9 accepts at most `-std=c++20`, and everything a `.cu`
file reaches must respect that ceiling.

`include/cuda/cpp_level.hpp` is the single place that records the split:

- `NOVA_CPP23_HOST` — 1 when the translation unit really has the C++23 library.
  It tests `__cpp_lib_expected` rather than `__cplusplus`, because g++ 13 in
  `-std=c++23` mode reports `202100` and nvcc reports `202002` regardless.
- `NOVA_DEVICE_REACHABLE` — defined for CUDA translation units by
  `CMakeLists.txt`.
- `NOVA_REQUIRE_CPP23_HOST("<header>")` — placed by a header that uses C++23.
  Including it from device code stops the build with a message naming that
  header instead of a confusing failure inside a template.

A header that uses C++23 therefore cannot silently drift into the device include
graph; the build tells you immediately.

## Requirements

- CUDA Toolkit 13.3+ (CI and Docker pin 13.3.1; targets sm_75/80/90)
- CMake 4.0+
- C++23 compatible compiler for host code; nvcc supports up to C++20, so device
  code stays C++20 (see [Language standard split](#language-standard-split))
- CUDA-capable GPU
- (Optional) NCCL 2.25+ for multi-GPU collectives
- (Optional) MPI 3.1+ for multi-node support
- (Optional) Ninja for faster builds

## License

Licensed under the MIT license ([LICENSE.md](LICENSE.md) or
<http://opensource.org/licenses/MIT>).

## Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you shall be licensed under the MIT license as
above, without any additional terms or conditions.

See [CONTRIBUTING.md](CONTRIBUTING.md).
