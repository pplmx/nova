# Nova Architecture

Nova is a C++23/CUDA 20 library with a single public header root and mirrored
implementations. The architecture is organized by feature module rather than by
historical project stage.

## Layout Policy

- Public headers live at `include/cuda/<module>/<header>`.
- Compiled implementations mirror the headers at `src/cuda/<module>/`.
- Header-only modules have no `src/cuda/<module>` directory by design.
- `src/main.cpp` is the standalone demo executable; library code never depends on it.
- Tests live under `tests/`, organized by capability, and link the exported library.

The include root is always `include/`; consumers write `#include <cuda/<module>/<header>>`.
No public headers live outside `include/cuda/`.

## Namespace Policy

The namespace root is part of the public API and is kept stable:

- `cuda::<module>` is used for GPU-runtime, device-facing, and execution primitives.
- `nova::<module>` is used for higher-level domain and production modules.
- The directory name under `include/cuda/` matches the last namespace component, so
  `include/cuda/logging/logger.hpp` exposes `nova::logging` and
  `include/cuda/sparse/matrix.hpp` exposes `nova::sparse`.

`cuda::*` modules: `algo`, `async`, `benchmark`, `device`, `distributed`, `fft`,
`graph`, `image`, `inference`, `linalg`, `memory`, `memory_opt`, `mesh`, `mpi`,
`multinode`, `nccl`, `neural`, `numeric`, `observability`, `performance`, `pipeline`,
`production`, `raytrace`, `signal`, `stream`, `testing`, `tools`, `topology`, `utility`.

`nova::*` modules: `checkpoint`, `comm`, `error`, `gnn`, `logging`, `memory_error`,
`preemption`, `quantize`, `sparse`.

## Module Catalog

| Group          | Module                                           | Role                                                                                                                         |
| -------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| Core runtime   | `memory`                                         | `Buffer`, `unique_ptr`, memory pools, distributed pools, KV-cache allocation                                                 |
| Core runtime   | `device`                                         | CUDA error/check contract, `CublasContext`, device reduction kernels                                                         |
| Core runtime   | `stream`                                         | RAII stream and event wrappers                                                                                               |
| Core runtime   | `async`                                          | Pinned memory, async copies, stream manager                                                                                  |
| Core runtime   | `error`                                          | CUDA/cuBLAS error categories, retry, timeout, degradation                                                                    |
| Core runtime   | `memory_error`                                   | Sticky memory-error handling                                                                                                 |
| Core runtime   | `logging`                                        | Structured logging (`nova::logging`)                                                                                         |
| Core runtime   | `observability`                                  | Timeline, bandwidth, occupancy, kernel statistics                                                                            |
| Core runtime   | `utility`                                        | Small shared header utilities                                                                                                |
| Algorithms     | `algo`                                           | Reduce, scan, histogram, bitonic/odd-even sort, radix/top-k/binary search, SpMV, SSSP, FlashAttention, conv2d, cuBLAS matmul |
| Algorithms     | `image`                                          | Brightness, Gaussian blur, Sobel edge, morphology                                                                            |
| Algorithms     | `fft`, `linalg`, `numeric`, `signal`, `raytrace` | Numerical and signal/image kernels                                                                                           |
| Learned/domain | `neural`                                         | Layers, tensor-parallel attention/MLP/block, fusion, loss, optimizers, training                                              |
| Learned/domain | `quantize`                                       | INT8/FP8 quantization, calibration, QAT, quantized GEMM                                                                      |
| Learned/domain | `graph`                                          | CSR graph, BFS, PageRank                                                                                                     |
| Learned/domain | `gnn`                                            | Graph sampling, message passing, graph attention                                                                             |
| Learned/domain | `sparse`                                         | Sparse formats, SpMV, Krylov solvers, preconditioners, reordering                                                            |
| Learned/domain | `inference`                                      | Block manager, beam search, scheduler, speculative decoding                                                                  |
| Learned/domain | `pipeline`                                       | Activation buffers, pipeline scheduler and communication                                                                     |
| Distributed    | `distributed`                                    | All-reduce, all-gather, broadcast, barrier, distributed matmul, sequence parallel                                            |
| Distributed    | `nccl`                                           | NCCL context, collective wrappers, error and recovery types                                                                  |
| Distributed    | `mpi`, `mesh`, `multinode`, `topology`, `comm`   | Multi-node, peer topology, communicator error recovery                                                                       |
| Production     | `production`                                     | Graph executor, L2 persistence, health metrics, priority streams, error injection                                            |
| Production     | `preemption`, `checkpoint`                       | Preemption handling and checkpoint persistence                                                                               |
| Tooling        | `performance`                                    | Profilers, roofline/bandwidth analysis, fusion analysis, dashboards                                                          |
| Tooling        | `benchmark`                                      | Benchmark framework and NVTX annotations                                                                                     |
| Tooling        | `testing`, `tools`                               | Test isolation/error injection, bank-conflict analyzer, timeline visualizer                                                  |

## Dependency Rules

The intended direction is from high-level modules toward runtime foundations:

1. `device` depends only on CUDA/error primitives; it does not include `memory`.
   `CublasContext` lives in `device`, while `cuda::algo::matrixMultiply` lives in
   `cuda/algo/cublas_matmul.h`.
2. `memory` provides `Buffer` and uses the error contract from `device/error.h`;
   the dependency is one-way (`memory -> device`).
3. `distributed` builds on `nccl` (`distributed -> nccl`). The shared `ReductionOp`
   enum is owned by `cuda/nccl/nccl_types.h`; `cuda::distributed` re-exports it as an
   alias, so `nccl` never includes `distributed`.
4. Performance/observability/tooling modules may observe lower layers, but lower
   layers must not include them.
5. Cross-module cycles are forbidden. The repository currently has zero module-level
   include cycles.

The following checks reproduce the structural invariants:

```sh
# No public headers outside include/cuda
fd -t d . include -d 1
fd -t f . include -d 2

# No module-level cycles in public headers
python3 - <<'PY'
import pathlib, re, collections
root = pathlib.Path('include/cuda')
mods = {p.name for p in root.iterdir() if p.is_dir()}
edges = collections.defaultdict(set)
for f in root.rglob('*.h*'):
    src = f.relative_to(root).parts[0]
    for inc in re.findall(r'#include\s+[<"]cuda/(\w+)/', f.read_text(errors='replace')):
        if inc in mods and inc != src:
            edges[src].add(inc)
print([(a, b) for a in sorted(edges) for b in sorted(edges[a]) if a < b and a in edges.get(b, ())])
PY
```

This prints `[]`.

## Recent Structural Normalization

- Legacy root directories `include/image`, `include/parallel`, `include/convolution`
  and their source counterparts moved under `include/cuda/image` and
  `include/cuda/algo`. Their APIs now use `cuda::image` / `cuda::algo` consistently.
- `include/cuda/algo/sort.h` became `sort_ops.h` and opened `cuda::algo` instead of
  the inconsistent `cuda::sort`.
- Root source directories `src/algo`, `src/memory`, `src/observability`, and
  `src/testing` moved to their mirrored `src/cuda/<module>` locations.
- `include/cuda/observability/logger.hpp` moved to
  `include/cuda/logging/logger.hpp`, removing the mixed namespace root from the
  observability directory.
- The unused NVBench glue header and the no-op `NOVA_ENABLE_NVBLOX` CMake option were
  removed.
- Earlier cleanup removed the original matrix-multiplication demo, the deprecated
  single-GPU attention shell, `production/algo_wrapper`, and test-only NVTX wrappers.
  Functional image/parallel/convolution APIs were moved rather than deleted.

## Error Handling

```cpp
// Throws on error with context from the device error contract
CUDA_CHECK(cudaMalloc(&ptr, size));

// Error categories are in nova::error
std::error_code ec = nova::error::make_error_code(err);

const auto& category = static_cast<const nova::error::timeout_error_category&>(nova::error::timeout_category());
std::string_view hint = category.recovery_hint(static_cast<int>(err));
```

## Thread Safety and Memory Model

- `cuda::memory::Buffer` is not thread-safe; synchronize externally.
- `cuda::memory::MemoryPool` and `DistributedMemoryPool` protect their per-device
  state as documented in their headers.
- Device memory is owned by RAII types (`Buffer`, `unique_ptr`, `KernelLauncher`,
  `Stream`); raw CUDA handles only appear at API boundaries.

## Build and Test Layout

- `CMakeLists.txt` builds the static `cuda_impl` library and the `Nova::cuda_impl`
  CMake package export, plus small dependency-isolated static libraries (`cuda_nccl`,
  `cuda_mpi`, `cuda_topology`, `cuda_multinode`, `cuda_checkpoint`, `cuda_comm`,
  `cuda_memory_error`, `cuda_preemption`) and INTERFACE targets (`cuda_memory`,
  `cuda_device`, `cuda_algo`, `cuda_api`).
- Examples, tests, and benchmarks are enabled by
  `NOVA_BUILD_TESTS_AND_BENCHMARKS=ON`.
- `tests/CMakeProperty.txt` builds the property/fix suite separately from the main
  GoogleTest binary.
- CI runs Ubuntu 26.04 and Windows 2022 with CUDA 13.3; formatting, markdown,
  documentation examples, and architecture-facing test gates are part of the
  testing-quality workflow.
