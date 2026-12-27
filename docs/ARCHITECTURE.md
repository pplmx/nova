# Nova Architecture

Nova is a C++23 host / C++20 device library for CUDA 13.3+, organized by feature
module. Public headers live under `include/cuda/<module>/` and implementations
mirror them under `src/cuda/<module>/`; header-only modules have no source
directory.

## Namespace and Directory Rules

- `include/` is the only public include root: `#include <cuda/<module>/<header>>`.
- `cuda::<module>` is used for GPU-runtime, device-facing, and execution primitives.
- `nova::<module>` is used for higher-level domain modules.
- The directory name under `include/cuda/` matches the last namespace component
  (`include/cuda/logging/logger.hpp` declares `nova::logging`, for example).

`cuda::*` modules: `algo`, `async`, `benchmark`, `device`, `distributed`, `fft`,
`graph`, `image`, `inference`, `linalg`, `memory`, `memory_opt`, `mesh`, `mpi`,
`multinode`, `nccl`, `neural`, `numeric`, `observability`, `performance`, `pipeline`,
`production`, `raytrace`, `signal`, `stream`, `testing`, `tools`, `topology`, `utility`.

`nova::*` modules: `checkpoint`, `comm`, `error`, `gnn`, `logging`, `memory_error`,
`preemption`, `quantize`, `sparse`.

## Module Catalog

| Group        | Modules                                                           | Role                                                                                    |
| ------------ | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| Core runtime | `memory`, `device`, `stream`, `async`                             | Buffers, pools, kernels, streams, pinned/async transfers                                |
| Core runtime | `error`, `memory_error`, `logging`, `observability`, `utility`    | Error/retry/timeout support, memory errors, logging, metrics/timeline, shared utilities |
| Algorithms   | `algo`, `image`, `fft`, `linalg`, `numeric`, `signal`, `raytrace` | Parallel primitives, image/signal kernels, FFT, linear algebra, raytracing              |
| Domain       | `sparse`, `quantize`, `gnn`, `graph`, `neural`                    | Sparse CSR solvers, quantization, graph/GNN, neural layers and training                 |
| Inference    | `inference`, `pipeline`, `preemption`, `checkpoint`, `comm`       | KV cache, schedulers, pipelines, preemption, checkpointing, communication recovery      |
| Distributed  | `distributed`, `nccl`, `mpi`, `mesh`, `multinode`, `topology`     | Collectives, communicator lifecycle, peer access, multi-node/topology                   |
| Production   | `production`                                                      | Graph executor, persistence, health metrics, priority streams, error injection          |
| Tooling      | `performance`, `benchmark`, `testing`, `tools`                    | Profiling, occupancy, roofline/bandwidth/fusion/dashboard, benchmarks, test utilities   |

## Dependency Rules

1. `device` depends only on CUDA/error primitives; it does not include `memory`.
2. `memory` may use `device/error.h`; the dependency is one-way (`memory -> device`).
3. `distributed` builds on `nccl`; shared NCCL types live in `cuda/nccl/nccl_types.h`.
4. Higher-level tooling may observe lower layers; lower layers must not include tooling.
5. Cross-module include cycles are forbidden.

## Error and Memory Model

- Use `CUDA_CHECK`/`CUBLAS_CHECK` from the device headers for runtime errors; error
  categories and timeout/retry helpers live in `nova::error`.
- `cuda::memory::Buffer` owns device memory and is move-only; it is not thread-safe.
  `cuda::memory::StreamBuffer` provides stream-ordered scratch storage using
  `cudaMallocAsync`/`cudaFreeAsync` so per-call temporaries do not implicitly synchronize
  the host on destruction.
- `MemoryPool` and `DistributedMemoryPool` synchronize their internal state as
  documented in their headers; raw CUDA handles appear only at API boundaries.

## Build Layout

`CMakeLists.txt` builds the `cuda_impl` static library and the `Nova::cuda_impl`
package target, dependency-isolated support libraries (`cuda_nccl`, `cuda_mpi`,
`cuda_topology`, `cuda_multinode`, `cuda_checkpoint`, `cuda_comm`,
`cuda_memory_error`, `cuda_preemption`), and interface targets (`cuda_memory`,
`cuda_device`, `cuda_algo`, `cuda_api`). Examples, tests, benchmarks, and property
tools are enabled by `NOVA_BUILD_TESTS_AND_BENCHMARKS=ON`.
