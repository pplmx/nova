# Architecture Review

This document records the current structural state after the layout and dependency
cleanup. The canonical reference for layers, module names, and dependency rules is
[ARCHITECTURE.md](ARCHITECTURE.md).

## What was fixed

- **Legacy root modules moved into the module tree.** `include/image`,
  `include/parallel`, and `include/convolution` no longer exist; their headers and
  implementations now live under `include/cuda/image`, `include/cuda/algo`, and
  `src/cuda/image`, `src/cuda/algo`.
- **Source tree mirrors headers.** `src/algo`, `src/memory`, `src/observability`, and
  `src/testing` moved under `src/cuda/` with the matching module names.
- **Namespaces match their new modules.** Image APIs are `cuda::image`; scan,
  histogram, radix sort operations, convolution, and cuBLAS matmul are `cuda::algo`.
  The stale `cuda::sort` namespace was removed by renaming `algo/sort.h` to
  `algo/sort_ops.h`.
- **Mixed observability root removed.** Structured logging moved to
  `include/cuda/logging/logger.hpp` (namespace `nova::logging`); `observability`
  now contains only `cuda::observability` headers.
- **`device` no longer depends on `memory`.** `cuda::device::CublasContext` remains
  in `device`; `cuda::algo::matrixMultiply` was split into
  `cuda/algo/cublas_matmul.h` and `src/cuda/algo/cublas_matmul.cu`.
- **`distributed` and `nccl` are acyclic.** `ReductionOp` now lives in
  `cuda/nccl/nccl_types.h`; `cuda::distributed` re-exports it as an alias.
- **Dead integrations removed.** The unmaintained NVBench glue header and the unused
  `NOVA_ENABLE_NVBLOX` option were removed. Earlier cleanup already removed the
  matrix demo, the nonfunctional single-GPU attention shell, `production/algo_wrapper`,
  and test-only NVTX wrappers.
- **Legacy sparse and duplicate performance APIs removed.** `sparse_matrix.hpp`,
  `sparse_ops.hpp`, `hyb_matrix.hpp`, `roofline.hpp`, the algorithm SpMV, the
  parallel/sample/segmented sort backends, and `KernelProfiler` were deleted.
  `nova::sparse::SparseMatrix` is the single sparse matrix type, `sort_ops.h` owns
  sorting, `Profiler` owns timing, and `OccupancyCalculator` owns occupancy queries.
  The compatibility `NOVA_CHECK` macros, `ToSparseMatrix`, deprecated
  `count_reachable_components`, and the unused `MemoryPool::deallocate` byte-count
  parameter were removed.

The public-header module graph has **zero cycles**. `device` is a leaf depending
only on CUDA/error primitives; `memory` depends on `device`; `distributed` depends
on `nccl` (not the reverse).

## Intentionally retained

These were evaluated and kept rather than deleted:

- **Test-only-but-functional public modules** (`neural` training stack, `gnn`,
  `async`, `checkpoint`, `comm`, `preemption`): each has a coherent API and regression
  coverage; absence of an in-tree production caller is not proof of uselessness.
- **Image, parallel scan/histogram, and convolution**: functional capabilities with
  tests and an example; they were moved and namespace-normalized instead of removed.
- **Header-only modules** (`stream`, `async`, `benchmark`, `gnn`, `logging`,
  `utility`): templates/inline code intentionally have no `.cpp`.

## Remaining architectural risks

1. **Test layout is only partially mirrored.** Production headers/sources now mirror
   `include/cuda/<module>` and `src/cuda/<module>`, while test sources still include
   loose root-level files alongside `tests/<module>` directories.
2. **Large monolithic CMakeLists.txt.** Module boundaries are clear in the tree, but
   source lists and target wiring still live in one top-level CMake file. Splitting
   that is a build-system change best done separately from API cleanup.

## Verification

```sh
cmake -G Ninja -B build-ninja -DNOVA_ENABLE_NCCL=OFF
cmake --build build-ninja --parallel
ctest --test-dir build-ninja --output-on-failure -j16
python3 scripts/check_doc_examples.py --strict
python3 scripts/check_doc_links.py
python3 scripts/check_doc_members.py
```

The module dependency check in [ARCHITECTURE.md](ARCHITECTURE.md) prints `[]` for
cycles after this cleanup.
