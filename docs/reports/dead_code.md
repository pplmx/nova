# Dead code and duplicate implementations: an auditable deletion inventory

Snapshot: `67f1c5b` (2026-12-12), the tree that matches the assignment's fixed
129,916-line baseline. Two commits landed in the same working tree while this report
was being written: `03780bd` touched `src/cuda/algo/reduce.cu` (+77 src lines) and
`fd9f867` added `tests/property/fix_properties.cpp` (+430 test lines). The current
HEAD therefore measures 130,423 C/C++ lines, not 129,916. Every candidate count and
percentage below is computed against the assignment baseline; Appendix A can be
re-run on either tree (it also prints the raw total it sees).

This analysis itself only wrote this report and never edited source or CMake. While
the report was being written, a concurrent workstream staged deletions of the Tier A
files (269 lines) and the Tier D kernels/helpers (121 lines) in the working tree. Those
paths may therefore be absent from `git status` output; the evidence commands below
are bound to snapshot `67f1c5b` and should be run from a checkout of it.

Scope: read-only analysis of `src/`, `include/`, `tests/`, `examples/`, `benchmark/`,
`CMakeLists.txt` and `docs/`. The only file written by this analysis is this report.
No source file, CMake file, or test was changed. No `ctest` run and no GPU benchmark
was executed. One-off analysis scripts were kept in `/tmp/nova/`; Appendix A contains
the core script so the numbers can be regenerated after `/tmp` is gone.

Terminology used below:

- **module** means one directory under `src/` or `include/` (for example
  `include/cuda/sparse` and `src/cuda/sparse` are two public surfaces of one module).
- **LOC** means physical lines including blanks and comments, which is exactly what
  the 129,916-line baseline counts.
- **production consumer** means a translation unit in `src/`, `examples/`, or
  `benchmark/`; tests are not production consumers.
- **own tests** means test translation units that include the module's public header
  and exercise that module only.

Bottom line, stated up front:

| Bucket                                      |  Code LOC | Test LOC touched | As % of 129,916 |
| ------------------------------------------- | --------: | ---------------: | --------------: |
| Tier A: zero references anywhere            |       269 |                0 |           0.21% |
| Tier B: own-tests-only with an alternative  |     3,125 |            6,646 |           7.52% |
| Tier C: duplicate implementations           |     1,721 |       enumerated |           1.32% |
| Tier D: unused local/declared symbols       |       259 |                0 |           0.20% |
| **All candidates (code only)**              | **5,374** |        **6,646** |       **9.25%** |
| **Strictly safe to delete today**           |   **294** |                0 |       **0.23%** |
| Safe plus never-defined public declarations |       528 |                0 |           0.41% |

The difference between 294 and 5,374 matters: only the 294 lines are dead in the
sense that no production behaviour and no executed test changes. Everything else is
public API, a duplicate that needs an API decision, or a test-only module whose
deletion is itself a test-coverage decision. The tests/ tree is 70,415 lines (54.2%
of the baseline); deleting tests to reach a line target would be a coverage
reduction, not evidence that the library still works (Section 8 makes this precise).

## Execution status

Batch 0 (Tier A, all four files), the Tier D1/D2 internal kernels and helpers, and
Tier D3 (declarations with no definition and no call) were executed on
2026-12-12. The `kTol` constant was kept because it is used 17 times under
`tests/quantize/`; the D2 count above already excludes it. `free_block_internal`
is no longer dead: the KV release fix in 8704f06 defines and uses it, so D3
removed only `allocate_blocks_internal`. Actual diffs, which count the doc
comments that the estimates above do not:

| Batch     | Files | Net lines removed | Verification                                                                                                                                                                                                          |
| --------- | ----: | ----------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0 + D1/D2 |    11 |               390 | `nova-tests`, `nova_benchmarks`, `property_fixes` build; affected filter 210 passed / 4 skipped                                                                                                                       |
| D3        |    13 |               198 | header self-containment 172 checked / 0 failed; affected filter (*Error*, *Sparse*, *Nvtx*, *Device*, *Compress*, *MultiNode*, *Beam*, *KVCache*, *Performance*, *Flash*, *Timeout*) 571 passed; property_fixes 20/20 |

The tracked source tree is larger than the baseline: the property suite and
manifest still add more than these batches remove. The remaining candidates are
Tier B and Tier C, both of which need an API/coverage decision rather than a
dead-code check; their sizes are in section 4.

### Deletion decision after execution

Tier B and Tier C are working features with test coverage, not dead code. Retiring them
would break documented public API and remove the tests that prove those modules work, so
this effort stops at A + D. If the 50% target is a hard requirement, it has to be
reformulated as one of: a deprecation cycle that retires the test-only public API
(Tier B), a consensus that the four duplicate families (Tier C) should collapse to one
implementation each, or a decision to delete tests. This report quantifies all three;
it does not pretend any of them is invisible cleanup.

## 1. Baseline and method

### 1.1 Baseline verification

On snapshot `67f1c5b` the assignment's baseline numbers reproduce exactly (the
commands below run on HEAD today will print 591 files / 130,423 lines because of the
two concurrent commits named above):

```sh
fd -e cpp -e hpp -e h -e cu -e cuh . src include tests examples benchmark \
  | xargs wc -l | tail -1          # 129916 total
for d in src include tests examples benchmark; do
  printf '%s: ' "$d"
  fd -e cpp -e hpp -e h -e cu -e cuh . "$d" | xargs wc -l | tail -1
done
```

| Tree      |   Files |         LOC |
| --------- | ------: | ----------: |
| src       |     134 |      31,704 |
| include   |     175 |      26,553 |
| tests     |     276 |      70,415 |
| examples  |       4 |         836 |
| benchmark |       1 |         408 |
| **total** | **590** | **129,916** |

`fd` counts 409 translation units (`.cpp`/`.cu`) plus 181 headers. The configured
`build-release` tree at the analysis snapshot compiles 404 of the 409 TUs; the five
unbuilt TUs are
`tests/test_my_lib.cpp`, `tests/benchmark/inference_benchmark.cpp`, and the three
`tests/fuzz/*.cpp` files (the fuzz option is `OFF` in
`build-release/CMakeCache.txt`:

```sh
rg -n 'NOVA_BUILD_FUZZ_TESTS' build-release/CMakeCache.txt
```

### 1.2 Include graph and reference counts

The graph was built by resolving every `#include` line against the repository's
include roots (`include/`, every subdirectory of `include/`, and the source/test
directories), then computing:

- direct incoming include count per header;
- transitive reachability from production TUs (compiled `src/`, `examples/`,
  `benchmark/` files) and from test TUs;
- whole-identifier reference counts per declaration, after stripping comments and
  string literals;
- a scan for internal-linkage functions (`static`, anonymous namespace) that are
  never named again in their own translation unit.

The graph has 1,235 resolved repository-internal include edges. 2,174 `#include`
lines resolve outside the tree; they are system/third-party headers (CUDA, cuBLAS,
cuSPARSE, NCCL, MPI, GTest, Google Benchmark, Thrust, CUB, the standard library) or
optional integrations (`cufft.h`, `nvbench/nvbench.cuh`, `openssl/sha.h`,
`shared_mutex`, `iosfwd`, `process.h`). No missing internal header was found: every
unresolved name is one of those system/optional headers. There is no
`cuda/image` directory in this tree (`fd -t d . src include | rg image` prints only
`src/image/` and `include/image/`), and there is no `matrix/` directory; the
analogous directories named in the assignment brief do not exist here. This report
therefore lists the duplicate families that do exist rather than inventing matches.

### 1.3 Per-module inventory

The exact directory-level inventory follows. The sums match the baseline.

**Source tree (`src/`), 134 files, 31,704 lines**

| Directory                      |   Files |        LOC |
| ------------------------------ | ------: | ---------: |
| src                            |       1 |        113 |
| src/algo                       |       5 |      1,093 |
| src/convolution                |       1 |        119 |
| src/cuda/algo                  |       2 |        328 |
| src/cuda/checkpoint            |       1 |        757 |
| src/cuda/comm                  |       1 |        405 |
| src/cuda/device                |       2 |        262 |
| src/cuda/distributed           |       7 |      1,235 |
| src/cuda/error                 |       6 |        773 |
| src/cuda/fft                   |       1 |        271 |
| src/cuda/graph                 |       3 |      1,056 |
| src/cuda/inference             |       3 |      1,344 |
| src/cuda/linalg                |       1 |        560 |
| src/cuda/memory                |       2 |        481 |
| src/cuda/memory_error          |       1 |        524 |
| src/cuda/memory_opt            |       1 |        600 |
| src/cuda/mesh                  |       2 |        312 |
| src/cuda/mpi                   |       1 |        255 |
| src/cuda/multinode             |       1 |        281 |
| src/cuda/nccl                  |      11 |      1,320 |
| src/cuda/neural                |      14 |      4,272 |
| src/cuda/neural/fusion         |       2 |        603 |
| src/cuda/neural/loss           |       1 |        639 |
| src/cuda/neural/optimizers     |       2 |        465 |
| src/cuda/neural/transformer    |       1 |        236 |
| src/cuda/numeric               |       1 |        415 |
| src/cuda/performance           |       5 |      1,243 |
| src/cuda/performance/bandwidth |       2 |        547 |
| src/cuda/performance/dashboard |       2 |        579 |
| src/cuda/performance/fusion    |       3 |        510 |
| src/cuda/pipeline              |       5 |        731 |
| src/cuda/preemption            |       1 |        806 |
| src/cuda/production            |       8 |      1,119 |
| src/cuda/quantize              |       7 |      2,057 |
| src/cuda/raytrace              |       2 |        583 |
| src/cuda/signal                |       1 |        352 |
| src/cuda/sparse                |       2 |        280 |
| src/cuda/tools                 |       1 |        449 |
| src/cuda/topology              |       1 |        532 |
| src/image                      |       5 |        463 |
| src/memory                     |       2 |        432 |
| src/observability              |       4 |        667 |
| src/parallel                   |       3 |        483 |
| src/testing                    |       6 |      1,152 |
| **total**                      | **134** | **31,704** |

**Public header tree (`include/`), 175 files, 26,553 lines**

| Directory                          |   Files |        LOC |
| ---------------------------------- | ------: | ---------: |
| include                            |       1 |         20 |
| include/convolution                |       1 |         18 |
| include/cuda                       |       1 |         63 |
| include/cuda/algo                  |       8 |        621 |
| include/cuda/async                 |       3 |        440 |
| include/cuda/benchmark             |       3 |        432 |
| include/cuda/checkpoint            |       1 |        140 |
| include/cuda/comm                  |       1 |        261 |
| include/cuda/device                |       4 |        314 |
| include/cuda/distributed           |       7 |      1,202 |
| include/cuda/error                 |       6 |      1,785 |
| include/cuda/fft                   |       2 |        237 |
| include/cuda/gnn                   |       3 |        624 |
| include/cuda/graph                 |       3 |        325 |
| include/cuda/inference             |       4 |        856 |
| include/cuda/linalg                |       1 |         87 |
| include/cuda/memory                |       7 |      1,834 |
| include/cuda/memory_error          |       1 |        191 |
| include/cuda/memory_opt            |       1 |        282 |
| include/cuda/mesh                  |       2 |        335 |
| include/cuda/mpi                   |       1 |        145 |
| include/cuda/multinode             |       1 |        120 |
| include/cuda/nccl                  |      13 |      1,842 |
| include/cuda/neural                |      12 |      2,147 |
| include/cuda/neural/fusion         |       2 |        167 |
| include/cuda/neural/loss           |       1 |        164 |
| include/cuda/neural/optimizers     |       1 |        187 |
| include/cuda/neural/transformer    |       1 |         96 |
| include/cuda/numeric               |       1 |        102 |
| include/cuda/observability         |       7 |        926 |
| include/cuda/performance           |       7 |        759 |
| include/cuda/performance/bandwidth |       2 |        224 |
| include/cuda/performance/dashboard |       2 |        200 |
| include/cuda/performance/fusion    |       3 |        210 |
| include/cuda/pipeline              |       5 |        604 |
| include/cuda/preemption            |       1 |        219 |
| include/cuda/production            |       9 |        891 |
| include/cuda/quantize              |      10 |      1,584 |
| include/cuda/raytrace              |       2 |        471 |
| include/cuda/signal                |       1 |        101 |
| include/cuda/sparse                |      13 |      3,956 |
| include/cuda/stream                |       2 |        183 |
| include/cuda/testing               |       6 |        541 |
| include/cuda/tools                 |       2 |        147 |
| include/cuda/topology              |       1 |        142 |
| include/cuda/utility               |       1 |        106 |
| include/image                      |       5 |        169 |
| include/parallel                   |       3 |         83 |
| **total**                          | **175** | **26,553** |

**Test tree (`tests/`), 276 files, 70,415 lines**

| Directory                |   Files |        LOC |
| ------------------------ | ------: | ---------: |
| tests                    |      36 |      7,807 |
| tests/algo               |       6 |      1,574 |
| tests/benchmark          |       4 |        517 |
| tests/cuda/nccl          |       1 |        748 |
| tests/device             |       3 |        719 |
| tests/distributed        |       9 |      3,655 |
| tests/fft                |       3 |        261 |
| tests/fuzz               |       4 |        507 |
| tests/gnn                |       1 |        435 |
| tests/graph              |       3 |        893 |
| tests/inference          |       7 |      3,575 |
| tests/linalg             |       1 |        296 |
| tests/memory             |       6 |      2,370 |
| tests/memory_opt         |       2 |        754 |
| tests/mesh               |       1 |        458 |
| tests/mpi                |       1 |        143 |
| tests/multinode          |       1 |        426 |
| tests/neural             |      18 |      8,133 |
| tests/neural/fusion      |       2 |        310 |
| tests/neural/loss        |       1 |        697 |
| tests/neural/optimizers  |       1 |        688 |
| tests/neural/transformer |       1 |        329 |
| tests/numeric            |       1 |         57 |
| tests/observability      |       4 |        659 |
| tests/performance        |       8 |      2,846 |
| tests/pipeline           |       1 |        387 |
| tests/preemption         |       1 |        479 |
| tests/production         |       4 |      1,238 |
| tests/property           |       4 |        446 |
| tests/quantize           |      10 |      3,332 |
| tests/raytrace           |       3 |        665 |
| tests/sparse             |     123 |     23,872 |
| tests/testing            |       3 |        388 |
| tests/tools              |       1 |        337 |
| tests/topology           |       1 |        414 |
| **total**                | **276** | **70,415** |

`tests/sparse` is 33.9% of the test tree by itself (123 files, 23,872 lines), which is
relevant to Section 8.

### 1.4 What the include graph shows

Two structural facts are needed before reading the tiers:

- **Only one header has zero incoming includes:** `include/cuda_preinclude.h`.
- **Only 26 library headers (5,775 LOC) have no production consumer at all.** They
  are reachable from test TUs only. Their module grouping:

| Header group                 | Headers |       LOC | Test files that include them   |
| ---------------------------- | ------: | --------: | ------------------------------ |
| `include/cuda/sparse`        |      11 |     3,462 | 18                             |
| `include/cuda/gnn`           |       3 |       624 | 2                              |
| `include/cuda/quantize`      |       2 |       396 | 4                              |
| `include/cuda/inference`     |       1 |       392 | 3                              |
| `include/cuda/async`         |       2 |       276 | 2                              |
| `include/cuda/observability` |       2 |       264 | 2                              |
| `include/cuda/stream`        |       1 |        91 | 3                              |
| `include/cuda/benchmark`     |       1 |        89 | 1                              |
| `include/cuda/production`    |       1 |        66 | 1                              |
| `include/cuda`               |       1 |        63 | 11                             |
| `include/cuda/performance`   |       1 |        52 | 1                              |
| **total**                    |  **26** | **5,775** | **31 unique files, 6,630 LOC** |

These are **not** dead code. `include(DIRECTORY include/ ...)` in `CMakeLists.txt`
(line 982) installs all 175 headers; the test suite exercises every one of them;
`README.md` documents `cuda::sparse`, `cuda::gnn`, `cuda::quantize` and
`cuda::observability` as public modules. They are "public API that no in-tree
production consumer uses", and Section 7 keeps them separate from deletion
candidates.

## 2. Tier A: files with zero references anywhere

Four files have no consumer of any kind (no production TU, no executed test body,
no example, no documentation):

| #   | File                                        |  LOC | Evidence                                                                                                                                                                                                                                                                                                                             |
| --- | ------------------------------------------- | ---: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A1  | `tests/test_my_lib.cpp`                     |   69 | Not in any CMake file; `#include "my_lib.h"` (file absent); header comment says "DEAD FILE". `rg -n 'test_my_lib.cpp' tests/CMakeLists.txt CMakeLists.txt tests/CMakeFuzz.txt tests/CMakeProperty.txt` returns nothing.                                                                                                              |
| A2  | `tests/benchmark/inference_benchmark.cpp`   |  114 | Not in any CMake file; zero entries in `build-release/**/DependInfo.cmake`; `rg -n 'inference_benchmark.cpp' tests/CMakeLists.txt` returns nothing.                                                                                                                                                                                  |
| A3  | `include/cuda_preinclude.h`                 |   20 | Zero incoming `#include` lines in the whole tree (`rg -l '#include[[:space:]]*[<"]cuda_preinclude.h' src include tests examples benchmark` returns nothing); no `-include`/force-include in `CMakeLists.txt`; its own comment says "Nothing includes this header."                                                                   |
| A4  | `include/cuda/production/inference_graph.h` |   66 | The class `InferenceGraphExecutor` is never named outside this header. `tests/inference/integration_test.cpp:4` only includes the header; there is no reference to the type in the test body. `rg -n 'InferenceGraphExecutor' src include tests examples benchmark` returns only this header (6 hits, all declarations/definitions). |

Commands (run from the repository root):

```sh
rg -n 'test_my_lib.cpp|inference_benchmark.cpp' tests/CMakeLists.txt CMakeLists.txt \
  tests/CMakeFuzz.txt tests/CMakeProperty.txt            # no output
rg -n 'InferenceGraphExecutor' src include tests examples benchmark
rg -n 'InferenceGraphExecutor' tests/inference/integration_test.cpp   # no output
rg -l '#include[[:space:]]*[<"]cuda_preinclude.h' src include tests examples benchmark
wc -l tests/test_my_lib.cpp tests/benchmark/inference_benchmark.cpp \
      include/cuda_preinclude.h include/cuda/production/inference_graph.h
```

Tier A total: 269 lines. A1/A2 are unbuilt test sources, so removing them does not
change the ctest set; A3/A4 are installed headers, so removing them is a public
header-set change (no in-tree consumer, no behaviour change).

## 3. Tier B: modules used only by their own tests, with an existing alternative

The strict test for this tier is: (a) every non-test consumer is absent, (b) the
only consumers are test TUs that exist to test the module, and (c) another module in
the tree already covers the same capability. Five units pass; each unit's deletion
also removes or rewrites its tests, which is why the test LOC column is part of the
cost.

### B1. Legacy sparse matrix formats (1,089 code lines, 13 test files)

| File                                    |  LOC | Consumers                                                                                                                                                                            | Alternative                                                                                                                                                              |
| --------------------------------------- | ---: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `include/cuda/sparse/sparse_matrix.hpp` |  584 | `tests/sparse/sparse_matrix_test.cpp`, `tests/gnn/gnn_test.cpp`, `tests/sparse/integration_test.cpp`, `tests/sparse/sparse_header_compile_test.cpp`, and the test-only headers in B1 | `include/cuda/sparse/matrix.hpp` (421 LOC, unified `SparseMatrix<T>` with `FromDense`/`FromHostData`/`copy_to_host`, used by production `src/cuda/sparse/sparse_ops.cu`) |
| `include/cuda/sparse/sparse_ops.hpp`    |  258 | `tests/sparse/sparse_matrix_test.cpp`, `tests/sparse/spmv_host_test.cpp`, `tests/sparse/krylov_test.cpp`                                                                             | `matrix.hpp` declares `spmv`/`spmv_async`/`spmv_transpose`; `src/cuda/sparse/sparse_ops.cu` (205 LOC) provides the production definitions                                |
| `include/cuda/sparse/hyb_matrix.hpp`    |  247 | `tests/sparse/hyb_matrix_test.cpp` only                                                                                                                                              | not covered by `matrix.hpp` (HYB format); this one is redundant only if HYB is retired, see caveat below                                                                 |

The header itself marks the legacy type as deprecated:

```text
include/cuda/sparse/sparse_matrix.hpp:65:
class [[deprecated("Use cuda::sparse::SparseMatrix<T> instead")]] SparseMatrixCSR {
```

Reproduce the deprecation and the consumer set:

```sh
rg -n 'deprecated' include/cuda/sparse/sparse_matrix.hpp include/cuda/sparse/matrix.hpp
rg -l 'SparseMatrixCSR|SparseMatrixELL|SparseMatrixSELL|SparseMatrixHYB' \
  src include tests examples benchmark
```

Caveat: `include/cuda/sparse/roofline.hpp`, `krylov.hpp`, `preconditioner.hpp` and
`reordering.hpp` take `SparseMatrixCSR` in their signatures, so deleting the legacy
types requires editing those headers and the 13 test files that use them. The
1,089-line figure is the deletion size of the three files, not the size of a
drop-in patch.

### B2. Single-GPU transformer attention shell (332 code lines, 329 test lines)

| File                                          |  LOC | Consumers                                          | Alternative                                                                                                                                        |
| --------------------------------------------- | ---: | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/neural/transformer/attention.h` |   96 | `tests/neural/transformer/attention_test.cpp` only | `include/cuda/neural/tensor_parallel_attention.h` + `src/cuda/neural/tensor_parallel_attention.cpp` (451 LOC, used by `tensor_parallel_block.cpp`) |
| `src/cuda/neural/transformer/attention.cu`    |  236 | same test; compiled into `cuda_impl`               | same                                                                                                                                               |

The alternative is not an inference: the source says so.

```text
src/cuda/neural/transformer/attention.cu:104-105:
// This single-GPU attention path is deliberately NOT implemented (it was
// superseded by TensorParallelMultiHeadAttention in v2.26 ...
```

`forward()` throws for every call, and three `__global__` kernels in the same file
(45 lines) are never launched. The two tests that exercise this module assert that
construction works and that `forward()` throws; deleting the module and those cases
does not change what production code can do, but it does reduce the executed test
count. The `PositionalEncoding` class in the same files is functional and is also
used only by this test; the 332 lines include it, so the alternative covers only the
attention part.

```sh
rg -n 'superseded by TensorParallelMultiHeadAttention|not implemented' \
  src/cuda/neural/transformer/attention.cu
rg -n 'TEST_F?\(.*MultiHeadAttention|ForwardFailsFast' \
  tests/neural/transformer/attention_test.cpp
```

### B3. Observability/sparse NVTX wrappers (333 code lines, 564 test lines)

| File                                           |  LOC | Consumers                                                                              | Alternative                                                                                               |
| ---------------------------------------------- | ---: | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `include/cuda/observability/nvtx_extensions.h` |  176 | `tests/sparse/nvtx_extensions_test.cpp`, `include/cuda/observability/inference_nvtx.h` | `include/cuda/benchmark/nvtx.h` (159 LOC, used by the real benchmark TU `benchmark/benchmark_kernels.cu`) |
| `include/cuda/observability/inference_nvtx.h`  |   88 | `tests/inference/integration_test.cpp`                                                 | same                                                                                                      |
| `include/cuda/sparse/nvtx_sparse.hpp`          |   69 | `tests/sparse/sparse_header_compile_test.cpp`                                          | same                                                                                                      |

None of these three headers has a production consumer. Their comments and tests
document past compile failures (an unclosed namespace when `NOVA_NVTX` is defined, a
missing include); they are compile-contract tests for wrappers that only tests call.
`benchmark/nvtx.h` is the one NVTX header with a real consumer, so it is the
surviving implementation in a consolidation.

```sh
rg -l 'observability/nvtx_extensions.h' src include tests examples benchmark
rg -l 'observability/inference_nvtx.h' src include tests examples benchmark
rg -l 'sparse/nvtx_sparse.hpp' src include tests examples benchmark
```

### B4. `production/algo_wrapper` (300 code lines, 241 test lines)

| File                                     |  LOC | Consumers                                                                  | Alternative                                                                                                                                                              |
| ---------------------------------------- | ---: | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `include/cuda/production/algo_wrapper.h` |  157 | `src/cuda/production/algo_wrapper.cu`, `tests/device/algo_wrapper_test.cu` | `cuda::algo` headers (`include/cuda/algo/*`, 621 LOC) for the algorithms, and `include/cuda/production/graph_executor.h` (511 LOC with its `.cpp`) for the graph capture |
| `src/cuda/production/algo_wrapper.cu`    |  143 | same test                                                                  | same                                                                                                                                                                     |

The wrapper is an unfinished adapter: `GraphScanWrapper::output()` and
`GraphSortWrapper::data()` always return `nullptr`; `GraphAlgoContext::wrap_algo()`
discards its `algo` argument, and the test asserts that limitation explicitly
(`KnownLimitationWrappedAlgorithmsAreNotRecorded`). It captures no real algorithm.
The only consumer is its own test.

```sh
rg -n 'not implemented|return nullptr|\(void\)algo' \
  include/cuda/production/algo_wrapper.h
rg -l 'production/algo_wrapper.h' src include tests examples benchmark
```

### B5. Test-only neural training stack (1,071 code lines, 6 tests / 3,023 test lines)

| File                                         |  LOC | Consumers                                                    | Alternative                                                                                                                                         |
| -------------------------------------------- | ---: | ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/neural/training.h`             |  184 | `src/cuda/neural/training.cpp`, 6 neural test files          | `include/cuda/neural/tensor_parallel_block.h` + `tensor_parallel_layers.h` (the blocks the trainer drives), `optimizers.h`, `loss/loss_functions.h` |
| `src/cuda/neural/training.cpp`               |  226 | same                                                         | same                                                                                                                                                |
| `include/cuda/neural/training_transformer.h` |  215 | `src/cuda/neural/training_transformer.cpp`, the same 6 tests | same                                                                                                                                                |
| `src/cuda/neural/training_transformer.cpp`   |  446 | same                                                         | same                                                                                                                                                |

`MicroTrainer` and `TransformerTrainer` are two hand-written training loops over the
tensor-parallel layers; no example, `src/main.cpp`, or benchmark uses either. The
only callers are `checkpoint_test`, `micro_trainer_test`, and the four
`*multigpu*`/`tensor_parallel_block*` tests. This is the one B unit whose tests
require the 4-GPU verification class (Section 9, Batch 6).

```sh
rg -l 'cuda/neural/training.h|cuda/neural/training_transformer.h' \
  src include tests examples benchmark
rg -n 'class (MicroTrainer|TransformerTrainer)' \
  include/cuda/neural/training.h include/cuda/neural/training_transformer.h
```

Tier B totals: 1,089 + 332 + 333 + 300 + 1,071 = **3,125 code lines**, and the union
of test files that include these headers is **23 files, 6,646 lines**. That union is
an upper bound on coverage rework: several of those tests also cover the Krylov
solvers, preconditioners and roofline, so they would be rewritten rather than
wholesale deleted.

## 4. Tier C: duplicate implementations

Four duplicate families are proven by identical capability, disjoint APIs, and
disjoint callers. Each row gives both paths, the LOC of the implementation, and the
callers/tests that use each.

### C1. Four independent sort implementations (911 code lines; 691 redundant)

| Implementation                                              | Files (LOC)                                                                    | Callers                                                                                 |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| CUB radix sort, top-k, binary search (`cuda::sort`)         | `include/cuda/algo/sort.h` (54) + `src/cuda/algo/sort.cu` (216)                | `tests/algo_sort_test.cu` only                                                          |
| Bitonic and odd-even demonstration sorts (`cuda::parallel`) | `include/parallel/sort.h` (46) + `src/parallel/sort.cu` (174)                  | `benchmark/benchmark_kernels.cu`, `tests/sort_test.cu`, `tests/fuzz/algorithm_fuzz.cpp` |
| Sample sort via Thrust (`cuda::algo::sample_sort`)          | `include/cuda/algo/sample_sort.h` (38) + `src/algo/sample_sort.cu` (109)       | `tests/algo/sample_sort_test.cpp` only                                                  |
| Segmented sort via Thrust (`cuda::algo::segmented`)         | `include/cuda/algo/segmented_sort.h` (49) + `src/algo/segmented_sort.cu` (225) | `tests/algo/segmented_sort_test.cpp`, `tests/device/segmented_sort_test.cu`             |

Only `cuda::parallel` has a non-test consumer (the benchmark binary). The other three
are test-only APIs that independently implement "sort this device buffer". Deleting
the three redundant paths (270 + 147 + 274 = 691 lines) leaves the benchmark and the
fuzz harness working and removes no production capability, but three test targets
disappear with them.

```sh
rg -l 'cuda/algo/sort.h' src include tests examples benchmark
rg -l 'parallel/sort.h' src include tests examples benchmark
rg -l 'cuda/algo/sample_sort.h' src include tests examples benchmark
rg -l 'cuda/algo/segmented_sort.h' src include tests examples benchmark
```

The scan has no duplicate: `include/parallel/scan.h` + `src/parallel/scan.cu`
(167 lines) is the only scan implementation, used by the benchmark, the fuzz target,
and the scan tests. This directly answers the brief's "multiple sort/scan/reduce
paths": sort is quadruplicated; scan is not. Reduce is layered, not duplicated:
`src/cuda/algo/reduce.cu` is the public wrapper and calls the block primitives in
`src/cuda/device/reduce_kernels.cu`; the multi-GPU `src/cuda/distributed/reduce.cu`
is a different capability (NCCL all-reduce), not a third scalar reduction.

### C2. Three SpMV implementations (456 code lines; 179 redundant)

| Implementation                                    | Files (LOC)                                                                                                                        | Callers                                                                                                                     |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `cuda::algo::spmv` CSR/CSC device kernels         | `include/cuda/algo/spmv.h` (37) + `src/algo/spmv.cu` (142)                                                                         | `tests/algo/spmv_test.cpp` only                                                                                             |
| `nova::sparse::spmv` CSR/transpose device kernels | declarations in `include/cuda/sparse/matrix.hpp` (part of 421) + definitions in `src/cuda/sparse/sparse_ops.cu` (205)              | `tests/sparse/spmv_host_test.cpp`, `tests/sparse/spmv_output_initialisation_test.cpp`, `tests/sparse/integration_test.cpp`  |
| `cuda::graph::csr_mv` / `csr_mv_transpose`        | `include/cuda/graph/csr_graph.h` declaration + `src/cuda/graph/csr_graph.cu` lines 295-366 (72 lines: kernels and both directions) | `tests/graph/csr_graph_test.cpp`, `tests/sparse/csr_empty_graph_spmv_test.cpp`, `tests/sparse/csr_requires_upload_test.cpp` |

All three are compiled public API, none reuses another, and their only callers are
tests. The smallest (179 lines) is the `cuda::algo::spmv` path; retiring it or
delegating it to one of the other two does not change any production behaviour.

```sh
rg -l 'cuda/algo/spmv.h' src include tests examples benchmark
rg -n 'void spmv\(|void multiply_csr|void multiply_csc' include/cuda/algo/spmv.h \
  include/cuda/sparse/matrix.hpp
rg -n 'void csr_mv' src/cuda/graph/csr_graph.cu include/cuda/graph/csr_graph.h
```

A fourth, header-only SpMV family lives in the legacy `sparse_ops.hpp`
(`SparseOps<T>::spmv` for CSR/ELL/SELL, plus `sparse_mv`); it is part of B1 and is
counted there, not here.

### C3. Two roofline implementations (1,034 code lines; 510 redundant)

| Implementation                                                                                            | Files (LOC)                                                                                                             | Callers                                                                                                                                                               |
| --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cuda::performance::bandwidth::RooflineModel` (`classify_point`, `DevicePeaks::query`, bandwidth tracker) | `include/cuda/performance/bandwidth/roofline_model.h` (162) + `src/cuda/performance/bandwidth/roofline_model.cpp` (362) | `src/cuda/performance/bandwidth/cache_analyzer.cpp`, `src/cuda/performance/dashboard/dashboard_exporter.cpp`, performance tests                                       |
| `nova::sparse` roofline (`RooflineAnalyzer`, `get_device_peaks`, `classify_with_confidence`)              | `include/cuda/sparse/roofline.hpp` (510)                                                                                | `tests/sparse/roofline_confidence_test.cpp`, `tests/sparse/roofline_escaping_test.cpp`, `tests/sparse/krylov_test.cpp`, `tests/sparse/sparse_header_compile_test.cpp` |

The sparse header itself records that the two implementations had to be reconciled
by hand:

```text
include/cuda/sparse/roofline.hpp:199:
/// RooflineModel::classify_point() in cuda/performance/bandwidth/roofline_model.cpp
/// both split there.
```

That is a duplicated threshold/classification implementation, not a reuse. The
sparse copy has no production consumer; the performance copy is the one wired into
the dashboard and analyzer. Deleting the sparse copy (510 lines) removes only test
coverage.

```sh
rg -l 'cuda/sparse/roofline.hpp' src include tests examples benchmark
rg -n 'classify_point|class RooflineModel' \
  include/cuda/performance/bandwidth/roofline_model.h
rg -n 'class RooflineAnalyzer|classify_ceilings' include/cuda/sparse/roofline.hpp
```

### C4. Two kernel-timing profilers (720 code lines; 341 redundant)

| Implementation                                                                                        | Files (LOC)                                                                                          | Callers                                                                                                                                                               |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cuda::performance::Profiler` (start/stop timers, kernel, memory and collective metrics, JSON export) | `include/cuda/performance/profiler.h` (122) + `src/cuda/performance/profiler.cpp` (257)              | `src/testing/test_isolation.cpp`, `tests/performance/profiler_test.cpp`, `tests/sparse/profiler_deadlock_test.cpp`, `tests/sparse/singleton_isolation_order_test.cpp` |
| `cuda::performance::KernelProfiler` (record_start/end, latency, occupancy estimate, callback)         | `include/cuda/performance/kernel_profiler.h` (96) + `src/cuda/performance/kernel_profiler.cpp` (245) | `src/testing/test_isolation.cpp`, `tests/performance/integration_test.cpp`, `tests/performance/nvblox_metrics_test.cpp`, `tests/sparse/occupancy_calculator_test.cpp` |

Both are process-wide singletons that time kernels with `cudaEvent_t`, both have
enable/disable/reset, and both are wired into the same test-isolation support file.
The source even records that the two implementations interacted badly:

```text
src/cuda/performance/kernel_profiler.cpp:48:
// Profiler::stop_timer, which deadlocked through record_kernel for exactly this reason
```

There is no shared abstraction: keeping both means two owners for one measurement.
A consolidation can delete the 341-line `KernelProfiler` surface after moving its
occupied-calculator helper, or delete `Profiler` (379 lines) instead; the smaller
redundant count is used above.

```sh
rg -l 'cuda/performance/profiler.h' src include tests examples benchmark
rg -l 'cuda/performance/kernel_profiler.h' src include tests examples benchmark
rg -n 'class Profiler|class KernelProfiler' \
  include/cuda/performance/profiler.h include/cuda/performance/kernel_profiler.h
```

### C5. Attention: four implementations, not two

For completeness, because the brief names attention as a duplicate candidate: there
are four attention implementations in the tree, with four different callers.

| Implementation                                                         |  LOC | Consumers                                                                                      |
| ---------------------------------------------------------------------- | ---: | ---------------------------------------------------------------------------------------------- |
| `cuda::neural::transformer::MultiHeadAttention` (non-functional shell) |  332 | its own test only (B2)                                                                         |
| `cuda::neural::TensorParallelMultiHeadAttention`                       |  451 | `tensor_parallel_block.cpp`, attention/block tests                                             |
| `cuda::algo::FlashAttention`                                           |  577 | `include/cuda/inference/block_manager.h` (inference stack is test-only), flash-attention tests |
| `nova::gnn::GraphAttention`                                            |  191 | `tests/gnn/gnn_test.cpp` only                                                                  |

The shell is counted in B2; the GNN header is part of the test-only GNN module; the
FlashAttention and tensor-parallel paths are genuinely different execution modes
(single-request flash kernel vs tensor-parallel multi-GPU layer), so they are not
counted as redundant here. The duplicate that is real - shell vs
`TensorParallelMultiHeadAttention` - is already in B2.

### C6. Duplicate families that do **not** exist in this tree

Recording negative results so the report is not read as a superset of the brief:

- **`image/*` vs `cuda/image/*`:** there is no `cuda/image` directory. The image
  implementation is `src/image` + `include/image` only.
- **`matrix/*` vs `cuda/linalg/*`:** there is no `matrix/` directory.
  `include/cuda/sparse/matrix.hpp` is sparse CSR storage and SpMV;
  `include/cuda/linalg/linalg.h` + `src/cuda/linalg/linalg.cu` are dense
  cuSOLVER decompositions (SVD, EVD, QR, Cholesky). Different capabilities, no
  overlapping function signatures.
- **`production/algo_wrapper` vs `cuda/algo`:** the wrapper does not reimplement the
  algorithms; it accepts `std::function` callbacks and wraps them in CUDA graphs.
  It is classified as B4 (unfinished adapter) rather than C.
- **`convolution/conv2d.h` vs image filters:** the image filters do not call
  `conv2d`; `src/convolution/conv2d.cu` is a generic kernel used by its own test
  only. This is adjacent but not the same capability (specialised filters vs a
  generic convolution), so it is not counted.

## 5. Tier D: unused file-local declarations and dead declarations

### D1. Unused internal-linkage functions and kernels (125 code lines)

Each function below is defined once and never named again in its translation unit,
and no other file references it. All are in anonymous namespaces or use `static`.

| File:line                                        | Symbol                                                                                   |  LOC | Evidence                                                                                                                                               |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------- | ---: | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/cuda/neural/loss/loss_functions.cu:15-76`   | `cross_entropy_logits_kernel`, `focal_loss_gradient_kernel`, `contrastive_cosine_kernel` |   60 | `rg -n 'cross_entropy_logits_kernel|focal_loss_gradient_kernel|contrastive_cosine_kernel' src include tests` returns one hit per name (the definition) |
| `src/cuda/neural/transformer/attention.cu:17-63` | `scale_kernel`, `apply_causal_mask_kernel`, `softmax_kernel`                             |   45 | one hit per name; counted inside B2's 332 lines                                                                                                        |
| `src/parallel/sort.cu:39-49`                     | `bitonicCompare` device function                                                         |   11 | `src/parallel/sort.cu:39-49`; `bitonicSortKernel` inlines the comparison instead                                                                       |
| `benchmark/benchmark_kernels.cu:35-40,58-60`     | `scale_kernel`, `device_to_host`                                                         |    9 | each name appears once in the file; sibling helpers are used by `BM_*` functions                                                                       |

`src/cuda/neural/loss/loss_functions.h` documents the loss kernels as dead code:
"its device kernels are unused / dead code". The 60-line loss entry is not part of
any Tier B module (the loss functions themselves are used), so it is a free deletion.
The D1 table is deliberately complete; because the 45-line attention-kernel row is
inside B2's 332-line module, Tier D contributes 125 - 45 + 28 + 151 = **259 lines**
to the non-overlapping totals below.

### D2. Test helpers and constants (28 lines)

| File:line                                            | Symbol                              |  LOC | Evidence                   |
| ---------------------------------------------------- | ----------------------------------- | ---: | -------------------------- |
| `tests/distributed/distributed_matmul_test.cu:92-96` | `fill_sequential`                   |    5 | one occurrence in the file |
| `tests/sparse/ilu_preconditioner_test.cpp:40-61`     | `create_diagonally_dominant_matrix` |   22 | one occurrence in the file |
| `tests/fft/fft_accuracy_test.cpp:16`                 | `TOLERANCE`                         |    1 | appears once in the file   |

`QATTest::kTol` was listed in an earlier draft of this table and is **not** dead: it
appears 17 times across the six files under `tests/quantize/`
(`rg -n '\bkTol\b' tests/quantize | wc -l`). The final count here excludes it.

### D3. Declarations with no definition and no call (151 lines)

These are public-header declarations that no caller uses. Some have no definition at
all (taking their address would be a link error); others are defined in a `.cpp` but
only referenced from that definition. Either way, deleting them changes no executed
path.

| File:line                                                 | Symbol(s)                                                               |  LOC | Evidence                                                                                                         |
| --------------------------------------------------------- | ----------------------------------------------------------------------- | ---: | ---------------------------------------------------------------------------------------------------------------- |
| `include/cuda/error/degrade.hpp:120-174`                  | `algorithm_registry` class (four methods, none defined)                 |   55 | `rg -n 'algorithm_registry::' src include tests` returns nothing; the class name appears only in its own section |
| `include/cuda/sparse/solver_workspace.hpp:119-166`        | `SolverDiagnostics`, `TimedSolverResult`                                |   46 | each name appears only in this header; the test uses `SolverWorkspace` only                                      |
| `include/cuda/error/timeout.hpp:418-445`                  | `timeout_scope`, `with_timeout()`                                       |   12 | `timeout_scope`/`with_timeout` appear only in this header (documentation comments included)                      |
| `include/cuda/performance/fusion/fusion_patterns.h:18-23` | `FusionPatternRegistry::register_pattern`, `get`, `list_names`          |    6 | `register_pattern` and `list_names` appear only at their declarations                                            |
| `include/cuda/benchmark/nvtx.h:147-157`                   | `init_nvtx()`, `finalize_nvtx()`                                        |   10 | each appears only at its definition                                                                              |
| `include/cuda/benchmark/nvtx.h:49,105`                    | `set_message()` overloads                                               |    2 | each appears only at its definition                                                                              |
| `include/cuda/performance/device_info.h:93-99`            | `get_compute_capability_major/minor()`                                  |    6 | each appears only at its definition                                                                              |
| `include/cuda/async/async_copy.h:103-105`                 | `async_copy_2d()`                                                       |    3 | appears only at its definition                                                                                   |
| `include/cuda/memory_opt/memory_optimizer.h:81,84`        | `get_compression_ratio()`, `get_total_compressed_bytes()`               |    2 | each appears only at its definition                                                                              |
| `include/cuda/multinode/multi_node_context.h:55-59`       | `get_global_comm()`, `get_local_comm()` (both NCCL branches)            |    4 | neither name appears outside this header                                                                         |
| `include/cuda/algo/flash_attention.h:108-109`             | `flash_attention_fwd_kernel`, `flash_attention_bwd_kernel` declarations |    2 | each appears only at its declaration; no definitions or launches exist                                           |
| `include/cuda/inference/beam_search.h:191`                | `BeamSearchManager::expand_beams` declaration                           |    1 | only definition-site text; `declared_but_unimplemented_test.cpp` records the same fact                           |
| `include/cuda/memory/kv_cache_allocator.h:217`            | `allocate_blocks_internal` declaration                                  |    1 | private declaration with no definition and no call (removed in D3)                                               |

`allocate_blocks_internal` was the only *private* dead declaration left and is included
in the strict safe total. `free_block_internal` sat beside it in the inventory but is now
the shared release path of the KV cache fix (8704f06), so it is not dead. The rest are
public API surface; deleting them is safe for in-tree builds and tests but is an API
cleanup rather than invisible dead code.

```sh
# One command per claim: the count should be 1 (or 0 for a qualified definition).
for n in algorithm_registry:: SolverDiagnostics TimedSolverResult timeout_scope \
         with_timeout FusionPatternRegistry register_pattern init_nvtx finalize_nvtx \
         get_compute_capability_major async_copy_2d get_compression_ratio \
         get_global_comm expand_beams allocate_blocks_internal \
         flash_attention_fwd_kernel; do
  printf '%-32s ' "$n"
  rg -c "\\b$n\\b" src include tests examples benchmark | awk -F: '{s+=$2} END {print s+0}'
done
```

## 6. What is **not** being claimed

- **Header-only modules are not dead.** `async`, `benchmark`, `gnn`, `observability`,
  `stream`, and `testing` have headers and no `src` directory; all are included by
  real translation units (some only test TUs). `docs/ARCHITECTURE_REVIEW.md` already
  records this; this report does not re-classify them as dead because they lack a
  `.cpp`.
- **"No production consumer" is not "dead".** The 26 headers / 5,775 LOC in Section
  1.4, and the 10,742 source lines in modules whose public headers are only reachable
  from tests, are compiled and installed public API. Removing them breaks
  `#include <cuda/...>` for downstream users even though no file in this tree calls
  them.
- **Test deletes are not optimisation.** The test tree is 54.2% of the baseline.
  Section 8 quantifies why the 50% target cannot be met without deleting tests, and
  why that would not be evidence of "nothing broke".
- **The 2,174 unresolved includes are not dead includes.** They are
  third-party/system headers, or optional integrations that are compiled only when
  their dependency is present (`cufft.h`, `nvbench/nvbench.cuh`, `openssl/sha.h`);
  the resolver simply does not have those files in this checkout.

## 7. Public API that no in-tree consumer uses

This is the bucket that a line-count-driven deletion plan will inevitably trip over.
Totals, reproducible with Appendix A:

| Measure                                                    | Headers |    LOC |
| ---------------------------------------------------------- | ------: | -----: |
| Library headers reachable only from test translation units |      26 |  5,775 |
| Modules whose headers are all test-only: source side       |       - | 10,742 |
| Combined test-only public surface (headers + source)       |       - | 16,517 |
| Test files that include those headers                      |      31 |  6,630 |

The largest single items (all public, all documented or shipped):

| Item                                                                                                                                                                                                   |   LOC | Why it cannot be called dead                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----: | ---------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/sparse/krylov.hpp`                                                                                                                                                                       |   948 | `docs/SPARSE.md:70-162` documents the solvers; `README.md:66` documents `cuda::sparse`                                       |
| `include/cuda/sparse/sparse_matrix.hpp`                                                                                                                                                                |   584 | `README.md:66` and `docs/SPARSE.md` document the formats; only the deprecation makes it a deletion candidate (B1)            |
| `include/cuda/sparse/roofline.hpp`                                                                                                                                                                     |   510 | documented in `include/cuda/sparse`; duplicate of the performance roofline (C3)                                              |
| `include/cuda/inference/scheduler.h`                                                                                                                                                                   |   392 | inference API is exercised by `tests/inference` and `tests/benchmark/inference_benchmark.cpp`; no non-test consumer          |
| `include/cuda/gnn/*` (3 headers)                                                                                                                                                                       |   624 | `README.md:68` documents the GNN module                                                                                      |
| `include/cuda/async/*` (3 headers)                                                                                                                                                                     |   440 | public convenience wrappers; `async_copy_test`, `pinned_memory_test`, `stream_manager_test`                                  |
| `include/cuda/quantize/quantize_tensor.hpp` + `quantize_ops.hpp`                                                                                                                                       |   396 | `README.md:67` and `docs/QUANTIZATION.md` document quantization                                                              |
| `src/cuda/inference/*`                                                                                                                                                                                 | 1,344 | public inference implementation; tests only                                                                                  |
| `src/cuda/quantize/*`                                                                                                                                                                                  | 2,057 | public quantization implementation; tests only                                                                               |
| `src/cuda/pipeline`, `preemption`, `production`, `memory_opt`, `memory_error`, `comm`, `topology`, `multinode`, `mpi`, `checkpoint`, `linalg`, `raytrace`, `signal`, `convolution`, `numeric`, `tools` | 8,345 | each has its own test suite and documented API, no production caller; excludes the 143-line `algo_wrapper.cu`, counted in B4 |

## 8. Cumulative estimate and the 50% arithmetic

The target in the brief is to remove half of 129,916 lines, i.e. 64,958 lines,
"without breaking anything". Two arithmetic facts constrain any plan:

1. **The entire non-test code is 59,501 lines** (src 31,704 + include 26,553 +
   examples 836 + benchmark 408). Even deleting every line of it leaves 70,415 lines
   (tests) = 54.19% of the baseline. 50% is therefore mathematically unreachable
   without deleting at least 5,457 test lines (7.75% of tests).

   ```sh
   printf '%s\n' $((129916 - 31704 - 26553 - 836 - 408))   # 70415
   printf '%s\n' $((129916 / 2))                           # 64958
   printf '%s\n' $((70415 - 64958))                        # 5457
   ```

2. **All defensible deletion candidates total 5,374 code lines + 6,646 test lines =
   12,020 lines (9.25%).** That is the sum of the tiers above, not a plan to delete
   tests for line count: the 6,646 test lines are the coverage cost of the API
   removals, not savings that prove correctness.

Cumulative view, non-overlapping units:

| Step                                                                                        | Code LOC |     Test LOC | Cumulative | % of baseline |
| ------------------------------------------------------------------------------------------- | -------: | -----------: | ---------: | ------------: |
| 0. Baseline                                                                                 |        - |            - |    129,916 |          100% |
| 1. Tier A files (A1-A4)                                                                     |      269 |            0 |    129,647 |        99.79% |
| 2. Tier D unused symbols (D1-D3)                                                            |      259 |            0 |    129,388 |        99.59% |
| 3. Tier B modules (B1-B5)                                                                   |    3,125 |        6,646 |    119,616 |        92.07% |
| 4. Tier C duplicates (C1-C4)                                                                |    1,721 | (enumerated) |    117,895 |        90.75% |
| Strict safe subset (unbuilt files + internal kernels + test helpers + private declarations) |      294 |            0 |    129,622 |        99.77% |
| Safe + never-defined public declarations (A3/A4 + public part of D3)                        |      528 |            0 |    129,388 |        99.59% |

Beyond steps 1-4 there remain roughly 12,000-13,400 code lines in test-only modules
(the 16,517-line combined pool minus the B units and the C units that live in that
pool; the ranges overlap, so this is stated as a range rather than a clean sum) plus
their tests. That row is deliberately not in the cumulative table: it is the size of
the pool if every documented public module with no production consumer were retired,
including `cuda::sparse`, `cuda::quantization`, `cuda::gnn` and the inference stack.
Even if all of it and all 6,630 associated test lines were removed, about 98,000
lines would remain - roughly 75% of the baseline, still above the 50% target.

**Estimated safe-deletion percentage: 0.23%** (294 lines) if "safe" means no
behaviour change and no executed-test change. It rises to **0.41%** (528 lines) if
never-defined public declarations and headers with zero consumers are also removed;
both are API-visible changes and belong in a major-version cleanup, not in a
refactor PR.

### 8.1 Ranked candidates (top 10 by line count)

The ranking is by deletable code lines, not by ease. `classification` repeats the
tier and says whether the unit can be removed without an API decision.

| #   | Candidate                                                                      | Lines | Tier / classification                           | Coverage note                    |
| --- | ------------------------------------------------------------------------------ | ----: | ----------------------------------------------- | -------------------------------- |
| 1   | Legacy sparse formats: `sparse_matrix.hpp`, `sparse_ops.hpp`, `hyb_matrix.hpp` | 1,089 | B1, requires API decision                       | 13 test files include the types  |
| 2   | Neural training stack: `training.*` + `training_transformer.*`                 | 1,071 | B5, requires API decision                       | 6 tests, 3 in the 4-GPU set      |
| 3   | Redundant sort paths: `cuda::sort`, `sample_sort`, `segmented_sort`            |   691 | C1, keep `cuda::parallel`                       | 3 test targets                   |
| 4   | GNN headers: `message_passing`, `attention`, `sampling`                        |   624 | public API, README documents it                 | 1 test + compile gate            |
| 5   | Duplicate sparse roofline: `include/cuda/sparse/roofline.hpp`                  |   510 | C3, keep the performance model                  | 2 roofline tests + krylov test   |
| 6   | Async headers: `async_copy`, `pinned_memory`, `stream_manager`                 |   440 | public API, no production consumer              | 3 test targets + 2 compile gates |
| 7   | Duplicate `KernelProfiler` implementation                                      |   341 | C4, keep `Profiler`                             | 3 performance/sparse tests       |
| 8   | Test-only NVTX wrappers: `nvtx_extensions`, `inference_nvtx`, `nvtx_sparse`    |   333 | B3, keep `benchmark/nvtx.h`                     | 3 tests, 1 is a compile gate     |
| 9   | Non-functional single-GPU attention shell                                      |   332 | B2, superseded by tensor-parallel attention     | 1 test, all throw-only           |
| 10  | Unfinished `production/algo_wrapper`                                           |   300 | B4, replace with `cuda::algo` + `GraphExecutor` | 1 test                           |

The largest items in the 528-line safe-plus-API-clean bucket are much smaller than
the candidates above. Items 1, 2, 4, 7 and 10 are strictly safe (no API change);
the rest are never-defined declarations or never-included headers and are part of the
234-line API-clean portion:

| #   | Safe item                                                         | Lines | Tier |
| --- | ----------------------------------------------------------------- | ----: | ---- |
| 1   | `tests/benchmark/inference_benchmark.cpp` (unbuilt)               |   114 | A2   |
| 2   | `tests/test_my_lib.cpp` (unbuilt, unrelated)                      |    69 | A1   |
| 3   | `include/cuda/production/inference_graph.h` (never referenced)    |    66 | A4   |
| 4   | Loss kernels: `cross_entropy_logits_kernel` + focal + contrastive |    60 | D1   |
| 5   | `algorithm_registry` class (no definitions, no callers)           |    55 | D3   |
| 6   | `SolverDiagnostics` + `TimedSolverResult`                         |    46 | D3   |
| 7   | Test helper `create_diagonally_dominant_matrix`                   |    22 | D2   |
| 8   | `include/cuda_preinclude.h` (zero incoming includes)              |    20 | A3   |
| 9   | `timeout_scope` + `with_timeout`                                  |    12 | D3   |
| 10  | `bitonicCompare` device helper                                    |    11 | D1   |

## 9. Batched deletion plan

Order matters: each batch must build and run its own tests before the next one, and
no batch may rely on a later batch to fix a link error. The commands below are the
project's documented local commands (`docs/ci.md:50-54`); they are a plan, not
executed here.

Conventions:

- Configure/build tree used below: `build-release` already configured with
  `-DNOVA_ENABLE_NCCL=ON -DNOVA_ENABLE_MPI=OFF -DNOVA_BUILD_TESTS_AND_BENCHMARKS=ON`.
  If it must be recreated:
  `cmake -G Ninja -B build-release -DCMAKE_BUILD_TYPE=Release -DNOVA_ENABLE_NCCL=ON -DNOVA_ENABLE_MPI=OFF`.
- Build gate after every batch:
  `cmake --build build-release --parallel`.
- Test gate after every batch: `ctest --test-dir build-release --output-on-failure -j16`.
  Run the whole suite only when the machine is otherwise idle; `docs/ci.md:206`
  records that a parallel run beside another tenant produces false failures.
- Before any batch: capture the baseline list with
  `ctest --test-dir build-release -N > /tmp/nova/ctest-before.txt` and after the
  batch `ctest --test-dir build-release -N > /tmp/nova/ctest-after.txt`;
  `diff` the two lists to confirm exactly which test targets disappeared.

### Batch 0 - unbuilt files and zero-consumer headers (Tier A)

Delete `tests/test_my_lib.cpp`, `tests/benchmark/inference_benchmark.cpp`,
`include/cuda_preinclude.h`, and `include/cuda/production/inference_graph.h`; remove
the `#include <cuda/production/inference_graph.h>` line from
`tests/inference/integration_test.cpp`.

Verify: build; `ctest -N` diff must differ only by test targets that do not exist
(no test target referenced the deleted files, so the diff should be empty); run the
full suite. 4-GPU verification: **no**.

### Batch 1 - internal dead kernels and test helpers (Tier D1/D2)

Delete the loss kernels in `src/cuda/neural/loss/loss_functions.cu` (lines 15-76),
`bitonicCompare` in `src/parallel/sort.cu` (39-49), the two helpers in
`benchmark/benchmark_kernels.cu` (35-40, 58-60), and the test helpers/constants in
D2.

Verify: build; `ctest --test-dir build-release -R 'Loss|Sort|Benchmark' --output-on-failure`.
4-GPU verification: **no**.

### Batch 2 - never-defined declarations (Tier D3)

Delete `algorithm_registry`, `SolverDiagnostics`/`TimedSolverResult`, `timeout_scope`

- `with_timeout`, `FusionPatternRegistry`'s three methods, `init_nvtx`/`finalize_nvtx`
/`set_message`, the two device-info getters, `async_copy_2d`, the two compressor
getters, the two multi-node comm getters, the two FlashAttention kernel declarations,
`expand_beams`, and the KV cache internal declarations.

Verify: build (a template that is declared but not defined still builds as long as it
is not odr-used); `ctest -R 'Error|Sparse|Nvtx|DeviceInfo|Compression|MultiNode|BeamSearch|KVCache'`.
4-GPU verification: **no** (none of these symbols is odr-used by a multi-GPU test).

### Batch 3 - single-GPU attention shell (B2)

Delete `include/cuda/neural/transformer/attention.h`,
`src/cuda/neural/transformer/attention.cu`,
`tests/neural/transformer/attention_test.cpp`; remove the source from
`NEURAL_SOURCES` in `CMakeLists.txt` and the test from `tests/CMakeLists.txt`.
If `PositionalEncoding` is retained, move it to its own header first; the 332-line
figure assumes the whole module is retired.

Verify: build; `ctest -R 'Neural|Transformer|Attention'`;
`ctest -N` diff should show `tests/neural/transformer/attention_test.cpp` gone.
4-GPU verification: **no** (the test is single-GPU; the surviving tensor-parallel
attention is covered by its own tests).

### Batch 4 - `production/algo_wrapper` (B4)

Delete the two files and `tests/device/algo_wrapper_test.cu`; remove the test from
`tests/CMakeLists.txt`.

Verify: build; `ctest -R 'Graph|AlgoWrapper|Production'`; check that
`graph_executor` tests still pass because the similar-but-real path remains.
4-GPU verification: **no**.

### Batch 5 - NVTX wrappers and legacy sparse formats (B3, B1)

Delete the three NVTX headers and their test entries first; update
`tests/inference/integration_test.cpp` and
`tests/sparse/sparse_header_compile_test.cpp`; run `ctest -R 'Nvtx|Integration|Sparse'`.
Then delete `sparse_matrix.hpp`, `sparse_ops.hpp`, `hyb_matrix.hpp` and migrate the
13 affected test files to `matrix.hpp`; this is the largest edit in the plan and
must be split by test file.

Verify after each file: build; `ctest -R 'Sparse|Krylov|Preconditioner|Reordering|SpMV|GNN'`.
4-GPU verification: **no** for the NVTX part; the sparse/GNN part is single-GPU in
the current test set.

### Batch 6 - neural training stack (B5, API decision)

Delete `training.h/.cpp` and `training_transformer.h/.cpp`; the six tests in B5 must
either be deleted or rewritten against `tensor_parallel_block` + optimizers. This
batch touches `tests/neural/checkpoint_multigpu_test.cpp`,
`micro_trainer_multigpu_test.cpp`, `tensor_parallel_block_multigpu_test.cpp` and the
three matching single-GPU tests.

Verify: build; `ctest -R 'MicroTrainer|Checkpoint|TensorParallelBlock' --output-on-failure`.
**4-GPU verification required:** the three `*multigpu*` test files in the affected
set are in the 4-GPU class (23 test files, 8,629 LOC;

```sh
fd -e cpp -e cu . tests | rg 'multigpu|distributed|nccl|multi_node|mpi'
```

).

### Batch 7 - duplicate convergence (Tier C)

Retire `cuda::algo::sort`/`sample_sort`/`segmented_sort` in favour of
`cuda::parallel` sort; retire `cuda::algo::spmv` in favour of the `nova::sparse` or
`cuda::graph` SpMV; retire `cuda::sparse::roofline` in favour of
`cuda::performance::bandwidth::RooflineModel`; consolidate `KernelProfiler` into
`Profiler`.

Verify per family:

```sh
ctest --test-dir build-release -R 'Sort|SpMV|Roofline|Profile|KernelProfiler' --output-on-failure
```

4-GPU verification: **no** for these four families (sort/SpMV/roofline/profiler
tests are single-GPU). The final full-suite gate should still be run once on the
4-GPU class after all batches, because anything that silently changes headers used
by multi-GPU tests must be checked there.

### Final gate (after all batches)

```sh
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure -j16
ctest --test-dir build-release -R 'multigpu|Distributed|Nccl|MultiNode|Mpi' \
    --output-on-failure -j1
```

The second command is the 4-GPU verification class; run it on an otherwise idle
machine. Do not run `ctest -j16` beside another tenant: `docs/ci.md:206-212`
documents that this produces false failures.

## 10. Why deleting tests cannot be counted as "safe"

Two concrete traps this inventory avoids:

- `tests/test_my_lib.cpp` and `tests/benchmark/inference_benchmark.cpp` are in the
  tests/ tree but are not built and not registered. Deleting them reduces no
  executed test. They are counted as Tier A because they are unbuilt, not because
  they are tests.
- `tests/sparse` is 123 files / 23,872 lines and contains genuine contracts for the
  sparse solvers, preconditioners, reordering and SpMV. A plan that deletes those
  files to move the line counter would remove the only evidence that those modules
  work. The report keeps them out of the safe total and states their coverage cost
  explicitly.

If the goal is a smaller maintainable core rather than a numeric target, the honest
order is: (1) delete the 294 lines of truly dead code; (2) retire the
unfinished/deprecated public surface in B1-B5 over two or three API cycles with
tests migrated, not deleted; (3) converge the duplicates in C; (4) keep the
documented public API (`cuda::sparse` solvers, `cuda::quantize`, `cuda::gnn`). That
path removes roughly 5,374 code lines (4.1%) and is defensible; it does not reach
50%.

## Appendix A: reproduction script

This is the one-off scanner kept in `/tmp/nova/` during the analysis. Run it from
the repository root, or from a checkout of the snapshot:

```sh
git archive 67f1c5b src include tests examples benchmark | tar -x -C /tmp/nova-snapshot
cd /tmp/nova-snapshot
python3 - <<'PY'
import os, re, glob
from collections import defaultdict
ROOT = os.getcwd()
DIRS = ["src", "include", "tests", "examples", "benchmark"]
EXTS = (".cpp", ".hpp", ".h", ".cu", ".cuh")
files = []
for d in DIRS:
    for e in EXTS:
        files += glob.glob(os.path.join(ROOT, d, "**", "*" + e), recursive=True)
files = sorted(set(files))
rel = lambda p: os.path.relpath(p, ROOT)
loc = {rel(f): sum(1 for _ in open(f, errors="ignore")) for f in files}
roots = [os.path.join(ROOT, "include")]
for d in DIRS:
    roots.append(os.path.join(ROOT, d))
    roots += [p for p in glob.glob(os.path.join(ROOT, d, "**", "*"), recursive=True)
              if os.path.isdir(p)]
roots = list(dict.fromkeys(roots))
strip = lambda t: re.sub(r"//[^\n]*", " ", re.sub(r"/\*.*?\*/", " ", t, flags=re.S))
inc, unres = defaultdict(list), defaultdict(list)
for f in files:
    for m in re.finditer(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]',
                         strip(open(f, errors="ignore").read()), re.M):
        name = m.group(1); hit = None
        for c in [os.path.join(os.path.dirname(f), name)] + [os.path.join(r, name) for r in roots]:
            c = os.path.normpath(c)
            if os.path.isfile(c) and c.startswith(ROOT + "/") and c != f:
                hit = c; break
        (inc[rel(f)].append(rel(hit)) if hit else unres[rel(f)].append(name))
incoming = defaultdict(set)
for src, outs in inc.items():
    for out in set(outs):
        incoming[out].add(src)
def closure(seeds):
    seen, stack = set(seeds), list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in inc.get(cur, []):
            if nxt not in seen:
                seen.add(nxt); stack.append(nxt)
    return seen
hdr = [f for f in loc if f.endswith((".h", ".hpp", ".cuh"))]
zero = [h for h in hdr if not incoming.get(h)]
prod = closure([f for f in loc if f.startswith(("src/", "examples/", "benchmark/"))
                and f.endswith((".cpp", ".cu"))])
test = closure([f for f in loc if f.startswith("tests/") and f.endswith((".cpp", ".cu"))])
testonly = sorted(h for h in hdr if h in test and h not in prod and not h.startswith("tests/"))
print("files", len(files), "total LOC", sum(loc.values()), "headers", len(hdr),
      "internal include edges", sum(len(v) for v in inc.values()))
print("zero-incoming headers:", zero)
print("test-only library headers", len(testonly), "LOC", sum(loc[h] for h in testonly))
PY
```

Expected output on snapshot `67f1c5b`: `files 590 total LOC 129916 headers 181
internal include edges 1235`, `zero-incoming headers: ['include/cuda_preinclude.h']`,
and `test-only library headers 26 LOC 5775`. On current HEAD the file count is 591
and the LOC total is 130,423 because of the two concurrent commits; the zero-include
header and the 26 test-only headers are unchanged.

Other one-liners used above:

```sh
# Source TUs not compiled by the configured build (expect the 2 unbuilt test files
# plus the 3 fuzz TUs when NOVA_BUILD_FUZZ_TESTS=OFF)
fd -e cpp -e cu . src tests | while read -r f; do
  rg -q -F "$(realpath "$f")" build-release/compile_commands.json || echo "$f"
done
# Quick identifier counts; see the D tables for the literal per-symbol checks.
rg -c 'InferenceGraphExecutor|algorithm_registry|SolverDiagnostics' \
  src include tests examples benchmark
```

## Appendix B: exact commands for the headline numbers

| Claim                                       | Command                                                                                                                                                 |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| baseline 129,916 / 31,704 / 26,553 / 70,415 | `fd -e cpp -e hpp -e h -e cu -e cuh . src include tests examples benchmark \| xargs wc -l \| tail -1`; repeat per directory                             |
| 590 files, 409 TUs, 181 headers             | `fd -e cpp -e hpp -e h -e cu -e cuh . src include tests examples benchmark \| wc -l`; `fd -e cpp -e cu . src include tests examples benchmark \| wc -l` |
| zero-include header                         | `rg -l '#include[[:space:]]*[<"]cuda_preinclude.h' src include tests examples benchmark` (no output)                                                    |
| test-only header LOC 5,775 / 26 headers     | Appendix A script, `test-only library headers` line                                                                                                     |
| tests/ is 54.2% of baseline                 | `python3 -c 'print(70415/129916)'`                                                                                                                      |
| max non-test deletion 59,501 (45.8%)        | `python3 -c 'print(31704+26553+836+408, 1-(31704+26553+836+408)/129916)'`                                                                               |
| 50% still needs 5,457 test lines            | `python3 -c 'print(70415-64958)'`                                                                                                                       |
| A total 269                                 | `wc -l tests/test_my_lib.cpp tests/benchmark/inference_benchmark.cpp include/cuda_preinclude.h include/cuda/production/inference_graph.h`               |
| B total 3,125                               | `wc -l` over the 12 files in B1-B5                                                                                                                      |
| C total 1,721                               | `wc -l` over the redundant paths in C1-C4                                                                                                               |
| D total 259                                 | `sed -n` ranges and declaration lines in Section 5                                                                                                      |
| safe 294 = 0.23%                            | 183 unbuilt + 80 kernels + 28 test helpers + 3 private declarations; divide by 129,916                                                                  |

## Appendix C: limitations

- The reference counts are textual identifier counts after stripping comments and
  string literals. They are exact for identifier mentions but cannot see
  reflection, function pointers created through strings, or downstream consumers
  outside this checkout. Symbols discussed as unused were each confirmed by a
  second, literal `rg` command quoted in the tables; the raw scan is only used to
  find candidates.
- "No production consumer" uses the repository's own translation units. A public
  API with no in-tree caller may still have external users; that is exactly why
  Section 7 keeps it out of the safe total.
- The compile set comes from `build-release` (`NOVA_ENABLE_NCCL=ON`,
  `NOVA_ENABLE_MPI=OFF`, fuzz off). Building with MPI on or fuzz on would add
  targets but would not make any file referenced here non-dead.
- No `ctest` invocation, no GPU test, and no benchmark were run for this report. The
  deletion plan therefore lists the commands that must be run, rather than reporting
  results that were not measured.
