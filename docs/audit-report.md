# Nova Audit Fix Report

- Date: 2026-12-27
- Baseline: `056c15ed`
- Fix range: `3b3fe7ce` through `2b57f91e` (15 commits), plus follow-ups `7f7b988d` through `6f56d28a` (7 commits), `063e081e` through `3d691b9f`, `f5519aecba` through `024d9962b9`, `4763e6e47e`, `7e2ec9cdf0`, `5cf6011743`, `990457018c`, `43a56c2d44`, `e43b9b17`, `666c7365`, `7d133bc4`, `14751958`, `b1484998`, `12d7b829`, and `a51923e0`
- Scope: correctness, memory and stream safety, numerical edge cases, validation, and regression coverage across the Nova CUDA modules

## Executive Summary

This audit pass focused on hidden correctness defects, resource-lifecycle bugs, thread-safety
races, and insecure input handling rather than on feature work. The fixes are split into
logical commits by subsystem so each change can be reviewed and reverted independently.

The most important findings were:

- A cached reduce workspace could silently alias caller input after `cudaDeviceReset()`,
  causing `reduce_max()` to overwrite input and subsequent `reduce_min()` to return the
  wrong value.
- Several high-level modules accepted invalid shapes, pointers, or empty inputs without
  rejecting them before launching kernels.
- Calibration and loss math had edge-case errors around FP8 E5M2 special values, IEEE half
  conversion, asymmetric zero points, label smoothing, and contrastive-loss stability.
- Several asynchronous paths released buffers before stream work completed or relied on
  the caller's device without restoring it.
- Multiple shared caches and metrics were mutated without synchronization.

## Verification

Environment used for local validation:

- Linux, NVIDIA A100-SXM4-80GB, CUDA 12.9 (`V12.9.86`)
- CMake build type: `Debug`
- Build options: `NOVA_ENABLE_NCCL=OFF`, `NOVA_ENABLE_MPI=OFF`
- Runtime device selection: `CUDA_VISIBLE_DEVICES=0`

Commands and results after the final semantic fix:

- `cmake --build build --target nova-tests -j32`: passed.
- `CUDA_VISIBLE_DEVICES=0 ./build/bin/nova-tests --gtest_brief=1`:
    - 2893 tests from 398 test suites
    - 2790 passed, 103 skipped, 0 failed
    - repeated twice after the reduce fix; both runs exited 0; a follow-up re-run on a
      free GPU after the bounded-pool fix also passed with the same counts.
- `cmake --build build --target property_fixes -j32`: passed.
- `./build/bin/property_fixes`:
    - 399/399 properties passed
    - Manifest: 401/544 fix commits and 401/447 product defects mapped to an
      executable property
- `git diff --check` and clang-format checks passed before the commits were created.
- After the final formatting pass, `cmake --build build --target nova-tests -j32` passed
  again.

## Commit Overview

| Commit     | Area                            | Main change                                                          |
| ---------- | ------------------------------- | -------------------------------------------------------------------- |
| `3b3fe7ce` | error, async                    | Owned error strings, synchronized degradation state, stream priority |
| `8297787b` | memory, memory_error            | Buffer bounds, KV cache compaction, device-aware pools               |
| `a339c2c5` | memory_opt                      | Fair reader/writer scheduling in memory optimizer                    |
| `a0e86ccf` | quantize                        | FP8/half conversion, calibration, quantized matmul validation        |
| `b79f6b60` | neural                          | Loss math, training validation, optimizers, fusion, cuBLAS safety    |
| `5cf808ad` | gnn                             | Sparse attention storage, sampling validation                        |
| `243ab88b` | distributed, mesh, multinode    | Stream ordering, device restoration, peer access, multi-node context |
| `b91970ab` | checkpoint, inference           | Checkpoint integrity, block manager locking, beam prefix reuse       |
| `c127c589` | production, performance         | Error injection, health metrics, graph buffers, autotuner locks      |
| `881ffe5e` | algo (reduce)                   | Context-reset-safe reduce workspace and regression test              |
| `daf58db3` | raytrace                        | BVH SAH partitioning and traversal stack correctness                 |
| `651f3af7` | sparse                          | Krylov preconditioning and convergence criteria                      |
| `9d542f29` | algo, graph                     | Input validation, CUB checks, stream synchronization, result resets  |
| `ef96f949` | image, fft, numeric             | Image ownership, per-channel morphology, FFT stream binding          |
| `2b57f91e` | async, utility header contracts | Pinned-memory and CSV quoting documentation alignment                |

## Detailed Findings and Fixes

### Error Reporting, Timeout and Degradation

Files: `include/cuda/error/`, `src/cuda/error/`, `include/cuda/async/stream_manager.h`

- `message()` for CUDA and cuBLAS errors now returns an owned `std::string` instead of a
  view into a fixed thread-local buffer. This removes truncation and dangling-view risks;
  error helpers no longer claim `noexcept` where formatting may allocate.
- `degradation_manager` protects quality thresholds and degradation state with a mutex and
  invokes quality callbacks after releasing the lock, preventing races and re-entrant
  deadlocks.
- `timeout` treats a zero operation duration as a request for the configured default
  timeout instead of an immediately expired interval.
- Stream priority caching clamps the requested priority before lookup, publishes the
  priority-to-index map only after the stream vector grows, and computes the priority range
  with 64-bit arithmetic to avoid overflow.

### Memory Safety, KV Cache and Pools

Files: `include/cuda/memory/`, `src/cuda/memory/`, `src/cuda/memory_error/`

- `Buffer::copy_from()` and `Buffer::copy_to()` validate element counts; `MemoryPool` and
  its scoped helpers check byte-size multiplication overflow.
- `MemoryPool` growth rolls back correctly when the device copy or free fails.
- `KVCacheAllocator` now checks block-count and prefill-chunk arithmetic for overflow,
  preserves live ownership when releasing shared block references, moves device slot data
  during compaction with cycle handling, and resets block metadata after compaction and
  clear operations. Sink-block snapshots and L2 persistence updates are synchronized.
- `DistributedMemoryPool` restores the caller's device on every allocation, release, clear,
  availability, and device-switch path using RAII; allocations run on the owning device and
  available memory counts only unallocated pool capacity.
- Memory error classification no longer treats `cudaErrorLaunchOutOfResources` as an
  out-of-memory condition; degradation state is synchronized.

### Memory Optimizer Fairness

Files: `include/cuda/memory_opt/`, `src/cuda/memory_opt/`

- `MemoryDefragmenter` uses a shared mutex with a pending-writer counter, and readers yield
  while a writer is waiting. This fixes starvation where a tight reader loop could block
  registration, unregistration, or defragmentation indefinitely.
- Pending writers are tracked by an RAII guard that releases the lock before clearing the
  counter.
- `MemoryOptimizationManager` configuration and statistics are mutex-protected.

### Quantization, FP8 and Calibration

Files: `include/cuda/quantize/`, `src/cuda/quantize/`, `tests/quantize/`

- E5M2 `MIN_NORMAL` is corrected to `2^-14`; all exponent-all-ones patterns now decode as
  infinity or NaN as appropriate.
- IEEE half conversion handles subnormals, round-to-nearest-even, NaN, infinity, and
  signed zero. INT8 dequantization includes `zero_point`.
- Calibration fixes cover MSE device pointers, per-channel strided bucket selection,
  two-sided histogram quantiles, asymmetric zero-point semantics, and preserving injectable
  `cudaMemset`/stream-synchronization ordering. Benchmark and calibration paths support
  E5M2 and release device buffers through RAII.
- `compute_minmax` handles empty input, mixed device/host output pointers, failed pointer
  queries, and supplied-stream synchronization. Histogram build checks pointer queries and
  reports asynchronous clear/launch failures.
- Quantized matmul and mixed-precision entry points validate dimensions, pointers, and
  input lengths and accumulate in 64-bit integers.
- Added tests cover float16 edge cases, E5M2 bit patterns, device-backed MSE calibration,
  and strided per-channel calibration.

### Neural Networks, Losses and Optimizers

Files: `include/cuda/neural/`, `src/cuda/neural/`, `tests/neural/loss/`

- Cross-entropy label smoothing is implemented consistently in forward, device, and
  backward paths with input validation. Contrastive loss uses per-anchor stable InfoNCE
  and rejects NaN inputs. Focal and cross-entropy losses validate pointers and check
  overflow; accuracy scratch is released on every path.
- Training and transformer training validate targets and compute loss before backward and
  optimizer steps.
- SyncBatchNorm backward drains local scratch and checks launch failures while preserving
  the existing contract that allows backward directly from mutable saved statistics.
- Optimizer buffer allocation is exception-safe, `copy_moments_from()` commits through a
  temporary buffer, and gradient-norm scratch is released after stream synchronization.
- `FusedLayerNormSoftmax` validates hidden size and epsilon, keeps scratch alive on the
  caller stream without a host drain, and guards fusion eligibility overflow.
- The default global cuBLAS handle serializes stream binding and GEMM; caller-provided
  handles remain unlocked.
- Added tests cover label smoothing and per-anchor contrastive behavior.

### GNN Attention and Sampling

Files: `include/cuda/gnn/`

- Attention computes weights per sparse row instead of materializing a quadratic score
  matrix, and normalizes negative score sums with a nonzero guard.
- k-hop sampling deduplicates seeds and frontier nodes with a hash set, checks neighbor
  bounds, and stops expansion when the frontier is empty.

### Distributed, Mesh and Multi-Node

Files: `include/cuda/distributed/`, `src/cuda/distributed/`, `include/cuda/mesh/`,
`src/cuda/mesh/`, `src/cuda/multinode/`, `src/cuda/nccl/`

- The NCCL barrier dummy buffer uses stream-ordered `cudaMallocAsync`/`cudaFreeAsync`, so
  memory stays valid until the asynchronous all-reduce completes.
- Sequence-parallel paths validate local K/V sizes, ring ranks, and communicator sizes,
  and use asynchronous device-to-device copies on the caller stream.
- Peer copy selects the target device before copying, uses `cudaMemcpyPeerAsync` for
  multi-GPU pairs, synchronizes peer-pair bookkeeping, and queries peer availability
  through `DeviceMesh`. `DeviceMesh` bounds-checks peer queries before self-access and
  clears failed capability queries.
- Mesh stream helpers restore the caller's device around synchronize and event waits.
- Multi-GPU distributed matmul threads the caller/context stream through seed, GEMM,
  all-gather, and final copy operations and synchronizes before returning; `matmul_async`
  forwards its stream.
- `MultiNodeContext::get_instance()` is thread-safe, checks `world_size % local_size == 0`,
  avoids selecting an unavailable local rank when NCCL is disabled, and supports
  single-communicator hierarchical all-reduce with global stream synchronization.

### Checkpoint and Inference

Files: `src/cuda/checkpoint/`, `src/cuda/inference/`,
`tests/sparse/checkpoint_manager_test.cpp`

- Missing, unreadable, or empty checkpoint manifests no longer bypass checksum validation.
  Decoded tensor sets are checked strictly for count and checksum, manifest parsing
  exceptions return failure, and checkpoint rotation updates `latest_checkpoint_path` to the
  highest surviving checkpoint.
- `BlockManager` uses an exclusive lock for forwarding state and events, bounds device
  block-table updates with `size_t` offsets, and checks constructor length overflow.
- Beam search reuses fork prefixes using the full hypothesis length so prompt KV blocks
  are retained.
- Added tests cover missing manifests and out-of-order rotation loading.

### Production Runtime and Performance Caches

Files: `include/cuda/production/`, `src/cuda/production/`,
`src/cuda/performance/autotuner.cpp`

- `ErrorInjector` synchronizes configuration and RNG access; health metrics use atomic
  counters and clear CUDA error state after failed device or memory queries.
- Memory-node release failure preserves allocations and accounting. `ScopedGraphBuffer`
  destructors and move assignment avoid terminating on free errors.
- Priority stream construction clears sticky CUDA errors while preserving the documented
  lazy-failure behavior.
- Autotuner cache persistence is mutex-protected so saving results and destruction cannot
  race `cached_results_`.

### Reduce Workspace Across Context Resets

This was the final code fix in the audit pass (commit `881ffe5e`).

Files: `src/cuda/algo/reduce.cu`, `tests/testing/robustness_test.cpp`

- Symptoms: `DevicePointerContractTest.ReduceMaxAndMinAgreeOnTheSameDeviceData` returned
  `0` instead of `-5`, and
  `ReduceNanSemanticsTest.OneNanAmongRealValuesStillSumsToNanButIsIgnoredByMax` returned
  `2` instead of `1`. Both wrong values matched the last input element, and both tests
  passed when run alone, pointing to cross-test state corruption rather than bad reduction
  math.
- Root cause: the thread-local reduce workspace was allocated with `cudaMalloc` and cached
  across calls. `TestIsolationTest.ExecuteIsolated` calls `cudaDeviceReset()`, which
  destroyed the cached allocation; a later caller `Buffer` allocation then reused the same
  device address. `cudaPointerGetAttributes()` considered that address valid, so the
  reduction kernel's partial-output store aliased the caller's input buffer.
  `reduce_max()` wrote its result into `input[0]`, so the following `reduce_min()` ran on
  mutated input and returned the last element. The same mechanism could corrupt any
  reduction input after a context reset.
- Fix: allocate partial-result workspaces with stream-ordered `cudaMallocAsync`, whose
  blocks survive `cudaDeviceReset()` without being destroyed or aliasing new caller
  allocations, and recycle them through a process-wide per-device pool. Each reduction
  acquires a lease and returns it after the synchronous host copy; exception paths release
  the block asynchronously instead of returning a potentially in-flight buffer. The pool
  caches at most one idle block per device and frees extra blocks with `cudaFreeAsync`,
  avoiding per-thread accumulation when short-lived threads call reductions and preventing
  repeated context resets from multiplying cached allocations. Static destruction performs
  no CUDA calls; the retained cache is one `MAX_REDUCE_BLOCKS * sizeof(T)` block per device.
- Regression coverage: `TestIsolationTest.ReduceWorksAfterIsolatedContextReset` warms the
  old allocation layout in one isolated context, resets the context, allocates 16 candidate
  input buffers to cover the small-block slots an old `cudaMalloc` workspace could occupy,
  and checks both `reduce_max()`/`reduce_min()` results and complete input readback after
  every reduction. The pre-fix implementation fails this test (`min=2`, input element 0
  becomes `2`), while the fixed implementation passes. The focused reset suite passed 5
  consecutive runs, the full suite passed 2790/103/0 after the corrected fix, and
  `property_fixes` passed 399/399 properties.

### Raytracing BVH

Files: `include/cuda/raytrace/`, `src/cuda/raytrace/`, `tests/raytrace/`

- Sphere intersection respects the ray's `t_max` interval.
- BVH SAH right-suffix bounds and left-side accumulation are corrected, and the
  two-pointer partition detects swaps and makes progress.
- Traversal uses a dynamic stack instead of a fixed 64-entry array, avoiding silent branch
  loss on deep trees. The traversal test now checks actual pruning instead of a stale
  node-count constant.

### Sparse Solvers and Preconditioners

Files: `include/cuda/sparse/`

- GMRES applies right preconditioning consistently, including restarted solution updates,
  and the preconditioned SpMV call compiles correctly.
- BiCGSTAB applies preconditioning and reports the correct iteration count.
- Solvers share absolute-or-relative convergence checks, treat only exact zero
  right-hand sides as trivial, report restart residuals, and guard BiCGSTAB against omega
  breakdown. The preconditioner is re-factored for each solve because the matrix may
  change.
- `JacobiPreconditioner::apply()` validates input size; the preconditioner usage example
  was updated.

### Algorithms and Graph Operations

Files: `src/cuda/algo/`, `src/cuda/graph/`

- FlashAttention validates geometry and dropout rate, checks element/workspace overflow,
  synchronizes before host reads, respects caller `softmax_lse` length, advances per-head
  dropout RNG, and handles rate `1.0` safely.
- Sort and top-k operations check CUB call statuses, initialize indices through a host
  vector, and synchronize the stream before reading results. The missing
  `exclusiveScanOptimized` float instantiation is exported.
- SSSP rejects empty graphs, invalid sources, null distances, and malformed CSR arrays.
- CSR matrix-vector operations validate device arrays and non-null inputs; BFS and
  PageRank reset all result fields when results are released.

### Image, FFT and Numeric

Files: `include/cuda/image/`, `src/cuda/image/`, `src/cuda/fft/`, `src/cuda/numeric/`

- `ImageBuffer` is non-copyable with noexcept move semantics to prevent duplicate device
  ownership.
- Morphology tracks minimum and maximum bounds per RGB channel.
- cuFFT plans are rebound to the requested stream on every call, including the null
  stream, so a previous call's stream cannot leak.
- The Newton result residual is initialized on the non-converged path.

### Header Contract Documentation

Files: `include/cuda/async/pinned_memory.h`, `include/cuda/utility/json_escape.h`

- Documented that `PinnedMemory::reset()` keeps the previous buffer and size when
  reallocation fails.
- Documented that `quote_csv()` wraps every field in quotes, matching the implementation
  and callers.

## Follow-up Hardening Iteration

A second hardening pass targeted remaining algorithm, neural, runtime, and validation
defects:

- **Linear algebra (`7f7b988d`)**: Jacobi eigendecomposition now runs in double precision
  with scale-relative tolerances; SVD uses a rank-relative threshold and completes zero
  singular-vector columns/rows; cuSOLVER handles are created per decomposition with
  checked errors instead of an unchecked process-wide static handle.
- **Neural numerical safety (`d1b7bed1`)**: SDPA uses negative infinity as its online
  softmax sentinel and guards fallback score differences against positive rounding
  overflow; `SoftmaxResult` rejects non-positive/overflowing shapes, while device softmax
  entry points reject overflowing shapes and null pointers for non-empty work (keeping
  their non-positive no-op contract); tensor parallel attention validates
  `num_heads * head_dim` in 64-bit before constructing projection layers.
- **Fusion concurrency (`a2583e6f`)**: `FusedMatmulBiasAct` and `FusionPolicyManager`
  synchronize configuration and policy access.
- **Algorithm geometry (`95d9d672`)**: convolution validates image/kernel buffer capacity
  and overflow, uses 64-bit boundary clamping, and computes Gaussian weights in double
  precision so tiny sigma values cannot underflow to NaN; cuBLAS matmul validates
  buffer sizes and pointers for positive dimensions.
- **Sparse/GNN validation (`4abf5d07`)**: GNN `Graph` validates CSR shape/offset
  invariants; `SparseMatrix` validates constructor dimensions and `FromDense` inputs and
  guards int counts in host/edge construction.
- **Runtime state (`5d26f4c9`)**: async error tracking consumes sticky errors once;
  failed graph captures clear capturing state; preemption shutdown drops stale callbacks;
  retry-handler configuration, RNG, and circuit-breaker state are synchronized.
- **Distributed fallbacks (`6f56d28a`)**: single-GPU all-gather/all-reduce/broadcast
  validate supported dtypes, byte-count overflow, and null pointers instead of assuming
  4-byte elements.

Verification after this iteration:

- `CUDA_VISIBLE_DEVICES=2 ./build/bin/nova-tests --gtest_brief=1`: 2915 tests from 401
  suites, 2812 passed, 103 skipped, 0 failed.
- `./build/bin/property_fixes`: 399/399 properties passed.
- `clang-format --dry-run --Werror` on all changed C++/CUDA files and `git diff --check`:
  passed.

## NCCL and Ring Attention Follow-up

- **Single-GPU ring attention (`063e081e`)**: `RingSequenceParallelism::ring_attention`
  now runs the local online-softmax kernels for `sequence_parallel_size == 1` instead
  of copying Q to output, validates `hidden_dim` and Q/K/V shapes consistently with the
  multi-GPU path, and rejects output buffers aliasing query/key/value. Tests cover scaled
  local attention, uniform values, missing hidden_dim, and aliasing.
- **Pipeline communicator lattice (`22840365`)**: `PipelineCommunicators` now performs
  real `ncclCommSplit` operations for TP rows and DP columns across all parent ranks,
  uses `NCCL_SPLIT_NOCOLOR` for context devices outside the requested lattice, owns and
  destroys child communicators, and exposes per-device split handles while retaining the
  original rank-indexed accessors for group-0 views.
- **NCCL context and synchronous waits (`3347d635`)**: validate configured device ids
  (non-empty, unique, visible) before creating resources, use `ncclCommInitAll` for
  single-process initialization, restore the caller device during cleanup, and fix the
  NCCL-enabled `HierarchicalAllReduce` qualifier cast. Synchronous collective, barrier,
  and group waits now use `safe_stream_wait` with the configured timeout instead of
  unbounded `cudaStreamSynchronize`; stream/query failures and timeouts abort and mark
  the communicator dead. Added tests for duplicate/out-of-range device ids, wait
  timeout poisoning, and successful synchronous all-reduce.

Verification after this follow-up:

- Regular build: 2918 tests from 401 suites, 2815 passed, 103 skipped, 0 failed;
  `property_fixes`: 399/399 passed.
- NCCL-enabled build (`NOVA_ENABLE_NCCL=ON`, GPUs 2 and 3): 36 tests across
  `NcclCollectivesTest`, `NcclContextDeviceRestoreTest`, `NcclAvailabilityTest`, and
  `NcclCollectiveBaseTest`, 34 passed and 2 skipped (NCCL-disabled branches);
  `SequenceParallelMultiGpuTest.*`: 10/10 passed.
- NCCL-enabled `PipelineCommunicatorsTest.*` (GPUs 2 through 5): 10 tests, 8 passed
  and 2 skipped (uninitialised singleton context cases), including a two-rank TP
  all-reduce and 2x2 TP+DP lattice coverage with extra `NCCL_SPLIT_NOCOLOR` devices.

## Sparse, Pipeline Lattice, and Validation Hardening

- **Sparse and graph validation (`3d691b9f`)**: host SpMV snapshots aliased
  `x == y` inputs, Jacobi preconditioners accumulate duplicate diagonal entries and
  reject non-finite diagonals, CSR degree computation validates device arrays and
  outputs, and `SolverWorkspace::resize()` preserves its contents with the strong
  exception guarantee.
- **Pipeline split coverage (`39fd2bd8`)**: added four-device 2x2 TP+DP split and
  all-reduce tests plus a three-device `NCCL_SPLIT_NOCOLOR` coverage case.
- **Performance, tools, fusion, and occupancy (`f5519aecba`)**: autotuner config
  setters now synchronize with `tune()`, shared-memory padding uses 64-bit arithmetic
  and coprime bank-stride selection, fusion profitability multipliers scale their
  configured terms with clamped estimates, and occupancy analysis consumes failed
  device queries without sticky errors or division by zero.
- **Signal and production lifecycle (`46c5764fdc`)**: Haar inverse validates that the
  level count matches the power-of-two size, reentrant graph capture preserves the
  active owned stream, and L2 persistence restores settings on the device that was
  configured while returning the caller to its selected device.
- **Neural, image, and inference validation (`024d9962b9`)**: transpose rejects
  negative dimensions, Gaussian blur computes double-precision weights with checked
  buffer capacities and image dimensions, and scheduler request admission validates
  `max_tokens` before allocation or activation.

## GraphExecutor Parameter Updates

- **Captured graph updates (`4763e6e47e`)**: `GraphExecutor::bind_kernel_param()`
  validates node membership, node type, kernel parameter metadata, and argument bounds
  before binding a parameter slot to a captured kernel node argument. `update_param()`
  now updates the captured graph node and, when instantiated, the executable graph via
  `cudaGraphExecKernelNodeSetParams()`, preserving sibling arguments across repeated
  updates. Single-kernel graphs auto-bind same-index argument slots, multi-kernel
  unbound updates are rejected, and recapture discards bindings to the replaced graph.
  Regression tests cover pre- and post-instantiate updates, repeated updates, wrong
  size and null rejection, binding validation, auto-binding, multi-kernel rejection,
  and recapture.

## Runtime, Quantization, Performance, and Image Hardening

- **Runtime lifecycle hardening (`7e2ec9cdf0`)**: serialized shutdown lifecycle
  transitions and callback replacement, clamped retry backoff in double precision,
  overflow-checked hierarchical identity all-reduce, and made pipeline scheduler event
  operations device-safe while preserving callback devices. Added concurrent shutdown
  and callback, large-attempt retry, overflow, and multi-device event tests.
- **Quantization and numeric validation (`5cf6011743`)**: rejected null per-channel
  calibration data, made QAT cache loading length- and precision-validated with atomic
  replacement, validated FP8 workspace dimensions and overflow, and scaled Monte Carlo
  standard error by interval width. Added corresponding regression tests.
- **Performance and observability aggregation (`990457018c`)**: cleared sticky errors
  on failed bandwidth allocations, summed all matched operations in multi-op fusion
  opportunities, weighted dashboard bandwidth aggregates by sample count, and fixed
  `PROFILE_SCOPED` line expansion for multiple timers. Added regression tests.
- **Image and algorithm grid safety (`43a56c2d44`)**: flattened brightness, morphology,
  Sobel, Gaussian blur, and conv2d kernels onto checked 1D grids so tall images stay
  within CUDA's `gridDim.y` limit, validated image byte counts, and added tall-image
  regression tests.
- **Additional validation and API fixes**:
    - `e43b9b17` validates calibrator cache files with exact-length reads and atomic state replacement.
    - `666c7365` rejects image allocation overflow, non-positive gradient steps, and clamps pool tuner overflow.
    - `7d133bc4` hardens stream cleanup, overflowing graph buffers, signed-zero determinism, boundary error state, and enabled/disabled integration test execution.
    - `14751958` validates occupancy block sizes before device queries and clears failed device/attribute query errors while preserving caller devices.
    - `b1484998` and `12d7b829` preserve inherited timeout deadlines, avoid empty-callback termination, honor MemoryPool non-throwing failure policy, initialize tuner stats, and include sampled KV hash tails.
    - `a51923e0` reports profiler bandwidth in GB/s, anchors timeline timestamps before export, fixes dashboard formatting and additive fusion aggregation, and returns the smallest zero-occupancy block candidate.

Verification after all hardening passes:

- Focused suites: `CalibratorTest.*` 29/29; memory/image validation 51/51;
  production/testing 55/55; occupancy/bandwidth/kernel stats 43/43;
  timeout/memory/KV 172/172; profiler/tools/dashboard/occupancy 65/65.
- Full regular suite (`CUDA_VISIBLE_DEVICES=2,3,4,5,6,7`): 2983 tests from 402
  suites, 2870 passed, 113 skipped, 0 failed.
- `./build/bin/property_fixes`: 399/399 properties passed.
- NCCL-enabled build: targeted two-GPU suites 51 tests, 49 passed, 2 skipped;
  `PipelineCommunicatorsTest.*` on four GPUs 10 tests, 8 passed, 2 skipped.

## Correctness and Concurrency Follow-up (2026-12-27)

This follow-up addressed hidden correctness defects, lifetime races, and validation gaps found
after the earlier hardening passes. The changes are intentionally split across independent
subsystems:

- **Quantization and benchmarking**: `QuantizedMatmul::forward()` now computes the expanded
  affine product including non-zero zero points and validates finite positive scales instead
  of silently substituting a unit scale. `QuantizationBenchmark` validates run/batch counts,
  records each public benchmark method exactly once, avoids duplicate entries in
  `run_all_benchmarks()`, rejects non-positive throughput run counts, and reports the output
  element count consistently in `batch_size`.
- **Linear algebra, raytracing, numeric, scan and graph boundaries**: `SVDMode::Full` now
  completes both `U` and `Vt` for wide matrices (`n x n`), with the public layout documented
  in `linalg.h`; `Sphere::intersect()` intersects the sphere interval with the ray's
  `[t_min, t_max]` interval; `bisection()` normalizes reversed brackets and rejects non-finite
  inputs; numerical integration/interpolation uses RAII and validates pointers and size
  arithmetic; scan entry points reject undersized input/output buffers; and `BFSResult`
  accessors throw `std::out_of_range` for empty, moved-from, or out-of-range vertices.
- **Occupancy, memory pools and synchronization**: `OccupancyAnalyzer::recommend()` no longer
  multiplies CUDA's already device-wide `minGridSize` by the SM count again. `MemoryPool`
  adds aligned typed allocation, derives available capacity from block tails rather than
  crediting unreusable holes, reports fragmentation from live-vs-occupied spans, and locks
  the failure-policy getter. `DistributedMemoryPool::allocate()` publishes ownership under
  the same lock as pool allocation and rolls back on map insertion failure.
- **Runtime lifecycle and callbacks**: `PipelineScheduler` records and synchronizes its
  completion event on the callback execution device instead of its construction device.
  `StreamManager` and `FusionKernelRegistry` are mutex-protected, with `FusionKernelRegistry`
  evaluating config and flags from one snapshot. `HealthMonitor` serializes start/stop and
  thread joining, and background timeout, communicator, and device-health callbacks cannot
  terminate their worker threads with an escaping exception. `ScopedErrorTracking` consumes
  and reports the exact sticky error even when tracking is disabled, and `CUDA_CHECK` clears
  the pending CUDA error before throwing.
- **RCM and tensor parallelism**: `RCMReorderer` validates CSR buffers loaded from
  preallocated/mutated `SparseMatrix` instances and stages host data once per reorder;
  tensor-parallel profiling uses the caller's current device, clears failed CUDA queries,
  and validates free-function dimension inputs; single-GPU tensor-parallel matmul no longer
  bypasses the shared cuBLAS handle mutex. `make benchmark` now runs `nova_benchmarks`.

Verification for this iteration:

- `cmake --build build-ninja --target nova-tests property_fixes -j32`: passed with
  `-Werror` (NCCL off).
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3011 tests from
  403 suites, 2905 passed, 106 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/property_fixes`: 399/399 properties passed.
- `CUDA_VISIBLE_DEVICES=2,3 ./build-ninja/bin/nova-tests --gtest_filter='PipelineTest.Scheduler*:PipelineTest.WaitBlocks*'`:
  8/8 passed, including both device-switch and blocking-stream synchronization cases.
- `cmake --build build-nccl --target nova-tests -j32`: passed with NCCL enabled; focused
  single-GPU filter 491 passed / 7 skipped, and two-GPU pipeline/health/pool/tensor-parallel
  filter 77 passed / 18 skipped.

## Image, Signal and Async Hardening Follow-up (2026-12-27)

This iteration closed the next set of host-side validation, 32-bit indexing, resource-lifetime,
and distributed-contract gaps:

- **Image and histogram bounds**: histogram and packed-RGB image kernels now compute flat
  indices in 64-bit, reject null device pointers for non-empty images, validate dimension
  overflow, and reject histogram workloads whose bucket/cdf accumulator cannot represent the
  sample count in `uint32_t`. Brightness, Sobel, morphology, and Gaussian blur kernels use
  64-bit flat indices; validation tests cover null pointers and unrepresentable dimensions.
- **FFT and signal resource safety**: `FFTPlan` validates 2D/3D element-count multiplication
  before narrowing, spectrum helpers validate null pointers and grid limits, and signal
  convolution plans are owned by an RAII guard so partial creation or mid-pipeline failures
  destroy every cuFFT handle. Signal convolution rejects length overflow, oversized FFT
  dimensions, and null inputs; wavelet/FIR/spectrum launch grids are checked.
- **Async and stream contracts**: pinned copy helpers validate spans before null checks and
  reject null/empty sources for non-zero copies; `PinnedBuffer::copy_from()` refuses
  truncation instead of silently dropping elements; moved-from `Stream`/`Event` operations
  throw `std::logic_error` instead of silently targeting the default stream; stream priority
  constructors accept signed CUDA priorities.
- **Layer norm, bandwidth, tensor parallelism and optimizers**: `LayerNormResult::clear()`
  resets `size`, negative sizes are rejected, and backward stats are written by one thread
  instead of every lane. `BandwidthTracker` keeps its optional D2D buffer alive through
  synchronization, makes zero-byte measurements no-ops, and guards zero/non-finite elapsed
  timing. Tensor-parallel attention scratch checks the full required element capacity and
  active TP-degree divisibility; AdamW/LAMB step resets moments to cold state whenever the
  element count changes, including shrink/regrow. Bandwidth and LayerNorm tests cover the new
  edge cases.
- **MPI and hierarchical collectives**: `MpiContext::get_local_device_id()` always queries the
  visible device count (so `CUDA_VISIBLE_DEVICES` subsets cannot return out-of-range IDs) and
  clears failed query errors. `HierarchicalBarrier` now barriers every distinct non-null
  communicator and allocates its scratch on the stream's device; `HierarchicalAllReduce`
  validates dtype/count/buffer arguments before either branch and documents the distinct
  local/global communicator contract. A real NCCL test verifies that a local-only barrier blocks
  until the delayed rank arrives.

Verification for this iteration:

- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3024 tests from 403
  suites, 2918 passed, 106 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/property_fixes`: 399/399 properties passed.
- `cmake --build build-nccl --target nova-tests -j32`: passed with NCCL enabled; focused
  single-GPU filter 270 passed / 9 skipped, and two-GPU hierarchical barrier/all-reduce plus
  pipeline scheduler filter 10/10 passed.
- `NOVA_ENABLE_MPI=OFF` in both available build trees; the MPI device-id fix is compiled and
  exercised through the non-MPI fallback/property path, while real MPI launch behavior remains
  an unverified environment gap.

## Quantization, KV L2 and Multi-GPU Test Portability Follow-up (2026-12-27)

This iteration completed the quantization and KV-cache persistence contracts that were still
partially simulated, and removed the remaining multi-GPU test portability failures:

- **FakeQuantize semantics**: `FakeQuantize` now honors `quant_bits` for INT8 symmetric
  ranges, rounds through FP16 or the software FP8 formats for FP16/FP8 precisions, treats
  FP32 as identity, validates scale/zero-point/bit-width inputs, and rejects scalar
  `per_channel = true` instead of silently sharing one scale. `update_scale()`/`update_zero_point()`
  validate their inputs. `docs/QUANTIZATION.md` documents the scalar contract.
- **KV-cache L2 persistence**: replaced the dead `CUDA_FOUND`/`cudaMemSetAccess` placeholder
  (which used non-persistence virtual-memory protection flags) with CUDA stream access-policy
  windows and the persisting-L2 device limit. `configure_l2_persistence()` configures one
  window over the allocator's GPU memory, supports Iterative/Persistent hit ratios and an
  explicit stream, saves/restores the prior device limit, clears the window on `None`, and
  cleans up in the destructor. Configuration validation checks the scope enum, and a new
  test verifies the applied and cleared default-stream window.
- **Memory error telemetry**: `MemoryErrorHandler::handle_error()` now samples
  `cudaMemGetInfo()` on the error's device (preserving the caller's device and clearing query
  errors) and updates `Telemetry::peak_memory_usage`; regression coverage checks recording and
  reset.
- **Multi-GPU test portability**: single-device fallback tests and the documented matmul
  example now skip explicitly on hosts with multiple visible devices, where the documented
  `matmul()`/`matmul_async()` contract intentionally enters the NCCL rank-split path. The
  `MatmulAsyncQueuesOnTheStreamItIsGiven` property applies only to the single-device dispatch
  path and is guarded accordingly. This removes the previously known 10 failures from a full
  multi-GPU NCCL run.

Verification for this iteration:

- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3029 tests from 403
  suites, 2923 passed, 106 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/property_fixes`: 399/399 properties passed.
- `CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./build-nccl/bin/nova-tests --gtest_brief=1`: 3049 tests
  from 403 suites, 2917 passed, 132 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./build-ninja/bin/property_fixes`: 399/399 properties
  passed.
- Both `build-ninja` and `build-nccl` `nova-tests` targets built successfully after the
  changes; focused quantization/KV/telemetry/distributed tests passed.

## Stream-Ordered Scratch Follow-up (2026-12-27)

This iteration removed host-synchronizing scratch frees from asynchronous caller-stream paths
and fixed the matching tensor-parallel scratch geometry check:

- **Stream-ordered buffer primitive**: added `cuda::memory::StreamBuffer<T>` built on
  `cudaMallocAsync`/`cudaFreeAsync`, with count-overflow validation, move-only ownership, a
  stream accessor, and noexcept stream-ordered cleanup. Tests cover allocation/copy, zero
  count, move assignment, and swap behavior.
- **LayerNorm backward scratch**: `detail::layer_norm_backward_trainable()` now allocates its
  per-call row-stat scratch with `StreamBuffer` on the caller's stream instead of a
  host-synchronizing `Buffer` destructor, preserving the asynchronous stream contract.
- **Ring-attention scratch**: `RingSequenceParallelism::ring_attention()` uses `StreamBuffer`
  for running-softmax and ring KV scratch in both single-rank and multi-GPU branches;
  `send_recv_kv()` now accepts raw device pointers so stream-ordered buffers can participate
  without a host sync.
- **Tensor-parallel MLP scratch**: `TensorParallelMLP::ensure_scratch()` validates that the
  active TP degree still divides `intermediate_size_` and checks the actual element capacity
  of all three scratch buffers, matching the earlier attention scratch fix.

Verification for this iteration:

- `cmake --build build-ninja --target nova-tests property_fixes -j32` and
  `cmake --build build-nccl --target nova-tests -j32`: passed after adding the new header and
  test.
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3031 tests from 404
  suites, 2925 passed, 106 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./build-nccl/bin/nova-tests --gtest_brief=1`: 3051 tests
  from 404 suites, 2919 passed, 132 skipped, 0 failed.
- `property_fixes`: 399/399 properties passed with one visible GPU and with six visible GPUs.
- `NCCL_TESTS_AVAILABLE=1 CUDA_VISIBLE_DEVICES=2,3 ./build-nccl/bin/nova-tests --gtest_filter='SequenceParallelMultiGpuTest.MultiGpu_RingAttention*'`:
  2/2 passed, covering the multi-GPU ring path with stream-ordered scratch.

## Additional Asynchronous Scratch Cleanup (2026-12-27)

- **Fused LayerNorm+Softmax**: replaced the `Buffer` scratch plus explicit stream drain with
  `StreamBuffer` on the caller's stream, removing the hidden host synchronization from every
  fused call; added a test running the fusion on an explicit non-blocking stream.
- **Tensor-parallel backward and step scratch**: `TensorParallelMultiHeadAttention` and
  `TensorParallelMLP` backward temporaries now use stream-ordered `StreamBuffer` storage on
  the legacy default stream instead of `cudaFree`-synchronized `Buffer` locals.
  `ColumnParallelLayer::step()` and `RowParallelLayer::step()` use a `StreamBuffer` for the
  extracted gradient shard and no longer synchronize the caller stream before queuing the
  AdamW update, keeping copy -> optimizer step -> scratch release ordered on that stream.
- **Verification**:
    - `cmake --build build-ninja --target nova-tests property_fixes -j32` and
      `cmake --build build-nccl --target nova-tests -j32`: passed.
    - `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3032 tests from
      404 suites, 2926 passed, 106 skipped, 0 failed.
    - `CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./build-nccl/bin/nova-tests --gtest_brief=1`: 3052
      tests from 404 suites, 2920 passed, 132 skipped, 0 failed.
    - `property_fixes`: 399/399 properties passed with one visible GPU and with six visible
      GPUs.

## Result Container and Graph Resource-Safety Follow-up (2026-12-27)

- **StreamBuffer device ownership**: `StreamBuffer` now resolves the owning device from
  its stream (or current device for the legacy null stream), temporarily switches to it for
  `cudaMallocAsync`, restores the caller's device, and frees from the owning device even if
  the caller switches devices before destruction. A cross-device test verifies both pointer
  ownership and caller-device restoration.
- **SoftmaxResult state**: `clear()` resets `size`, `outer_dim`, and `inner_dim`; zero-sized
  `upload()`/`download()` are no-ops instead of copying from null buffers. Tests assert the
  reset state and safe transfers.
- **BFS/PageRank result safety**: constructors reject negative vertex counts and place all
  host/device allocations under a single cleanup path; upload/download on cleared, empty or
  moved-from results are no-ops. Tests cover negative counts and cleared transfers.
- **CSRGraph partial allocation rollback**: `allocate_device()` allocates into temporaries and
  frees any partial device allocations on failure before publishing them, so a retry after a
  failed upload starts from a clean state; regression test injects a second-allocation failure.
- **Small ownership fixes**: `cuda::memory::unique_ptr::reset()` treats resetting with its
  currently owned pointer as a no-op matching `std::unique_ptr`; `SyncBatchNorm` nulls every
  owned pointer after releasing its buffers. Both have focused coverage.

Verification for this iteration:

- `cmake --build build-ninja --target nova-tests property_fixes -j32` and
  `cmake --build build-nccl --target nova-tests -j32`: passed.
- `CUDA_VISIBLE_DEVICES=2 ./build-ninja/bin/nova-tests --gtest_brief=1`: 3037 tests from 404
  suites, 2930 passed, 107 skipped, 0 failed.
- `CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./build-nccl/bin/nova-tests --gtest_brief=1`: 3057 tests
  from 404 suites, 2925 passed, 132 skipped, 0 failed.
- `property_fixes`: 399/399 properties passed with one visible GPU and with six visible GPUs.

## Windows CUDA 13.3 Portability Follow-up (2026-12-28)

- Replaced `INFINITY`/`-INFINITY` and host `std::numeric_limits<float>::infinity()` uses in
  device kernels with CUDA's device intrinsic `-__int_as_float(0x7f800000U)` where needed,
  while keeping host-side infinity via `std::numeric_limits`. On Windows CUDA 13.3, the
  `INFINITY` macro expands through a double constant that nvcc rejects during float constant
  conversion; the intrinsic form is portable across Linux and Windows host compilers.
- Affected paths: attention SDPA kernels, softmax, cross-entropy/focal loss kernels, ring
  attention initialization, and numeric root-finding residual initialization.
- Local verification: `build-ninja` and `build-nccl` `nova-tests` rebuilt; single-GPU full
  suite passed (3037 tests, 2930 passed, 107 skipped, 0 failed); `make fmt-check` passed.

## Intentionally Retained Contracts

Some behavior is retained because existing tests or property contracts define it as the
public behavior:

- `MemoryBandwidthTracker` continues to include non-positive-duration samples in its
  transfer counters according to its existing contract.
- `PriorityStreamPool` retains lazy stream-creation failure behavior while now clearing
  sticky CUDA errors.
- `SyncBatchNorm` backward continues to allow direct mutable saved-statistics access.
- `Calibrator` preserves its injectable `cudaMemset` and synchronization ordering.

## Residual Risks and Limitations

- MPI and inter-node paths remain unverified (`NOVA_ENABLE_MPI=OFF`). The latest
  follow-up compiled `NOVA_ENABLE_NCCL=ON` and ran targeted NCCL and sequence-parallel
  suites on two GPUs, but multi-GPU distributed matmul, multi-GPU peer copy, and
  hierarchical collectives were not rerun.
- `PipelineCommunicators` split operations are covered for a 2x2 TP+DP lattice on four
  GPUs and a three-device `NCCL_SPLIT_NOCOLOR` case; larger lattices remain unverified.
- `MultiNodeContext` inter-node NCCL bootstrap remains fail-fast and was not validated
  with multiple nodes.
- In codec-enabled builds (`NOVA_USE_ZSTD` or `NOVA_USE_LZ4`),
  `CheckpointCompressor` still has no raw-versus-compressed frame marker. A raw copy
  emitted while compression is disabled or below the minimum size can itself be a
  valid codec stream, so `decompress()` may decode it instead of returning the copied
  bytes. Fixing this requires a versioned frame format and a compatibility decision;
  the default build has no codec and uses the copy path in both directions.
- 113 tests were skipped in the latest full run, primarily for unavailable NCCL/MPI
  capabilities or multi-GPU topology assumptions.
