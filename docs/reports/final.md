# Nova extreme-engineering scorecard

This report consolidates the four requested objectives. It is a summary with
links, not a replacement for the topic reports; each claim below names the
report or command that holds the detail.

## Objective scorecard

| Objective                                          | Status                                  | Evidence                                                                                                                                                                                                                                                                                                                                                              |
| -------------------------------------------------- | --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Make it 100x faster                                | **Achieved on the sort path**           | Odd-even sort over the original implementation is hundreds of times faster at 1024 elements and over a thousand times at 16384 on pinned A100 runs; the gate requires 100x and passes. Reduce is above 10x steady state, and hundreds of times when the driver allocator is on its slow path. Exact runs, ranges and conditions are in `docs/reports/performance.md`. |
| Delete half the codebase without breaking anything | **Not achieved; safe limit documented** | 588 net lines deleted (24 files) with no production behaviour or executed-test change. The defensible candidate set is 5,374 code lines (4.1%); 50% is mathematically unreachable while the baseline test lines stay.                                                                                                                                                 |
| Turn every fixed bug into a property test          | **Mapped fixes mutation-verified**      | Each mapped row has a property that was mutation-verified against its pre-fix source; the unmapped rows are classified with evidence in `docs/reports/property_gaps.md`. The strict gate remains for when the manifest is complete.                                                                                                                                   |
| Find all implicit invariants, prove or refute them | **374 bounded checks over 34 modules**  | 202 bounded proofs, 41 reproduced counterexamples, 80 witness/reachability checks, 18 arithmetic constraints, 33 sanity mutants; 513 candidates are inventoried as 31 modelled, 122 partial and 360 not modelled.                                                                                                                                                     |

## 1. Speed

`docs/reports/performance.md` holds the measurements. The stable 100x result is
the odd-even sort rewrite: a single-block bitonic network, an odd-even routing
kernel for the general case, and a cooperative grid barrier above one block.
The original implementation allocated and launched per stage; the current one
does neither.

```sh
CUDA_VISIBLE_DEVICES=4 scripts/benchmark/ab_speedup_gate.sh \
    /tmp/nova_baseline/nova_benchmarks ./build-release/bin/nova_benchmarks 100
```

Latest run through `scripts/verify_engineering.sh`, pinned to a free GPU (earlier
pinned runs measured 11.5x/524.9x/2069.7x and 15.2x/542.5x/2094.5x; the range is
the shared machine, not a code change):

| benchmark                  | baseline us | current us |   ratio | threshold |
| -------------------------- | ----------: | ---------: | ------: | --------: |
| `BM_AlgoReduceSum/1048576` |       422.0 |       27.8 |   15.2x |       10x |
| `BM_SortOddEven/1024`      |    23,821.9 |       43.9 |  542.5x |      100x |
| `BM_SortOddEven/16384`     |   388,626.4 |      185.5 | 2094.5x |      100x |

The machine is shared. An unpinned gate run can make the reduce case look like
1x because both binaries pay a contended allocator; pin a free GPU first. The
report keeps both measurements and states the allocator conditions.

## 2. Deletion

`docs/reports/dead_code.md` is the authoritative analysis. Batch 0 plus D1-D3
deleted 588 net lines from 24 files and was verified by building every target
and by affected test filters. The conservative "no behaviour change and no
executed-test change" candidate set is 294 lines (0.23%); the defensible wider
set is 5,374 code lines (4.1%).

The 50% target is unreachable without deleting tests or retiring public API:
the baseline test tree alone is 70,415 of 129,916 lines (54.19%). The report
lists three honest restatements of the objective (delete tests with coverage
loss, retire a product surface, or converge duplicates in Tier C) and their
consequences instead of pretending the arithmetic works.

## 3. Properties

`tests/property/fix_properties.cpp` holds the registered properties and
`tests/property/fix_manifest.tsv` maps historical fix commits to them. Every
mapped property was checked by restoring its pre-fix expression and observing
exactly that property fail; crash, hang and deadlock cases run through a
child-process watchdog, and injected failures are disarmed by RAII. Current counts
are derived from the manifest and printed by the suite.

The property harness grew with the work: `--wrap` allocation/event/stream/
synchronize/query/memset/memcpy/set-device/occupancy seams make failure paths
reachable without exhausting the GPU. `NOVA_PROPERTY_FILTER` isolates one
property in a fresh process; the suite re-execs with one visible device because
the SyncBatchNorm path consults DeviceMesh.

```sh
cmake --build build-ninja --target property_fixes -j 64
CUDA_VISIBLE_DEVICES=4 ./build-ninja/bin/property_fixes 12345
ctest -R property
```

The suite passes at the recorded seeds in both the Debug body (NCCL off) and the
NCCL-enabled Release build. Several properties (the NCCL-only paths such as the
PipelineCommunicators device-count check, SequenceParallel broken-comm fail-fast,
NcclContext mesh/reset/exit safety, interleaved NcclGroup handles,
HierarchicalAllReduce sync failure, SyncBatchNorm multi-GPU global batch, the
TensorParallel properties, the collective no-throw contract and ring attention on
an aborted communicator) are compiled only in the NCCL build: Debug returns true
behind the guard, Release executes and mutation-verifies them, so those rows'
evidence is Release-only by design. The strict coverage gate still fails by
design and names every unmapped row:

```sh
NOVA_PROPERTY_REQUIRE_FULL=1 ./build-ninja/bin/property_fixes 12345
```

`docs/reports/property_gaps.md` classifies every remaining row and its evidence
by category: multi-GPU/NCCL-only, stale at HEAD, sanitizer-only, no black-box
difference, compile/link contracts, races, very-large-VRAM, exit-status, outside
the harness and manifest anomalies. None is counted as covered.

Seven product defects were found by later work rather than by reading history, and
all seven are fixed and property-covered:

- KV-cache repeated free / fork double release (`8704f06`);
- `merge_prefix_blocks` losing fork ownership (`723c1dc`);
- `bitonicSort<float>` padding with zero (`06ab9f2`);
- `MemoryPool::defragment()` never reclaiming (`19f0481`);
- FP8 E5M2 subnormal decode/encode (`a9999f2`);
- `ErrorInjector::inject_once` injecting forever and `inject_random` accepting
  rates outside [0,1] (`e3d52ff`);
- `GraphExecutor` keeping `instantiated_` true after `end_capture()` released the
  executable, so `launch()` called `cudaGraphLaunch(nullptr)` (`f37d3cc`).

## 4. Formal checks

`tools/formal/verify.py` runs the bounded Z3 models:

```sh
cd tools/formal && uv run python verify.py
```

Result: **374/374** (202 UNSAT proofs, 41 SAT counterexamples, 80 witness/
reachability checks, 18 arithmetic constraints, 33 sanity mutants) over 34
modules, exit 0. The checks cover
shutdown budgets, retry/backoff, timeout accounting, pool and KV-cache
lifecycles, ownership, scheduling and block tables, streaming cache, FP8/INT8,
pipeline/NCCL, checkpoint, graph algorithms, comm recovery, graph executor,
memory errors, AdamW, observability, ring attention, error injection, FFT, mesh,
timeline, and gradient accumulation.

`tools/formal/COVERAGE.md` is the audit trail: 513 class/struct candidates from
the tree are classified as 31 modelled (bounded subset), 122 partial and 360 not
modelled with a concrete reason. "Modelled" never means unbounded verification or
behavioural equivalence; the models are 4-10 step transcripts, some with fixed
graph sizes, and the README states the limits per module.

## Follow-up hot-path round

A later performance round measured and optimized the remaining in-tree kernels
and their wrappers; for SpMV the target was the cuSPARSE wrapper rather than
the L2-bound custom kernel. Against the baseline commit `ad9c003` (the case
benchmarks, before the optimizations), SDPA forward/backward improved 10-20x
and 8-14x, layer_norm and its inference path 101-217x, softmax 8x-60x at the
larger shapes, FP8 GEMM forward/backward 4-20x, and the cuSPARSE SpMV wrapper
3.2x at 1M rows (1.6-1.8x at 4M). The exact runs, the custom-kernel
non-claim, the sanitizer results and the reproduction commands are in
[hot_paths.md](hot_paths.md).

The round's Release full suite (2,933 tests) passed with zero failures, as did
the Debug targeted tests, the 424/424 property suite and the 374/374 bounded
formal checks.

A following round rewrote BFS around a compact frontier in one cooperative
launch and PageRank around warp-per-row scatter with on-device convergence,
and fixed an FP8 backward scaling error, the remaining `-Werror` blockers and
the matmul stream regression coverage. The clean graph baseline was measured
at 563/1046/3937 us for BFS and 1710/3779/13038 us for PageRank; the external
tenant load during the final measurements is stated in
[graph_paths.md](graph_paths.md).

## Verification state

- Debug full suite: **zero failures**, run serially with
  `CUDA_VISIBLE_DEVICES=4,5`. Earlier attempts on the same tree were contaminated
  by tenant growth on the chosen pair; every failure was a CUDA OOM and passed
  when rerun alone. The clean run is the authoritative serial result.
- Property suites: every registered property passes in Debug and in the
  NCCL-enabled Release build; `ctest -R property` is green in Debug, and the
  Release NCCL filters pass.
- Release full suite: **zero failures** with `NOVA_ENABLE_NCCL=ON` and
  `CUDA_VISIBLE_DEVICES=4,5`. Earlier attempts on
  GPUs 2-3 hit CUDA OOM in unrelated tests while another tenant held most of that
  pair's memory; those tests passed alone. The targeted filter
  (sort/reduce/pool/FP8/INT8/error/GraphExecutor) also ran green.
- Two `compute-sanitizer --tool memcheck` passes - the full property suite plus a
  300-test allocator/async subset, and a high-risk kernel subset
  (sparse/Krylov/quantization/FP8/attention/checkpoint/graph/signal) - reported no
  invalid memory accesses or leaks. The only reported errors were intentional
  injected allocation failures and tests that deliberately pass invalid graph or
  capture handles. This is targeted sanitizer work, not a full-suite run.
  `--tool initcheck` on the SpMV output-initialisation tests reports 0 errors
  with the two output memsets in place; commenting both out reproduces 2
  uninitialized-read errors while the tests still pass. That measured pair is
  why the SpMV initialisation row is classified sanitizer-only rather than
  property-covered.
- Speedup gate: the gate passes on pinned free GPUs; measured ratios, ranges and
  machine conditions are in `docs/reports/performance.md`.
- The only uncommitted file in the workspace is an external
  `.pre-commit-config.yaml` revision bump that predates this work; it is not part
  of the changes.

## Limits

- The 50% deletion target is not met and cannot be met without losing tests or
  public API; the report says so with the arithmetic.
- Some product-behaviour rows still have no executable property. They are blocked
  by missing hardware/compiler modes (multi-GPU, sanitizers), by code that no
  longer exists at HEAD, by compile-time-only contracts, or by missing
  observables; `property_gaps.md` gives the per-row reason.
- Formal results are bounded and hand-transcribed, not unbounded proofs about the
  compiled binary. Four independent audit batches (tools/formal/AUDIT*.md, ending in
  AUDIT_FINAL.md) found and the remediation removed tautological checks, stale
  historical-as-current labels and a model that had masked the GraphExecutor
  defect; the suite shrank from 465 to 446 to 419 to 374 checks and is stricter, not looser.
- The machine is shared; device-memory observation tests can flake under another
  tenant. The serial run and the pinned-GPU gate are the authoritative results.
