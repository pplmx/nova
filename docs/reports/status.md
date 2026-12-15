# Goal status: speed, size, properties, proofs

Snapshot after the second working round. Numbers are measured on this machine
(8 x A100-SXM4-80GB, driver 595.45.04, CUDA 12.9) and each one links to the
report that carries its reproduction command.

| Goal                            | Current evidence                                                                                                                                                                                                                                      | Gap                                                                                                                       |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 100x faster                     | Sort: hundreds of times faster at 1024 and over a thousand times at larger sizes on pinned A100 runs; reduce: above 10x steady state, hundreds of times on the allocator's slow path. Exact runs and conditions are in `docs/reports/performance.md`. | The cooperative path covers inputs up to about 220,000 elements; larger inputs fall back to per-stage launches.           |
| Delete half the code            | 588 net code/test lines removed across 24 file edits (Batches 0, D1/D2, D3), no test target removed, build and affected suites green.                                                                                                                 | 5,374 defensible lines exist (4.1%); 50% is arithmetically impossible while keeping the tests and public API (see below). |
| Every fixed bug a property test | Each mapped historical fix has a property that was mutation-verified against its pre-fix source; the unmapped rows are classified in `docs/reports/property_gaps.md`. The strict gate exists for when the manifest is complete.                       | Structural rows remain; the gap report gives the per-row reason.                                                          |
| Formal invariants               | 374/374 checks over thirty-four modules (41 components); 202 bounded proofs, 41 known counterexamples, 80 witnesses, 18 arithmetic constraints, 33 sanity mutants.                                                                                    | Models are bounded and hand-transcribed; more stateful components remain unmodelled.                                      |

A follow-up performance round covered the other in-tree hot paths: SpMV
(cuSPARSE wrapper), FP8 GEMM, softmax, layer_norm/layer_norm_inference and
SDPA forward/backward. Against the pre-optimization benchmark commit
`ad9c003`, measured speedups range from 1.6x (SpMV wrapper at 4M rows) to
217x (layer_norm inference at 1024x4096); the full tables, limits and
reproduction commands are in [hot_paths.md](hot_paths.md). The round's
Release full suite (2,933 tests), property suite (424/424) and formal checks
(374/374) all passed.

A graph round followed: BFS is now a compact frontier in one cooperative
launch, PageRank uses warp-per-row scatter with on-device convergence, and the
FP8 backward scaling error plus the remaining `-Werror` blockers were fixed.
The clean graph baseline and the external-tenant caveat on the final run are
in [graph_paths.md](graph_paths.md).

## What the two performance results actually mean

`docs/reports/performance.md` keeps both reduce measurements. The first A/B ran
while the driver's `cudaMalloc`/`cudaFree` path was taking 25-100 ms; the second,
hours later, measured a stable 331-340 us baseline and an 11.5x ratio. The
structural change is the same in both: the per-call allocation and explicit
device-wide synchronisation are gone. The sort result is algorithmic (O(n)
synchronised launches became one launch) and held at 334x-543x across both
conditions.

`scripts/benchmark/ab_speedup_gate.sh` reproduces the comparison and enforces
per-benchmark thresholds: 100x for odd-even sort at 1024 and 16384, 10x for the
allocator-dependent reduce. It exits non-zero when a claim is absent.

## Why 50% cannot be reached without deleting tests or API

The baseline is 129,916 lines: 59,501 non-test and 70,415 test. Even deleting
every non-test line leaves 54.19% of the baseline, so 50% requires removing at
least 5,457 test lines. `docs/reports/dead_code.md` inventories every candidate:

- 294 lines are dead in the strong sense (no behaviour and no executed-test
  change); 588 have been removed including the unbuilt files, the internal dead
  kernels/helpers, and the public declarations with no definition (D3).
- What remains is public API with no in-tree consumer (Tier B, 3,125) and
  duplicate implementations that need a consolidation decision (Tier C, 1,721).
- Deleting tests to reach a line target would lower coverage, not prove the
  product still works. The report keeps that out of the safe number.

The tracked source tree is larger than the baseline: the property suite and its
manifest add more lines than the deletion batches removed. A negative net number
requires executing Tier B/C, which is an API decision rather than a cleanup.

## How the property coverage grows

`tests/property/fix_properties.cpp` holds the registered properties;
`fix_manifest.tsv` maps historical fix commits and records which executable
property closes each product-behaviour row. The default gate passes when every
named property is registered. With `NOVA_PROPERTY_REQUIRE_FULL=1` the gate fails
on rows that are still unmapped, so partial coverage cannot be mistaken for
completion. Current counts are derived from the manifest and printed by the
property suite.

Every property is checked the hard way: the fix commit (or the exact pre-fix
expression, where a later refactor rewrote the lines) is restored, the target is
rebuilt, the property must fail, and the restored source must pass.

`PROP-KV-CACHE-ACCOUNTING` additionally runs an 81-seed sweep; it found the third
KV release-path defect (`merge_prefix_blocks` losing a fork's ownership record)
after the Z3 model had found the first two.

## Proofs that found defects

`tools/formal/` contains bounded Z3 models for shutdown budget, retry/backoff,
timeout accounting, memory-pool allocation and lifecycle, KV-cache block counters,
Buffer/unique_ptr ownership, the inference scheduler, block-manager slots/tables,
streaming-cache eviction, FP8/INT8 conversion, pipeline scheduling, NCCL/topology
selection, observability timelines, quantization calibrators, the autotuner
search/cache, checkpoint encode/decode, BFS/PageRank, comm recovery, the graph
executor, memory-error handling, the AdamW state, observability counters,
ring-attention shards, production error injection, pinned memory, FFT plan mapping,
FP8 activation launches, device-mesh peers, timeline pairing, importance eviction
and NCCL context lifecycle. The models produced six counterexamples that were
reproduced against the real classes and fixed:
reproduced against the real classes and fixed:

- repeated `free()` with prefix caching off drove `allocated_blocks` to -2 and
  `free_blocks` to 6 on a 4-block pool;
- freeing a forked sequence freed a block the source still held;
- `merge_prefix_blocks()` dropped a remaining fork's ownership after the source
  had been freed;
- `MemoryPool::defragment()` never reclaimed anything: every state its guard
  allowed had `offset == 0`, and the unreachable body also kept the old block
  size, so the fix added a high-water mark and updated the capacity;
- FP8 E5M2 subnormals were decoded with the normal formula and encoded with the
  exponent folded into the field, so `0x01` decoded 2.5x too large and `2^-16`
  encoded 32x too large.

The models are bounded (4-10 steps) and hand-transcribed. `tools/formal/README.md`
states the abstraction limits per model; none of the results is an unbounded
proof about the compiled binary.

## Verification state

Full Debug suite (`ctest -j1`): **zero failures** with `CUDA_VISIBLE_DEVICES=4,5`. Earlier attempts on the
same tree were contaminated by tenant growth on the chosen pair (CUDA OOM
failures); every such failure passed when rerun alone, and the clean runs used an
idle pair. The serial run is the authoritative result; it covers the cooperative
sort, the defragment/FP8/ErrorInjector fixes and all registered properties. The occupancy error-consumption
property was also made crash-free (it used a stack pointer as a kernel handle;
now a real kernel with a non-positive block size). A parallel `-j4` run had four
failures, all device-memory observation on a shared machine, and all four passed
when rerun alone; that concurrency class is environmental, not a product
regression. A one-visible-device run also fails
MultiNodeContextTest.ValidMultiNodeConfigurationIsAccepted because that test
requires local_size 2; that is an environment requirement, not a product bug.

Even the property suite needs headroom: with other tenants holding all eight GPUs
down to about 10 GB free, a full `ctest -R property` run can OOM in
`PROP-TRANSFORMER-BLOCK-STEP-ROWS`; the same property passes on an idle pair or
once memory is released, and a direct seeded run passes under the same
pressure. Run the suite on an idle pair.

`compute-sanitizer --tool initcheck` on the SpMV output-initialisation tests
reports 0 errors with the two output memsets in place and 2 uninitialized-read
errors when both are commented out (the tests still pass); that is the measured
basis for treating the SpMV initialisation row as sanitizer-only.

Targeted gates are green as well: 149 Release tests (sort/reduce/pool/FP8/INT8),
109 pool/memory tests, 157 quantization tests, and the full property suite.

The property suite (`property_fixes`) runs every registered property and prints
the manifest mapping; a non-zero exit means a named property failed or a mapped
row lost its property. The formal project runs 374/374 checks. `tools/formal/COVERAGE.md` maps 513
class/struct candidates (31 modelled, 122 partial, 360 not modelled with reasons).
Release full suite (`ctest -j1`): **zero failures** with `CUDA_VISIBLE_DEVICES=4,5`
and NCCL enabled. Earlier attempts on GPU 2/3 hit CUDA OOM in unrelated tests while
another tenant held most of that pair's memory; those tests passed alone, and
the clean runs used the idle pair. The speedup gate passes on pinned free GPUs;
the measured ratios, ranges and machine conditions are in
`docs/reports/performance.md`.
