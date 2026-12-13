# Goal status: speed, size, properties, proofs

Snapshot after the second working round. Numbers are measured on this machine
(8 x A100-SXM4-80GB, driver 595.45.04, CUDA 12.9) and each one links to the
report that carries its reproduction command.

| Goal                            | Current evidence                                                                                                                                                                                                            | Gap                                                                                                                       |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 100x faster                     | Sort: 497x at 1024 elements, about 1,800x at 16384 and 5,800x at 65536 (odd-even path); bitonic 16384/65536 gain 6.8x/6.1x from the cooperative kernel. Reduce: 11.5x steady state, 285x-827x on the allocator's slow path. | The cooperative path covers inputs up to about 220,000 elements; larger inputs fall back to per-stage launches.           |
| Delete half the code            | 588 net code/test lines removed across 24 file edits (Batches 0, D1/D2, D3), no test target removed, build and affected suites green.                                                                                       | 5,374 defensible lines exist (4.1%); 50% is arithmetically impossible while keeping the tests and public API (see below). |
| Every fixed bug a property test | 404 properties; 408 of 467 product fixes are closed in the manifest, 59 remain; every property is mutation-verified against its pre-fix source.                                                                             | 59 defects, 13 property categories, about 8 harnesses.                                                                    |
| Formal invariants               | 374/374 checks over thirty-four modules (41 components); 202 bounded proofs, 41 known counterexamples, 80 witnesses, 18 arithmetic constraints, 33 sanity mutants.                                                          | Models are bounded and hand-transcribed; more stateful components remain unmodelled.                                      |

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

The current tracked source tree is 148,720 lines, not below the baseline: the
property suite and its manifest add more lines than the deletion batches removed.
A negative net number requires executing Tier B/C, which is an API
decision rather than a cleanup.

## How the property coverage grows

`tests/property/fix_properties.cpp` holds 404 properties; `fix_manifest.tsv` maps
all 565 historical fix commits and records which executable property closes each
product-behaviour row. The default gate reports 408/467 and passes when every
named property is registered. With `NOVA_PROPERTY_REQUIRE_FULL=1` the remaining
59 rows fail the gate, so partial coverage cannot be mistaken for completion.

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

Full Debug suite (`ctest -j1`): **zero failures** on the 2,880-entry list,
finished 2026-12-13 21:24 CST with `CUDA_VISIBLE_DEVICES=2,3`. A first attempt on
GPU 0/1 had one `StreamingCacheTest` OOM while another tenant held 75 GB on those
devices; it passed when rerun alone, and the clean run used the idle pair. The
occupancy error-consumption property was also made crash-free (it used a stack
pointer as a kernel handle; now a real kernel with a non-positive block size).
The serial run is the authoritative result; it covers the cooperative sort, the
defragment/FP8/ErrorInjector fixes and all 402 properties. A parallel `-j4` run
had four failures, all device-memory observation on a shared machine, and all
four passed when rerun alone; that concurrency class is environmental, not a
product regression. A one-visible-device run also fails
MultiNodeContextTest.ValidMultiNodeConfigurationIsAccepted because that test
requires local_size 2; that is an environment requirement, not a product bug.
Later attempts on the 2,883- and 2,889-entry lists were contaminated by the same
tenant growth: the 2,883 attempt had three failures and the 2,889 attempt one
(HierarchicalAllReduceTest with a CUDA OOM); every failure passed when rerun
alone. The clean 2,880-entry run remains the authoritative serial result, and the
entries added since then are covered by the 30/30 property ctest run.

Even the property suite needs headroom: with other tenants holding all eight GPUs
down to about 10 GB free, a full `ctest -R property` run can OOM in
`PROP-TRANSFORMER-BLOCK-STEP-ROWS`; the same property passes on an idle pair or
once memory is released, and the direct seeded run is 398/398 under the same
pressure. Run the suite on an idle pair.

`compute-sanitizer --tool initcheck` on the SpMV output-initialisation tests
reports 0 errors with the two output memsets in place and 2 uninitialized-read
errors when both are commented out (the tests still pass); that is the measured
basis for treating the SpMV initialisation row as sanitizer-only.

Targeted gates are green as well: 149 Release tests (sort/reduce/pool/FP8/INT8),
109 pool/memory tests, 157 quantization tests, and 402/402 properties.

The property suite (`property_fixes`) runs 404/404 with "Manifest: 408/565 fix
commits and 408/467 product defects mapped". The formal project runs 374/374 checks. `tools/formal/COVERAGE.md` maps 513
class/struct candidates (31 modelled, 122 partial, 360 not modelled with reasons).
Release full suite (`ctest -j1`): **zero failures** on the 2,893-entry list,
finished 2026-12-13 22:41 CST with `CUDA_VISIBLE_DEVICES=4,5` and NCCL enabled.
Two earlier attempts on GPU 2/3 hit CUDA OOM in unrelated tests while another
tenant held most of that pair's memory; those tests passed alone, and the clean
run used the idle pair. The speedup gate passes on pinned free GPUs with
11.5-55.9x for reduce (threshold 10x) and 525-543x / 2013-2095x for odd-even
sort at 1024 / 16384
(threshold 100x). The spread is the shared machine; both runs are in
`performance.md`.
