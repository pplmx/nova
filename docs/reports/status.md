# Goal status: speed, size, properties, proofs

Snapshot after the second working round. Numbers are measured on this machine
(8 x A100-SXM4-80GB, driver 595.45.04, CUDA 12.9) and each one links to the
report that carries its reproduction command.

| Goal                            | Current evidence                                                                                                                                                                                                            | Gap                                                                                                                       |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 100x faster                     | Sort: 497x at 1024 elements, about 1,800x at 16384 and 5,800x at 65536 (odd-even path); bitonic 16384/65536 gain 6.8x/6.1x from the cooperative kernel. Reduce: 11.5x steady state, 285x-827x on the allocator's slow path. | The cooperative path covers inputs up to about 220,000 elements; larger inputs fall back to per-stage launches.           |
| Delete half the code            | 588 net code/test lines removed across 24 file edits (Batches 0, D1/D2, D3), no test target removed, build and affected suites green.                                                                                       | 5,374 defensible lines exist (4.1%); 50% is arithmetically impossible while keeping the tests and public API (see below). |
| Every fixed bug a property test | 50 properties; 48 of 467 product fixes are closed in the manifest, 419 remain; every property is mutation-verified against its pre-fix source.                                                                              | 419 defects, 13 property categories, about 8 harnesses.                                                                   |
| Formal invariants               | 207/207 checks over twelve real components; 120 bounded proofs, 22 known counterexamples, 39 witnesses, 26 sanity mutants.                                                                                                  | Models are bounded and hand-transcribed; more stateful components remain unmodelled.                                      |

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

The current tracked source tree is 132,261 lines, not below the baseline: the
property suite and its manifest add more lines than the deletion batches removed.
A negative net number requires executing Tier B/C, which is an API
decision rather than a cleanup.

## How the property coverage grows

`tests/property/fix_properties.cpp` holds 50 properties; `fix_manifest.tsv` maps
all 565 historical fix commits and records which executable property closes each
product-behaviour row. The default gate reports 48/467 and passes when every
named property is registered. With `NOVA_PROPERTY_REQUIRE_FULL=1` the remaining
419 rows fail the gate, so partial coverage cannot be mistaken for completion.

Every property is checked the hard way: the fix commit (or the exact pre-fix
expression, where a later refactor rewrote the lines) is restored, the target is
rebuilt, the property must fail, and the restored source must pass.

`PROP-KV-CACHE-ACCOUNTING` additionally runs an 81-seed sweep; it found the third
KV release-path defect (`merge_prefix_blocks` losing a fork's ownership record)
after the Z3 model had found the first two.

## Proofs that found defects

`tools/formal/` contains bounded Z3 models for shutdown budget, retry/backoff,
timeout accounting, memory-pool allocation and lifecycle, KV-cache block counters,
Buffer/unique_ptr ownership, the inference scheduler, block-manager slots/tables and
streaming-cache eviction. The models produced four counterexamples that were
reproduced against the real classes and fixed:

- repeated `free()` with prefix caching off drove `allocated_blocks` to -2 and
  `free_blocks` to 6 on a 4-block pool;
- freeing a forked sequence freed a block the source still held;
- `merge_prefix_blocks()` dropped a remaining fork's ownership after the source
  had been freed;
- `MemoryPool::defragment()` never reclaimed anything: every state its guard
  allowed had `offset == 0`, and the unreachable body also kept the old block
  size, so the fix added a high-water mark and updated the capacity.

The models are bounded (4-10 steps) and hand-transcribed. `tools/formal/README.md`
states the abstraction limits per model; none of the results is an unbounded
proof about the compiled binary.

## Verification state

Full Debug suite (`ctest -j4`, 2,866 registered tests): the run after D3 and the
third property batch finished with **zero failures**. The cooperative sort, the
defragment fix, and the fourth property batch landed after it; their targeted
gates are green (24 sort/reduce tests, 109 pool/memory tests, 50/50 properties),
and a fresh full-suite run is scheduled. Earlier `-j8` runs produced two
different environment-sensitive failures per run (out-of-memory in setup, or an
allocation-failure observation), all in suites that compare device-wide memory
snapshots; the machine is shared and the existing RUN_SERIAL list covers only
part of that class.

The property suite (`property_fixes`) runs 50/50 with "Manifest: 48/565 fix
commits and 48/467 product defects mapped". The formal project runs 207/207 checks.
The speedup gate passes with 12.0x for reduce (threshold 10x) and 542.8x / 357.4x
for odd-even sort at 1024 / 16384 (threshold 100x).
