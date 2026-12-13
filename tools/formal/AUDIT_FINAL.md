# Final global sign-off: four-batch Nova formal audit

**Date:** 2026-12-13

**Base:** `316b216` (repository HEAD while this report was written). The final remediation is
`316b216` ("remove fourth-audit fake proofs; align pool caps"); the four audit reports are
`AUDIT.md`, `AUDIT_2.md`, `AUDIT_3.md`, and `AUDIT_4.md`. Only this file was written; no model,
product code, test, README, or COVERAGE file was changed, and no commit was made.

**Method:** re-read the fourth-batch remediations and their C++ sources, checked the prior
high findings against the current files, ran the full suite and the language/format tooling, and
reviewed the README/COVERAGE counts. No C++ build and no GPU/ctest was run.

## Global sign-off

- The complete suite is **374/374, exit 0** — 202/202 proofs, 41/41 known counterexamples,
  80/80 reachability/witness checks, 18/18 arithmetic/formula constraints, 33/33 sanity
  mutants, **41 components, 34 modules**. This matches `README.md:36-41`,
  `README.md:1032-1037`, and `COVERAGE.md:24,708`.
- The candidate inventory is **513 = 31 modelled + 122 partial + 360 not modelled**
  (`COVERAGE.md:19-22`).
- All high-risk findings from the four audit rounds are **closed for the raw-tautology /
  fake-proof issue**: the definitions, guard-binding queries, literal historical rows, stale
  current-source claims, and the four-batch model/source mismatches were removed or rewritten.
- The suite is **usable as bounded evidence**, row by row, within each model's depth,
  abstraction and README limits. It is **not** an unbounded proof of Nova, not a refinement
  proof against C++ semantics, and not binary equivalence.
- Residual items are **bounded limitations and documentation residue**, not open high-risk
  proof failures. They are listed below.

## Audit coverage

The four batches now cover the whole formal suite:

| Batch | Modules                                                                                                                                       | Report       | Outcome                                                                                                                                                        |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1     | preemption, kv_cache, memory_pool, fp8, pipeline, graph_executor, memory_opt, metrics_health                                                  | `AUDIT.md`   | KV/FP8/graph/preemption/pipeline/memory-pool issues and the two formula models remediated; remaining rows are bounded                                          |
| 2     | retry, timeout_ctx, ownership, checkpoint, streaming_cache, comm_recovery, int8_quant, fft_activation                                         | `AUDIT_2.md` | retry liveness/history removed; checkpoint/fft rewritten; streaming weighted branch fixed; timeout/ownership limits explicit; comm/int8 arithmetic-categorized |
| 3     | pool_lifecycle, inference_scheduler, inference_block, calibrator, autotuner, beam_sampling, memory_defrag_mesh, observability                 | `AUDIT_3.md` | beam_sampling deleted; pool defragment rewritten with high_water; calibrator/observability/memory-defrag raw rows removed/demoted; autotuner FLT_MAX           |
| 4     | cublas_priority, graph, mesh_timeline, multinode_cache, nccl_importance, nccl_topology, optimizer, production_async, ring_attention, timeline | `AUDIT_4.md` | cublas per-pool caps; peer/cache/importance/topology/injector raw rows removed; optimizer/graph/ring history removed; timeline transition kept                 |

The suite went from 453/461 checks at the start of the remediations to 374 at this final state
because fake/literal rows were removed, not because failures were suppressed.

## High-finding status across the four batches

| Audit round  | High findings                                                                                                                                                                                                            | Status                             | Evidence                                                                                                                                                                                                                                                                                 |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AUDIT.md`   | KV stale current-source claims; FP8 stale E5M2; GraphExecutor masked `instantiated_`; preemption vacuous liveness; memory_opt/metrics tautologies; pipeline StageBalance; literal historical rows; MemoryPool Int/size_t | **closed**                         | Current/history split in `kv_cache.py` and source `8704f06`; FP8 current branch + historical labels; `f37d3cc` source fix; retry/preemption liveness rows removed; memory_opt/metrics are transition systems; pipeline 6.667 with six-slot limitation stated; MemoryPool caveat explicit |
| `AUDIT_2.md` | retry liveness; checkpoint fake decoder/checksum rows; FFT tautologies; streaming weighted branch; timeout/ownership limits; comm/int8 history                                                                           | **closed** (bounded limits remain) | `retry.py` liveness deleted; `checkpoint.py` byte-offset decoder; `fft_activation.py` plan/launch transitions; streaming `freed_blocks`; README limitations; comm/int8 `kind="arithmetic"`                                                                                               |
| `AUDIT_3.md` | beam_sampling all-definitional; calibrator/memory-defrag raw; pool defragment mismatch; observability raw; autotuner sentinel                                                                                            | **closed** (bounded limits remain) | `beam_sampling.py` deleted; calibrator four arithmetic rows; defrag rows removed; `pool_lifecycle.py` high_water/size fix; observability two formulas; `SENTINEL` exact FLT_MAX                                                                                                          |
| `AUDIT_4.md` | cublas total-vs-per-pool cap; mesh peer-matrix raw; multinode cache raw; nccl importance/topology raw; injector raw; optimizer/graph/ring literal histories                                                              | **closed**                         | `cublas_priority.py` three per-pool caps and 24-stream witness; peer-matrix rows removed; cache/importance/topology/injector raw rows removed; optimizer/graph/ring transition cores retained                                                                                            |

No high-severity model/source finding from the four reports remains open in the current
374-check suite. No row in the current suite has a raw `BoolVal(True)` proof query, a
`P && !P` contradiction, or a hand-written literal labelled as a source proof from the audited
sets. The remaining `proof` rows are transition invariants or one-step postconditions over
hand-transcribed models; the remaining historical rows are either concrete old-variant
transitions or have been removed.

## Fourth-batch spot audits

### cublas_priority

`build_pool` (`formal/cublas_priority.py:136-225`) now has three independent priority counters
and `per_pool_capacity = 8` (the default `pool_size_*2`), with every release checked against the
selected pool. The proof at `:199-225` covers each pool and the total `<= 3*capacity`; the
concrete witness at `:237-260` stores 8 low + 8 normal + 8 high = 24. That matches
`src/cuda/production/priority_stream.cu:76-87`, where the cap is `pool.size() < pool_size_*2`
inside the selected pool. No raw row remains.

Limits stated in README: one-object CublasContext lifetime only, not move construction/assign-
ment; duplicate-handle deduplication is not modelled; `pool_size_` is fixed at the default 8
(not symbolic). No new definitional proof was found.

### production_async

The injector raw contradictions and literal history were removed. What remains is:
`health snapshot used = total - free` and `memory-pressure CAS` as **arithmetic** rows
(`formal/production_async.py:120-143`), and the PinnedMemory transition system with the
live/size invariant and reset-failure/release witnesses (`:70-125`, `:150-195`). The PinnedMemory
rows are transition-based and match `include/cuda/async/pinned_memory.h`; the two health rows are
formula constraints, not source transitions. The ErrorInjector is now unmodelled; README and
COVERAGE say the injection rows were removed (`README.md:870-880`; `COVERAGE.md:448-451`).
No raw/definitional proof row remains.

### nccl_topology

The selection/NIC/communicator raw and formula rows were removed. The retained model is the
`NcclGroupHandle` transition system (`formal/nccl_topology.py:190-390`): fixed depth 0,
queued/ran counts, executed flag, destructor drains, and an old-variant trace for the historical
constructor-open bug. The group proofs are transition invariants and match
`src/cuda/nccl/nccl_group.cpp:15-33,130-192`; the historical old path is a concrete old variant,
not a current claim. The collective-selection functions are now unmodelled and are listed as
such in README/COVERAGE (`README.md:631-640`; `COVERAGE.md` selection entries). No raw row
remains.

### timeline

The TimelineExporter model (`formal/timeline.py:90-190`) tracks B/X/E counts, open stack depth,
export snapshot and pid, with begin/end/record/export/clear transitions. The fixed proofs at
`:335-370` cover count identities, no E on the fixed path, top-of-stack end, full export and
clear reset; the old-end/old-export/old-clear variants are concrete old-body abstractions and
their counterexamples match commits `185ce21`, `4b75ac7`, and `4ee4dd6`. No raw proof row was
found. The limitation is count-only abstraction: event names, timestamps, thread ids, insertion
order and JSON serialization are not modelled (`README.md:645-655`).

## Unmodelled items and documentation

README and COVERAGE explicitly list the remaining unmodelled areas: real CUDA/NCCL calls,
threads/mutexes, pointer identity and allocation failures, count-only event/queue abstractions,
the removed BeamSearch/importance/selection/injector rows, and the formula-only arithmetic
rows. The candidate table records 31 classes as modelled, 122 partial, 360 not modelled.

Low-severity documentation residue: the historical remediation subsections in `COVERAGE.md`
retain earlier totals (e.g., the 419/465-era notes) beside the current 374 summary at
`COVERAGE.md:24,708`; the authoritative summary and README are current. This is historical
provenance, not a model claim.

## Global trust summary

### Usable as bounded evidence

These are conditional on their stated bounds/abstractions and should be cited with those
limits:

- **Transition/lifecycle models:** preemption `extend_timeout` safety; KV current count/
  refcount/scan; MemoryPool fixed-path accounting and lifecycle; GraphExecutor recapture;
  timeout single-operation/capacity; ownership Buffer/unique_ptr; comm circuit/classifier;
  inference scheduler/block counters; pipeline bubble and 1F1B transcript; pool lifecycle
  (including the high_water defragment path); checkpoint byte-offset decoder; FFT plan/launch
  transitions; retry attempt/delay; streaming queue/threshold/count; TimelineExporter counts;
  CublasContext handle; PriorityStreamPool per-pool counters; PinnedMemory; NcclGroup.
- **Model-level arithmetic/formula results:** FP8 decoder arithmetic, INT8 formula rows,
  calibrator scale/zero-point rows, autotuner search/cache, observability bandwidth formulas,
  ring-attention grid/step arithmetic, graph BFS path, mesh init, MultiNode init/failure,
  NCCL context flags/rank.

### Not proofs

- The 18 `arithmetic` rows are formula constraints on encoded equations, not proofs about the
  compiled kernels or runtime.
- Any historical row is a bounded old-variant trace, not a current-source execution; literal
  history rows were removed rather than retained.
- The count-only models (TimelineExporter, streaming queue, priority pool, mesh init) do not
  establish event identity, ordering, serialization, handle identity, or real CUDA state.
- No row is an unbounded proof, a refinement proof against C++ semantics, or a binary
  equivalence check. The suite is a bounded model-checking artifact.

## Remaining limitations / open items

No high-risk model/source finding remains open from the four audits. The following are
**bounded limitations**, not open high findings:

- cublas move construction/assignment and duplicate-handle deduplication are unmodelled;
  `pool_size_` is the default instance.
- production ErrorInjector is unmodelled; only two health/pressure formulas and PinnedMemory
  remain.
- NCCL selection/NIC/communicator split is unmodelled; only NcclGroup and context flags/rank
  remain.
- Timeline is count-only, with no event names/timestamps/order/JSON.
- Arithmetic/formula rows are not source proofs; bounds and abstractions are listed in each
  model and README/COVERAGE.
- COVERAGE retains historical remediation totals in old sections; the current summary is 374.

## Reproducible evidence

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed:

```text
z3 5.5.0, 374 queries across 41 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        202/202 passed
known counterexamples reproduced (SAT): 41/41
reachability / witness checks:          80/80
arithmetic/formula constraints:         18/18
harness sanity mutants reported SAT:    33/33
total checks:                           374/374 passed
Result: PASS
```

Tooling:

```bash
cd /workspace/nova/tools/formal
.venv/bin/ruff check formal verify.py
.venv/bin/ruff format --check formal verify.py
.venv/bin/ty check

cd /workspace/nova
rumdl check tools/formal/AUDIT_FINAL.md
```

Observed: `ruff` all checks passed; `37 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

## Appendix A: final counts

| Item                   | Actual | README/COVERAGE                       |
| ---------------------- | ------ | ------------------------------------- |
| components             | 41     | 41 (`COVERAGE.md:708`)                |
| modules                | 34     | 34 (`COVERAGE.md:24`)                 |
| total checks           | 374    | 374 (`README.md:36-41`, `:1032-1037`) |
| proofs                 | 202    | 202                                   |
| counterexamples        | 41     | 41                                    |
| witnesses/reachability | 80     | 80                                    |
| arithmetic             | 18     | 18                                    |
| sanity                 | 33     | 33                                    |
| candidate classes      | 513    | 31+122+360 (`COVERAGE.md:19-22`)      |

## Appendix B: limits of this sign-off

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; model arithmetic was checked by Z3 only.
- The audit covers the four batches and their remediation commits; later source/model changes
  would require re-checking line numbers and model claims.
- The "proof" rows are bounded checks of hand-written abstractions, not a proof assistant's
  unbounded refinement of the compiled C++.
- This document does not claim unbounded verification, binary equivalence, or GPU/driver
  correctness.
