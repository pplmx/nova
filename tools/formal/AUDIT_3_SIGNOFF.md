# Final sign-off: third formal-audit remediation

**Date:** 2026-12-13

**Base:** `e8af5fa` (repository HEAD while this report was written). The remediation under
review is `e8af5fa` ("remove third-audit fake proofs; fix defrag model"); the preceding audit
is `tools/formal/AUDIT_3.md`. Only this file was written; no model, product code, test, README,
or COVERAGE file was changed, and no commit was made.

**Method:** read the changed models and the cited C++ source, checked the former high-risk
rows, ran the full suite and the language/format tooling, and used in-process probes for the
fixed defrag state. No C++ build and no GPU/ctest was run.

## Executive sign-off

- Current suite: **419/419 checks, exit 0** — 232/232 proofs, 59/59 known counterexamples,
  80/80 reachability/witness checks, 15/15 arithmetic/formula constraints, 33/33 sanity
  mutants, **44 components, 34 modules**. This matches `README.md:36-46`,
  `README.md:1055-1060`, and `COVERAGE.md:24,694`.
- The high-risk rows from AUDIT_3 are **closed for the raw-tautology / fake-proof issue**:
  `beam_sampling` was deleted; `calibrator`, `observability`, and `memory_defrag_mesh` removed
  their raw contradictions/literal history (the remaining calibrator/observability rows are
  labelled arithmetic); `pool_lifecycle` now tracks `high_water` and shrinks `real`/`size`
  correctly; `autotuner` uses FLT_MAX and removed its literal historical rows.
- The fixed defrag witness now expects `size = real = 1000`, `high_water = 0`,
  `total_available = 1000` after allocate(1000)/deallocate/defragment, matching
  `src/memory/memory_pool.cpp:374-399`. The model tracks `high0/high1`, updates them on
  allocation, and resets them on defragment.
- No new raw `BoolVal(True)` query or definitional contradiction was found in the fixed
  `pool_lifecycle`, `calibrator`, `observability`, `autotuner`, or remaining `memory_defrag_mesh`.
  `inference_scheduler` and `inference_block` remain transition-based; their limitations are
  documented below.
- **Sign-off: approved as bounded evidence within the stated abstractions.** This is not an
  unbounded proof of the C++ runtime.
- Two low-severity documentation residues remain: `COVERAGE.md:629` still says BeamSearch/TopK
  have a `beam_sampling.py` model, and `COVERAGE.md:684` retains the old 446-check count, while
  the same file's summary (`:24`, `:694`) correctly says 419 and beam removal. The README and
  the live suite are correct; only those stale COVERAGE notes need cleanup.

## High-finding status

| AUDIT_3 finding                                              | Status     | Evidence                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------------------ | ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| B-01: `beam_sampling` rows were definitional/literal         | **closed** | `formal/beam_sampling.py` is deleted; `verify.py` no longer imports it, and the suite has 34 modules/44 components. `README.md:990-993` records the removal. No proof row remains to cite.                                                                                                                                                                     |
| C-01/C-02: calibrator raw contradictions and literal history | **closed** | `formal/calibrator.py:109-170` retains only four **arithmetic** rows (scale positive, zero point clamp, constant/asymmetric round-trip); the histogram-percentile and inner-extent contradictions and all five literal historical rows were removed. No calibrator proof/history row remains. README says these are formula constraints (`README.md:675-700`). |
| M-01: `memory_defrag_mesh` defrag rows were raw/literal      | **closed** | `formal/memory_defrag_mesh.py:89-150` now contains only the DeviceMesh init model; the defrag proof/history rows were removed. `README.md:948-955` says defrag moved to `pool_lifecycle.py`.                                                                                                                                                                   |
| P-01: fixed `pool_lifecycle` defragment contradicted source  | **closed** | `formal/pool_lifecycle.py:431-480` now has `high0/high1`, allocation updates `high = max(high, new_offset)`, and fixed defragment uses `high_water`, sets `size = used` and `real = used` when shrinking, resets `offset/high` when used, and recomputes `total_available` from `size - offset`. Source `src/memory/memory_pool.cpp:374-399` does the same.    |
| O-01/O-02: observability untimed/DDR/literal rows            | **closed** | `formal/observability.py` retains one kernel-stats **proof** (`:190-202`) and one witness, plus two **arithmetic** formula rows (`:238-270`); the untimed-sentinel proof, DDR definitional proof, and DBL_MAX/cb4b7d1/zero-elapsed literal rows were removed. README labels the two bandwidth rows arithmetic (`README.md:880-890`).                           |
| A-01/A-02: autotuner 1e30 sentinel and literal history       | **closed** | `formal/autotuner.py:48` is the exact FLT_MAX decimal `340282346638528859811704183484516925440`; the search guard and `_inv_search_complete` use that constant. The zero-measurement/duplicate-candidate/damaged-cache literal rows were removed; search and cache transitions remain (`:311-430`).                                                            |

## Spot audit 1: `pool_lifecycle.py` defragment

The model state now includes `high0/high1` (`formal/pool_lifecycle.py:112-125`) and
`defragment_body` (`:431-480`) implements the source contract:

- `used = high_water`; `active = block exists && used > 0`;
- `reallocated = active && used < size`;
- `new_size = used` when reallocated, otherwise `size`;
- `real = used` when reallocated; `gen` increments only then;
- `offset = 0`, `high = 0` for an active block;
- `total_available = sum(size - offset)`.

The source `MemoryPool::defragment()` (`src/memory/memory_pool.cpp:374-399`) skips
`!ptr || high_water == 0`, and only when `high_water < size` allocates/copies the used prefix,
frees the old pointer, sets `block.size = used_size`, then resets `offset`/`high_water` and
recomputes `total_available_` from `block.size - block.offset`. The model's values and
ordering match for the no-live-allocation path.

The `defragment_idle` witness (`formal/pool_lifecycle.py:852-875`) allocates 1000 bytes,
deallocates, then defragments, and now asserts `gen0 = 1`, `real0 = size0 = 1000`,
`high0 = 0`, `total_available = 1000`. The current suite prints the matching witness row
(`README.md:1286`). This closes P-01. The live-allocation guard proof
(`_inv_defragment_is_noop`) and the clear/release/destructor/move systems are unchanged and
remain transition-based. The `buggy_defragment` variant still uses the old offset-based path
for the historical replay; it is not the fixed path.

Residual limitation: the model tracks `real` and `size` as integers, not the actual CUDA
pointer/reallocation; it does not model `cudaMalloc`/`cudaMemcpy` failure or the physical
address change. README states block-size arithmetic, not allocation/pointer stability, as the
limit. This is a bounded model, not a source-execution proof.

## Spot audit 2: `calibrator.py`

Only four rows remain, all `kind="arithmetic"` (`formal/calibrator.py:109-170`):

- scale positive and at least `1e-6` over the hand-written `stabilized_scale`;
- asymmetric zero point inside `[-127,127]`;
- constant symmetric round-trip within half a step;
- in-range asymmetric round-trip within `scale/2`.

The raw contradictions (`p > 0 && p <= 100 && !(p > 0 && p <= 100)`, `dim <= INT_MAX &&
!(dim <= INT_MAX)`) and all five literal historical rows are gone. The formulas follow
`src/cuda/quantize/calibrator.cpp:19-143`; the remaining row types are arithmetic constraints,
not constructor/GPU transition proofs. README explicitly labels them arithmetic and says no
calibrator history is claimed (`README.md:675-700`). No new definitional contradiction was
found in the remaining rows.

## Spot audit 3: `observability.py`

The kernel-statistics transition remains: `record_kernel`/`record_launch`/`reset` with
`invocations`, total/min/max/avg and blocks, and one proof for
`min <= avg <= max` and `total = avg * invocations` (`formal/observability.py:190-202`).
This is a real one-step invariant over the source accounting in
`src/observability/kernel_stats.cpp:11-82`; the zero-duration witness is also credible.

The two bandwidth rows are now `kind="arithmetic"`:
`size*1000/(elapsed*1e9) >= 0` for positive elapsed, and the `0.9/0.95` directional peak
bounds (`:238-270`). The former untimed-launch proof (`0 == 0 && (0 != 0 || 0 != 0)`), DDR
definitional proof, DBL_MAX history, cb4b7d1 history, and zero-elapsed literal are removed.
No raw proof row remains. The kernel-stats proof is bounded to the abstract records; the
arithmetic rows are formula-level and README says so (`README.md:880-890`).

## Spot audit 4: `autotuner.py`

`SENTINEL` is now the exact FLT_MAX value (`formal/autotuner.py:48`), and the measure guard
(`:117-136`) and `_inv_search_complete` (`:260-270`) use it. The search model tracks four
symbolic times, updates `best` only on a strictly smaller value, and proves the final best is
the minimum; the cache model remains a two-key transition system with save/load/overwrite/clear
witnesses. These match `include/cuda/performance/autotuner.h:44-116` and
`src/cuda/performance/autotuner.cpp:100-273` within the four-candidate/two-key abstraction.

The literal zero-measurement, duplicate-candidate, and damaged-cache rows were removed; no
historical row remains. The search proof is now about the FLT_MAX sentinel, not the former
1e30 abstraction. Residual limitation: the model uses four candidates rather than the source
5x9 loop and two cache keys; it does not model the actual cache parser or `std::stoi`/`stof`
failure. README/COVERAGE document the bounds; no new tautology was found.

## Other models

- **inference_scheduler** (`formal/inference_scheduler.py:130-760`): batch counters, capacity,
  complete/free and decode transitions remain credible within the documented 3-sequence,
  max-batch-2, set-not-FIFO abstraction. `scheduler.h:122-169,302-390` is the source. The
  old-static and old-token historical traces are concrete old-variant paths, not current
  source claims. No raw definitional proof row was found.
- **inference_block** (`formal/inference_block.py:103-700`): slot/KV/table/create/append/free/
  forward transitions remain credible within the 2-slot, 3-sequence, 4-KV-block abstraction;
  `block_manager.cpp:60-163,246-285` is the source. KV allocation failure is disabled rather
  than modelled as a throwing rollback; free-slot choice is any free slot rather than LIFO;
  GPU table copy/events are not modelled. `db6f447` and `bdacdeb` old traces correspond to
  the cited commits. No raw definitional proof row was found.
- **memory_defrag_mesh** now covers only DeviceMesh init (`formal/memory_defrag_mesh.py:89-150`);
  the defrag rows were removed. The mesh invariants (`initialize` idempotence, count >= 1)
  are transition-based and match `src/cuda/mesh/device_mesh.cu:78-112` within flags/count
  abstraction.

## Residual items

| ID   | Item                                                                                              | Status                       | Impact                                                                                                                                                             |
| ---- | ------------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| R-01 | `COVERAGE.md:629` still claims BeamSearch/TopK/TopP have a `beam_sampling.py` model with 8 checks | **open, documentation only** | The model is deleted and the live suite has no beam component. The stale sentence contradicts `COVERAGE.md:689` and the 419-check suite; fix the inventory row.    |
| R-02 | `COVERAGE.md:684` still says 446/251/73/80/9 counts in the remediation notes                      | **open, documentation only** | The same file's summary (`:24`, `:694`) correctly says 419/232/59/80/15. This is stale history text, not a model claim.                                            |
| R-03 | pool/autotuner/inference models are bounded abstractions                                          | bounded limitation           | High-water/pointer identity, four-candidate search, FIFO/queue, KV failure, GPU copy and allocation failures remain outside the model; README states these limits. |

No model/code high-risk item remains open from AUDIT_3. R-01/R-02 are documentation cleanup
items; they do not affect the 419-check run or the proof rows.

## Trust ranking

| Rank | Area                                                  | Trust                           | Why                                                                                    |
| ---- | ----------------------------------------------------- | ------------------------------- | -------------------------------------------------------------------------------------- |
| 1    | `inference_block` fixed slot/KV accounting            | high within 2 slots/4 KV blocks | Transitions match `block_manager.cpp:60-163,246-285`; KV failure/LIFO/copy limits      |
| 2    | `inference_scheduler` batch/counters/decode           | high within 3 ids/2 batch       | Transitions match `scheduler.h:122-169,302-390`; queue order/token integration limited |
| 3    | `pool_lifecycle` clear/release/destructor/move/defrag | high within 2 blocks            | Fixed high_water/size path now matches `memory_pool.cpp:349-400`; no pointer identity  |
| 4    | `observability` kernel-stats accounting               | medium-high                     | Real transition invariant; bandwidths are arithmetic formulas, not source proofs       |
| 5    | `autotuner` search/cache                              | medium-high                     | Real transitions and exact FLT_MAX sentinel; four-candidate/two-key abstraction        |
| 6    | `calibrator` formula rows                             | medium                          | Correct arithmetic over the encoded formulas; no constructor/GPU transition            |
| 7    | `memory_defrag_mesh` DeviceMesh init                  | medium                          | Credible idempotence/count transitions; no defrag rows remain                          |
| 8    | `COVERAGE.md` stale notes                             | low                             | Documentation only                                                                     |

## Reproducible evidence

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed:

```text
z3 5.5.0, 419 queries across 44 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        232/232 passed
known counterexamples reproduced (SAT): 59/59
reachability / witness checks:          80/80
arithmetic/formula constraints:         15/15
harness sanity mutants reported SAT:    33/33
total checks:                           419/419 passed
Result: PASS
```

Tooling:

```bash
cd /workspace/nova/tools/formal
.venv/bin/ruff check formal verify.py
.venv/bin/ruff format --check formal verify.py
.venv/bin/ty check

cd /workspace/nova
rumdl check tools/formal/AUDIT_3_SIGNOFF.md
```

Observed: `ruff` all checks passed; `37 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

Defrag probe (model values after the fixed witness path):

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from formal import pool_lifecycle
from formal.bmc import concrete_path, solve, eval_expr

p = concrete_path(pool_lifecycle.build_lifecycle_system("fixed"), [
    ("allocate0", {"block": 0, "bytes": 1000}),
    ("deallocate0", {}),
    ("defragment_idle", {}),
])
v = solve(p)
for name in ("high0", "real0", "size0", "total_available"):
    print(name, eval_expr(v.model, p.states[-1][name]))
PY
```

Observed: `high0 0`, `real0 1000`, `size0 1000`, `total_available 1000`, matching
`memory_pool.cpp:374-399` and the registered witness. (The exact step names are the model's
`allocate0`/`deallocate0` helpers; the suite's own witness row is the authoritative check.)

## Appendix A: counts

| Component                | Total | Proofs | Counterexamples | Witnesses | Arithmetic | Sanity |
| ------------------------ | ----- | ------ | --------------- | --------- | ---------- | ------ |
| `memory/lifecycle`       | 16    | 6      | 3               | 4         | 0          | 3      |
| `memory/move`            | 13    | 6      | 1               | 3         | 0          | 3      |
| `inference/sched`        | 22    | 15     | 2               | 3         | 0          | 2      |
| `inference/block`        | 15    | 8      | 2               | 3         | 0          | 2      |
| `quantize/calib`         | 4     | 0      | 0               | 0         | 4          | 0      |
| `autotuner`              | 7     | 3      | 0               | 4         | 0          | 0      |
| `memory/defrag`          | 0     | 0      | 0               | 0         | 0          | 0      |
| `mesh/lifecycle`         | 4     | 3      | 0               | 1         | 0          | 0      |
| `observability/stats`    | 4     | 1      | 0               | 1         | 2          | 0      |
| `observability/timeline` | 12    | 5      | 2               | 3         | 0          | 2      |

Total 419 checks; 232 proofs, 59 counterexamples, 80 witnesses/reachability, 15 arithmetic,
33 sanity. `memory/defrag` is no longer a component; the module remains for DeviceMesh only.

## Appendix B: limits of this sign-off

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; the model probe executes the abstract transition system only.
- The audit covers the high findings from AUDIT_3 and the remediated models; inference models
  were spot-checked against their source and the registered limitations.
- Line numbers are those at `e8af5fa`; future source/model moves require re-checking them.
- Nothing here claims unbounded verification, refinement against C++ semantics, or binary
  equivalence.
