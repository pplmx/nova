# Third independent audit: eight additional Nova Z3 models

**Audit date:** 2026-12-13

**Base:** `0c6ef1c` (repository HEAD while this report was written). The models audited are
`pool_lifecycle`, `inference_scheduler`, `inference_block`, `calibrator`, `autotuner`,
`beam_sampling`, `memory_defrag_mesh`, and `observability`. Only this file was written; no
model, product code, test, README, or COVERAGE file was changed, and no commit was made.

**Method:** read each model and its cited C++ source instead of relying on README claims;
checked state variables, transitions and guards, whether an UNSAT follows from the modelled
system rather than from a query that restates its own definition, and whether historical SAT
rows are old-code models or literal arithmetic. Ran the full suite, `ruff`, `ty`, and `rumdl`;
used short in-process probes where a concrete model value or reachability counterexample was
needed. No C++ build and no GPU/ctest was run.

## Summary

- Full suite: **446/446 checks, exit 0** — 251/251 proofs, 73/73 known counterexamples,
  80/80 reachability/witness checks, 9/9 arithmetic/formula constraints, 33/33 sanity mutants,
  47 components.
- Tooling: `ruff check`, `ruff format --check`, and `ty check` pass; `rumdl` passes.
- Eight models were audited. **Five contain high-risk rows that cannot be used as proofs**:
  `beam_sampling` (almost every row is a definitional contradiction or a literal example),
  `calibrator` (histogram/inner-extent proof rows and several historical literals),
  `memory_defrag_mesh` (all defragmentation rows are raw contradictions or literals),
  `pool_lifecycle` (the fixed `defragment` model contradicts the current source), and
  `observability` (the untimed-kernel proof, DDR proof, and two historical rows).
  `autotuner` has a medium-high sentinel/model mismatch and literal historical rows.
- `inference_scheduler` and `inference_block` are transition-based and have no high-risk row
  found in this pass; their limitations are the documented FIFO/queue, KV-failure, and
  GPU-table-copy abstractions.

## Audit table

| Model                 | Main claims examined                          | Model refs                                        | Source refs                                                                                  | Verdict                                                                           |
| --------------------- | --------------------------------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `beam_sampling`       | beam stopping/counts, top-k/top-p             | `formal/beam_sampling.py:59-171`                  | `src/cuda/inference/beam_search.cpp:15-59,190-245,359-446`                                   | high-risk; proof rows are definitional/literal                                    |
| `calibrator`          | scale/zero-point, histogram, MSE, per-channel | `formal/calibrator.py:101-305`                    | `src/cuda/quantize/calibrator.cpp:19-438`                                                    | high-risk for histogram/extent/history rows; some formula checks credible         |
| `memory_defrag_mesh`  | defragment high-water, mesh init              | `formal/memory_defrag_mesh.py:96-207`             | `src/memory/memory_pool.cpp:349-400`; `src/cuda/mesh/device_mesh.cu:78-112`                  | defrag rows high-risk; mesh transitions credible                                  |
| `pool_lifecycle`      | defragment/clear/release/destructor/move      | `formal/pool_lifecycle.py:255-1010`, `:1038-1750` | `src/memory/memory_pool.cpp:45-300,349-400`                                                  | fixed defragment model contradicts source; other lifecycle proofs mostly credible |
| `observability`       | kernel stats, bandwidth/peak                  | `formal/observability.py:85-354`                  | `src/observability/kernel_stats.cpp:11-82`; `src/observability/bandwidth_tracker.cpp:95-199` | kernel-stats transition credible; untimed/DDR/history rows high-risk              |
| `autotuner`           | search min, cache                             | `formal/autotuner.py:96-490`                      | `include/cuda/performance/autotuner.h:44-116`; `src/cuda/performance/autotuner.cpp:100-273`  | search/cache transitions mostly credible; sentinel/history issues                 |
| `inference_scheduler` | batch/counters, decode progression            | `formal/inference_scheduler.py:130-760`           | `include/cuda/inference/scheduler.h:122-390`; `src/cuda/inference/block_manager.cpp:99-124`  | transition-based; no high-risk row found; documented abstractions                 |
| `inference_block`     | slots, KV blocks, create/append/free/forward  | `formal/inference_block.py:103-700`               | `src/cuda/inference/block_manager.cpp:60-163,246-285`                                        | transition-based; no high-risk row found; documented abstractions                 |

## Findings

### BeamSearch / sampling (`beam_sampling.py`)

**B-01 (model bug/wording overclaim, high): the model is a set of arithmetic assertions, not
a beam/top-k execution model.** Representative rows:

- `effective top-k is at most vocab_size and at least 1` (`formal/beam_sampling.py:63-72`)
  defines `eff = If(k < vocab, k, vocab)` and asserts `eff < 1 || eff > vocab`; UNSAT by
  the definition of `eff`. Source `min(top_k, vocab_size)` is at
  `src/cuda/inference/beam_search.cpp:290-320`; the model never executes the source selection.
- `top_p accepts exactly (0,1]` (`:73-83`) is the raw contradiction
  `p > 0 && p <= 1 && (p <= 0 || p > 1)`. Source validation is
  `beam_search.cpp:32-36`; no validation transition or error state is modelled.
- The historical `temperature=0 made probabilities NaN` row (`:84-95`) is
  `0 <= 0 && 1/0 != 1`; Z3 Real division by zero is unconstrained, so this does not model
  `exp((logit-max)/0)` or the old behaviour. It is a literal.
- `top_p=1 keeps all k; p<1 keeps a prefix` (`:96-114`) defines `kept_count` and asserts
  its complement; raw contradiction.
- `live hypothesis count never exceeds max_beams` (`:115-125`) asserts
  `live <= beams && live > beams`, with no beam state. Source `initialize_beams`/`prune_beams`
  (`beam_search.cpp:190-245`) is not modelled.
- `decode iterations ...` (`:126-137`) defines `iters = maxlen-prompt` and asserts
  `iters != maxlen-prompt`; definitional.
- The historical `max_beams=0` row (`:138-153`) is `0 < 1 && 0 == 0`; it does not model the
  old search.
- `finished beams and KV forks ...` (`:154-170`) asserts `fin <= beams` and the complement
  (`fin > beams`); raw.

No row in `beam_sampling` can be used as a source proof. The README claims "Proved live
hypotheses never exceed max_beams..." (`README.md:997-1003`) and lists the rows; that is an
overclaim. The model should either be rebuilt as a transition system or demoted to an
arithmetic/formula category and removed from the proof count.

### Calibrator (`calibrator.py`)

**C-01 (model bug/wording overclaim, high): several proof rows are definitional
contradictions.** The `histogram percentile is accepted exactly in (0,100]` row
(`formal/calibrator.py:200-212`) conjoins `p > 0`, `p <= 100`, and
`Not(p > 0 && p <= 100)`; UNSAT by construction, not a model of the constructor guard at
`src/cuda/quantize/calibrator.cpp:145-269`. The `inner extent product is checked against
INT_MAX` row (`:251-264`) conjoins `dim <= INT_MAX` with `Not(dim <= INT_MAX)`, likewise raw.
The `scale is positive`, `zero point inside`, and round-trip rows are formula checks over
hand-written `stabilized_scale`/`zero_point`/`quantized` functions, not executions of the
calibrator; they can be useful arithmetic observations but are not source-transition proofs.

**C-02 (model bug, high): historical rows are literal examples.** The `88416d2` zero-range
row (`:173-196`) uses fixed constants `0.001`, `3`, and a comparison of `0.001 <= 0`; it does
not model the old MSE search. `6ef1285` (`:213-227`), `2f07ae6` (`:229-250`), `afb9c34`
(`:265-282`), and `9b78f6d` (`:284-304`) are likewise literal arithmetic examples, not old
C++ bodies. Source history is `calibrator.cpp:19-438`. The README presents these under
"Proven"/"Historical counterexamples" (`README.md:675-700`), which overstates what the rows
establish; README does disclose that the history rows are arithmetic reproductions.

### MemoryPool defragmentation / DeviceMesh (`memory_defrag_mesh.py`)

**M-01 (model bug, high): every defragmentation proof row is a raw contradiction or a
literal.** `defrag is a no-op while live` (`formal/memory_defrag_mesh.py:96-110`) conjoins
`live`, `size_after == size_before`, and `size_after != size_before`. The historical
`eb4937c` row (`:111-132`) is `high_water > 0`, `high_water < old_size`,
`old_reclaimed == false`; it does not model the old loop. `shrunk block size equals
high_water` (`:133-147`) conjoins `new_size == used` with `new_size != used`. The
`total_available` row (`:148-160`) asserts `total != blocks[0]+blocks[1]+blocks[2]` while
defining `total` as that same sum. Source is `src/memory/memory_pool.cpp:349-400`.

The model's docstring correctly says the fixed source shrinks each used block to
`high_water` and updates `block.size`, but the checks do not encode a block/high-water state.
The defrag rows cannot be used as proofs. The mesh part (`build_mesh`, `:68-80`;
`mesh_checks`, `:162-207`) is a small transition system and is credible for the CAS
idempotence/fallback only; `device_mesh.cu:78-112` supports that abstraction.

### MemoryPool lifecycle (`pool_lifecycle.py`)

**P-01 (model bug, high): the fixed `defragment` model does not match the current source.**
`defragment_body` keeps `size{block_index}` unchanged (`formal/pool_lifecycle.py:417-443`,
line `:429`) and reallocates only when `offset > 0` (`:423-428`). Current
`MemoryPool::defragment()` uses `high_water` (`src/memory/memory_pool.cpp:374-392`):
it frees and reallocates each block with `high_water < size`, then sets
`block.size = used_size` (`:388`) and recomputes `total_available_` from the shrunken sizes
(`:394-399`). The model has no `high_water` state.

The `defragment_idle` witness (`formal/pool_lifecycle.py:814-838`) explicitly expects
`real0 == BLOCK_SIZE` and `total_available == BLOCK_SIZE` after allocate(1000), deallocate,
and defragment. The source would have `block.high_water = 1000`, `block.size = 1000`, and
`total_available = 1000` in that scenario. The model's "fixed" defragment is therefore the
old no-op behavior for an empty-but-used block, not the current source. The proof
`defragment while live changes nothing` (`:720-729`) is valid for the live guard, but the
current-source data-shrink path is not modelled. The clear/release/destructor and move
systems are transition-based and their historical traces (`:884-975`, `:1571-1740`) match the
cited commits; the defragment rows cannot be used as current-source proofs.

### Observability (`observability.py`)

**O-01 (model bug/wording overclaim, high): the untimed-kernel proof and DDR proof are
definitional.** `an untimed launch-only entry has no duration` (`formal/observability.py:251-262`)
is `0 == 0 && (0 != 0 || 0 != 0)`; UNSAT by raw arithmetic, not a transition of
`record_launch`/`get_stats` (`src/observability/kernel_stats.cpp:55-82`). The DDR row
(`:308-320`) defines `peak = clock*(bus/8)*2` and asserts `peak != 2*clock*(bus/8)`; raw
definitional contradiction. The kernel-stats proof at `:190-202` is a real transition
invariant and is credible; the source `record_kernel`/`record_launch` accounting is at
`kernel_stats.cpp:11-82`.

**O-02 (model bug, high): the historical DBL_MAX and cb4b7d1 rows are literal examples.**
`historical 729129b/1ca9c00` (`:233-250`) uses `1.797e308 > 0` and `0 == 0`; it does not
model the old default/sentinel path. `historical cb4b7d1` (`:321-340`) fixes clock/bus and
asserts `peak/2 != peak`; it does not model the old `clock*bus/8` body. The zero-elapsed row
(`:284-302`) is also a literal `0 == 0` and does not model the C++ division. The
`non-zero duration non-negative` (`:271-283`) and directional (`:341-353`) rows are formula
properties of the encoded formulas, not source-execution proofs.

### Autotuner (`autotuner.py`)

**A-01 (model bug, medium-high): `SENTINEL` is 1e30, not the source `FLT_MAX`.**
`formal/autotuner.py:48` sets `SENTINEL = 10**30`; source
`include/cuda/performance/autotuner.h:76` initializes `best_time_ms` with
`std::numeric_limits<float>::max()` (about `3.40282e38`). The measure guard requires
`time < SENTINEL` (`autotuner.py:132`), and the "never FLT_MAX" proof asserts
`best < 1e30` (`:263-269`). Candidate times between 1e30 and FLT_MAX are excluded by the
model, and the proof proves a different constant than the source sentinel. The search/cache
transitions are otherwise transition-based; the `_min_times` proof is a real effect of the
measure action.

**A-02 (model bug/wording overclaim, medium): historical and duplicate-candidate rows are
literal examples.** `historical: zero measurements returned the FLT_MAX sentinel`
(`:335-349`) is `0 == 0`, `10**30 == SENTINEL`, `0 <= 0`; it does not model the old
`tune_internal` loop. The duplicate-candidate row (`:354-368`) is `2*1 > 1 && 128 == 128`;
the old-cache row (`:473-489`) is `256 == 256`, `64 == 64`, `True`. Source
`autotuner.cpp:100-135` is not executed. The cache model (`:371-470`) is transition-based and
credible within its two-key abstraction.

### Inference Scheduler (`inference_scheduler.py`)

**S-01 (bounded limitation, low/medium): the batch model is an abstraction of a FIFO queue
and the token model is separate from the BlockManager.** The batch system
(`formal/inference_scheduler.py:130-525`) uses three symbolic sequence slots, pending/batch
sets and a `compose` action whose `takeN` parameters are nondeterministic; source `compose`
takes the FIFO front (`include/cuda/inference/scheduler.h:331-386`). The model's safety
invariants are order-independent and credible for counts, capacity, completion and free, but
they do not prove FIFO ordering. The decode system (`:542-760`) models
`on_token_generated` against a separate abstract `max_tokens`; it does not model the
BlockManager's `num_tokens` allocation or failure path. `30dac2e`'s old token path is a
concrete old-variant trace, not a current-source claim. No raw definitional proof row was
found.

### Inference BlockManager (`inference_block.py`)

**S-02 (bounded limitation, low/medium): KV allocation failure, LIFO slot choice and the GPU
table copy are abstracted.** The fixed system (`formal/inference_block.py:103-365`) tracks two
slots, three sequences and four KV blocks; `create_sequence`/`append_tokens`/`free_sequence`
and `forward_batch` have real transitions and match the table/KV counts in
`src/cuda/inference/block_manager.cpp:60-163,246-285`. However, a create whose KV blocks do
not fit is disabled rather than modelled as a throwing rollback (`:120-140`); the free-slot
choice is any free slot rather than the source `free_indices_.back()` LIFO
(`:180-210`); and `forward_batch` records the publication bound but does not model
`cudaMemcpyAsync`/events. The `db6f447` old-slot trace and `bdacdeb` overrun trace are
concrete old-variant paths and correspond to the cited commits. No raw definitional proof row
was found.

## Rows that cannot be used as proofs

Without a rewrite, the following rows are **not usable as source proofs**:

- `beam_sampling`: all rows (`formal/beam_sampling.py:63-170`) — definitional arithmetic or
  literal examples.
- `calibrator`: `histogram percentile ...` and `inner extent product ...`
  (`formal/calibrator.py:200-212`, `:251-264`) — raw contradictions; the historical rows
  (`:173-196`, `:213-227`, `:229-250`, `:265-282`, `:284-304`) — literal examples.
- `memory_defrag_mesh`: all defrag rows (`formal/memory_defrag_mesh.py:96-160`) — raw
  contradictions/literals. The mesh rows (`:162-207`) are separate and credible.
- `pool_lifecycle`: `defragment witness` and the current defragment path
  (`formal/pool_lifecycle.py:417-443`, `:814-838`) — does not match `memory_pool.cpp:374-399`;
  do not cite as a current-source defragment proof.
- `observability`: `an untimed launch-only entry has no duration`
  (`formal/observability.py:251-262`) — raw contradiction; `DDR double-pumping ...`
  (`:308-320`) — definitional; historical `729129b`/`1ca9c00` and `cb4b7d1` rows
  (`:233-250`, `:321-340`) — literal examples.
- `autotuner`: historical zero-measurement, duplicate-candidate and damaged-cache rows
  (`formal/autotuner.py:335-349`, `:354-368`, `:473-489`) — literal examples; the
  "never FLT_MAX" proof uses `1e30`, not `FLT_MAX` (`:48`, `:263-269`).

Rows not listed above are credible within the stated abstractions and README limitations.

## Trust ranking

| Rank | Area                                                                           | Trust                           | Why                                                                                         |
| ---- | ------------------------------------------------------------------------------ | ------------------------------- | ------------------------------------------------------------------------------------------- |
| 1    | `inference_block` fixed slot/KV accounting                                     | high within 2 slots/4 KV blocks | Transitions match `block_manager.cpp:60-163,246-285`; KV failure/LIFO/GPU copy limitations  |
| 2    | `inference_scheduler` batch counters/capacity/complete/free                    | high within 3 ids/2 batch       | Transitions match `scheduler.h:122-169,302-390`; FIFO/queue order not proved                |
| 3    | `pool_lifecycle` clear/release/destructor/move                                 | high within 2 blocks            | Strong transition traces for `9cb64ae`/`637c020`; defragment path is wrong                  |
| 4    | `observability` kernel-stats accounting                                        | medium-high                     | The `record_kernel`/`record_launch` transition invariant is real; untimed/peak rows are not |
| 5    | `autotuner` search/cache transitions                                           | medium                          | Search/cache effects are real; sentinel is wrong and historical rows are literal            |
| 6    | `calibrator` scale/zero-point formulas                                         | medium                          | Formula arithmetic is consistent; histogram/extent "proofs" and histories are not           |
| 7    | `memory_defrag_mesh` mesh init                                                 | medium                          | Mesh transitions credible; all defrag rows are raw                                          |
| 8    | `beam_sampling`, `pool_lifecycle` defragment, `observability` untimed/DDR rows | **not usable as proofs**        | Definitional contradictions/literals or a source mismatch                                   |

## Priority fixes

1. **P0 — beam_sampling:** rebuild as beam/top-k/top-p transitions with an error/empty
   witness, or move all rows to the arithmetic category and remove them from the proof count.
   The current model cannot support any of its README claims.
2. **P0 — pool_lifecycle defragment:** add `high_water`/shrunken-size state and make
   `defragment_idle` match `memory_pool.cpp:374-399`; then re-run the consistency proof.
3. **P0 — memory_defrag_mesh:** replace the defrag rows with a real high-water/shrink transition
   or remove them from the proof count; keep the separate mesh model.
4. **P1 — calibrator/observability/autotuner:** demote raw contradiction and literal-history
   rows to arithmetic checks, or implement the actual histogram, untimed-sentinel, peak, and
   cache paths. The autotuner sentinel should be `FLT_MAX` (or the proof should be renamed to
   the 1e30 abstraction).
5. **P1 — README claims:** remove "Proved" from the rows listed above and quote only the
   transition-based results; the current README result table gives all rows a PASS status
   without distinguishing proof from arithmetic or literal history.

## Reproducible evidence

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed:

```text
z3 5.5.0, 446 queries across 47 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        251/251 passed
known counterexamples reproduced (SAT): 73/73
reachability / witness checks:          80/80
arithmetic/formula constraints:         9/9
harness sanity mutants reported SAT:    33/33
total checks:                           446/446 passed
Result: PASS
```

Tooling:

```bash
cd /workspace/nova/tools/formal
.venv/bin/ruff check formal verify.py
.venv/bin/ruff format --check formal verify.py
.venv/bin/ty check

cd /workspace/nova
rumdl check tools/formal/AUDIT_3.md
```

Observed: `ruff` all checks passed; `38 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

## Appendix A: check counts

| Component                | Total | Proofs | Counterexamples | Witnesses | Sanity |
| ------------------------ | ----- | ------ | --------------- | --------- | ------ |
| `memory/lifecycle`       | 16    | 6      | 3               | 4         | 3      |
| `memory/move`            | 13    | 6      | 1               | 3         | 3      |
| `inference/sched`        | 22    | 15     | 2               | 3         | 2      |
| `inference/block`        | 15    | 8      | 2               | 3         | 2      |
| `quantize/calib`         | 11    | 6      | 5               | 0         | 0      |
| `autotuner`              | 10    | 3      | 3               | 4         | 0      |
| `inference/beam`         | 4     | 3      | 1               | 0         | 0      |
| `inference/sampling`     | 4     | 3      | 1               | 0         | 0      |
| `memory/defrag`          | 4     | 3      | 1               | 0         | 0      |
| `mesh/lifecycle`         | 4     | 3      | 0               | 1         | 0      |
| `observability/stats`    | 9     | 5      | 3               | 1         | 0      |
| `observability/timeline` | 12    | 5      | 2               | 3         | 2      |

Counts were parsed from the `verify.py` table by component and kind. The third-batch models
cover 124 of the 446 checks.

## Appendix B: limits of this audit

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; model arithmetic was checked by Z3 only.
- The audit covers the eight requested models; other modules are outside this batch.
- Classifications are about whether the model supports the named property, not whether the
  C++ has a defect. Historical rows are treated as historical only when the model contains
  the old transition/body.
- Line numbers are those at `0c6ef1c`; future source/model moves require re-checking them.
