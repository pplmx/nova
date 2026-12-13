# Independent audit of the Nova Z3 model suite

**Audit date:** 2026-12-13

**Audit base:** commit `5adb503` (the repository HEAD while this report was written). The
models audited here are unchanged from `32b76f9` to `5adb503`; the C++ sources cited
below are unchanged across that range. The README was being edited by another agent
during the audit, so README line numbers are pinned to `5adb503`. The full-suite run
quoted in the reproductions is the current `5adb503` suite (461 checks). The
`32b76f9` README reports 453 checks, which is consistent with the eight checks added
by the later beam/sampling commit.

**Scope:** the eight representative models requested by the review brief:
`preemption`, `kv_cache`, `memory_pool`, `fp8`, `pipeline`, `graph_executor`,
`memory_opt`, and `metrics_health`. No product code, model, `verify.py`, or test was
modified; this file is the only deliverable. No build or commit was performed.

**Method:** read the model code and the corresponding C++ source, not the README
claims. For each model, check state variables, transitions, guards, the semantics of
UNSAT, and whether a SAT trace is an execution of the cited source revision. A model
was only credited when the checked property was encoded independently of the answer.
Small experiments were run in `/tmp` against the checked-in Z3 environment; they did
not write into the repository.

## Executive summary

- Eight models were audited, covering 110 of the suite's 461 checks in the audited run.
- The suite is not globally vacuous: `verify.py` exits 0 and every expected verdict is
  observed. That does not make every row a proof. Five findings are high impact:
  two models still encode pre-fix source behaviour as a current finding (`kv_cache`,
  `fp8`), one model silently corrects away a source defect (`graph_executor`), one
  liveness property is logically vacuous (`preemption`), and two of the newest
  models are arithmetic scripts rather than transition systems (`memory_opt`,
  `metrics_health`).
- Trust is uneven. The strongest rows are the FP8 E4M3 decoder checks, the KV block
  counter and fragmentation-scan checks, the MemoryPool fixed-path accounting
  identities, the pipeline bubble arithmetic, the core `extend_timeout` proofs, and
  the GraphExecutor parameter-bound check. The weakest are the two compact
  arithmetic models and every row that presents a hand-written example as a
  reproduced historical execution.

## Audit table

| Model            | Representative claim audited                                                            | Model reference                                        | C++ source reference                                                                                                   | Result                                                                                                                                                                  | Classification                                        |
| ---------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `preemption`     | Non-positive `extend_timeout` is refused; budget/remaining accounting; deadlock freedom | `formal/preemption.py:138-173`, `:242-326`, `:369-598` | `src/cuda/preemption/preemption_handler.cpp:341-395`, `:518-552`                                                       | Core safety proofs supported; deadlock query vacuous; `cfg >= 0` precondition added by the model                                                                        | model bug (deadlock), bounded limitation (`cfg >= 0`) |
| `kv_cache`       | Block-count conservation, prefix ref-count release, fragmentation scan                  | `formal/kv_cache.py:130-375`, `:558-812`, `:846-1070`  | `include/cuda/memory/kv_cache_allocator.h:303-497`, `:731-768`, `:847-880`                                             | Count and scan models mostly faithful; two "current" release-path counterexamples describe the pre-`8704f06` code                                                       | model bug, wording overclaim                          |
| `memory_pool`    | Bump-offset accounting, rewind bug, caller-size bug                                     | `formal/memory_pool.py:126-340`, `:527-720`            | `src/memory/memory_pool.cpp:95-252`; `include/cuda/memory/memory_pool.h:139-158`                                       | Fixed-path identities supported within 2x64-byte/3-slot abstraction; caller-size trace uses mathematical integers, not `size_t`                                         | bounded limitation                                    |
| `fp8`            | E4M3/E5M2 encode-decode, subnormals, specials, historical carries                       | `formal/fp8.py:104-433`                                | `include/cuda/quantize/fp8_types.hpp:92-320`                                                                           | E4M3 subnormal proof supported; E5M2 "new findings" describe pre-`a9999f2` code; special-code check is definitional                                                     | model bug, wording overclaim                          |
| `pipeline`       | Bubble formula, 1F1B coverage, ActivationBuffer lifetime, StageBalance history          | `formal/pipeline.py:104-520`                           | `src/cuda/pipeline/pipeline_scheduler.cpp:72-167`; `activation_buffer.cpp:13-86`; `stage_balance.cpp:16-166`           | Bubble arithmetic supported; 1F1B is a K=2,M=2 transcript; StageBalance old mean is 6.667, not the claimed 3.333; negative-stage "counterexample" is literal arithmetic | model bug, bounded limitation                         |
| `graph_executor` | Handle ownership, reset, parameter slots                                                | `formal/graph_executor.py:88-450`                      | `src/cuda/production/graph_executor.cu:7-186`                                                                          | Parameter bound supported; ownership proof masks `instantiated_` not being cleared by `end_capture`                                                                     | model bug (masked source defect)                      |
| `memory_opt`     | Accumulation readiness/reset, compressor capacity/ratio                                 | `formal/memory_opt.py:60-178`                          | `src/cuda/memory_opt/memory_optimizer.cpp:39-207`                                                                      | Not a transition system; proof queries are arithmetic tautologies or literal examples                                                                                   | model bug                                             |
| `metrics_health` | Snapshot arithmetic, health thresholds                                                  | `formal/metrics_health.py:61-200`                      | `include/cuda/performance/memory_metrics.h:44-50`; `src/cuda/memory_error/memory_error_handler.cpp:98-107`, `:189-209` | Not a transition system; "proofs" compare a definition with its own negation; zero-total case does not model division                                                   | model bug                                             |

## Findings

### F-01: KV cache model still describes the pre-`8704f06` `free()` as current code

**Class:** model bug and wording overclaim. **Severity:** high.

The model docstring says `free()` calls `merge_prefix_blocks()` before the
`ref_count > 1` loop, so a forked block is freed while the source still holds it
(`formal/kv_cache.py:14-23`, `:43-46`). The `code` variant implements that old
ordering in `free_fork` (`formal/kv_cache.py:611-627`) and the check at
`formal/kv_cache.py:758-794` asserts that the fork-free leaves `in_use_b = false` and
the source-free ends with `allocated = -1` and two free-list pushes.

Current source does not do this. `KVCacheAllocator::free()` erases the sequence
entry unconditionally (`include/cuda/memory/kv_cache_allocator.h:467-468`), removes
the sequence from `shared_by` (`:480-483`), decrements one reference and continues
when `ref_count > 1` (`:485-490`), and only frees on the last reference (`:493`).
The comment at `:462-479` records that the old loop was fixed. Commit `8704f06`
("free one reference per holder in the KV cache", 2026-12-12) introduced the current
body; `723c1dc` fixed the related stale `shared_by` list. The same drift affects the
prefix-caching-off double free: the model's `prefix_off` variant leaves the entry in
place (`formal/kv_cache.py:196-216`) and the check at `:503-542` asserts
`allocated = -2`, `free = 6`; current `free()` erases the entry at `:467-468` before
the loop, so a second call returns at `:457-460`.

Minimal trace for the fork case:

```text
allocate(seq0, 2 blocks); fork_prefix_blocks(seq0, seq1, 1); free(seq1)
current source: B.shared_by loses seq1, ref_count 2 -> 1, B stays in_use
model "code":   in_use_b = false, b_free_pushes becomes 1
```

Consequence: README `:260` ("current code variant violates the last two"),
`:267-282` ("New counterexamples"), and `:1059` describe fixed code as live defects.
The model is still useful as a historical replay if relabelled "pre-`8704f06`".
Recommended correction: keep the old variant as `historical_code`, add a
`current` variant that follows `:454-497`, and regenerate README rows. Do not claim
a current production defect from these SAT results.

### F-02: FP8 E5M2 "new findings" are also pre-fix history

**Class:** model bug and wording overclaim. **Severity:** high.

The model docstring says the E5M2 encoder still folds the exponent into the mantissa
and that the decoder has no `exp_bits == 0` branch (`formal/fp8.py:11-16`, `:22-28`).
`_e5m2_magnitude` consequently uses the normal formula for every non-special field
(`formal/fp8.py:126-135`). The two "new finding" checks are at
`formal/fp8.py:231-252` (decode `0x01` as 3.81469727e-05) and `:383-414`
(encode 2^-16 as bits 0x10).

Current source has both fixes. The E5M2 encoder has the `exp <= 0` subnormal branch
at `include/cuda/quantize/fp8_types.hpp:244-262`, and the decoder has the
`exp_bits == 0` branch at `:307-314`. Commit `a9999f2`
("FP8 E5M2 subnormals follow the IEEE layout", 2026-12-13) added them; its code
comment explicitly says the bounded model and the host probe found the defect. At
current HEAD, `FP8E5M2::from_bits(0x01)` returns 1.52587891e-05 and
`FP8E5M2(2^-16).to_bits()` returns 0x01, not the values in the model's trace and in
README `:503-504`, `:519-530`, `:1071-1072`.

Consequence: the two rows marked "new finding" are historical, not current. The
E4M3 subnormal proof (`formal/fp8.py:214-229`) and the E4M3 carry/subnormal history
are unaffected as history, but the "host probe confirms" claim must be regenerated
against `a9999f2`. Recommended correction: rename the E5M2 rows to
`historical_pre_a9999f2`, update the E5M2 model to the current two branches, and
rerun the probe.

### F-03: GraphExecutor model hides a source state the real class can reach

**Class:** model bug; the source behaviour is a latent product defect.
**Severity:** high.

The model's `end_capture` action sets `instantiated = false`
(`formal/graph_executor.py:125-145`, line `:139`), and its ownership invariant
requires `instantiated -> graph_live && exec_live`
(`formal/graph_executor.py:245-260`, line `:258`). The proof at `:302-313` therefore
cannot fail for that state.

Current `GraphExecutor::end_capture()` calls `cleanup_exec()` and `cleanup_graph()`
(`src/cuda/production/graph_executor.cu:91-92`) but never clears
`instantiated_`; only `reset()` does that (`:159`). `instantiate()` sets it at `:108`,
and `launch()` checks only `instantiated_` (`:111-116`). This legal sequence reaches
the gap:

```text
GraphExecutor e;          // graph_ != nullptr
e.instantiate();          // instantiated_ = true, exec_ != nullptr
e.begin_capture();        // allowed: validate_state() only checks graph_
e.end_capture();          // cleanup_exec() sets exec_ = nullptr; instantiated_ stays true
e.launch();               // passes the instantiated_ guard, calls cudaGraphLaunch(nullptr, ...)
```

A second `end_capture()` after `instantiate()` is exactly the same shape. The model
sets `exec_live = false` but also `instantiated = false`, so it reports a consistent
flag state that the source does not maintain. README `:798-800` ("flags are
consistent", "instantiated -> graph+exec") is therefore an overclaim. Recommended
correction: either clear `instantiated_` in `end_capture()` in the source, or model
the source exactly and let the invariant fail; do not claim ownership flags proven
until then. No build was run, so this is a static trace, not a sanitizer result.

### F-04: The preemption "no stuck round" query is vacuous

**Class:** model bug and wording overclaim. **Severity:** high.

The query at `formal/preemption.py:320-326`, run by the check at `:447-457`, is:

```text
active && phase != COMPLETE && !(active && phase < COMPLETE)
```

which simplifies to `active && phase > COMPLETE` (phase > 4). It never inspects the
actual guard of the `worker_step` action (`formal/preemption.py:221-225`). The phase
range proof at `:316-317` keeps `phase <= 4`, so the query is UNSAT by construction.
Experiment: replacing the worker guard with `false`, or deleting the `worker_step`
action entirely, still yields UNSAT for this query (reproduction below). The check
named "no active round is stuck before Complete" therefore proves nothing about
worker enabledness. README `:79-81` and the limitations section (`:1607-1609`) claim
the abstract worker step is always enabled; that claim is unsupported.

Recommended correction: express the property as "the worker guard is enabled" for
active phases (`And(active, phase < COMPLETE, worker_guard)`) or as "at least one
action is enabled"; add a mutant with the worker action removed or its guard false
and require the query to be SAT. A reachability query that should fail when a
transition disappears is the right sanity test.

### F-05: `memory_opt` and `metrics_health` are arithmetic scripts, not transition models

**Class:** model bug and wording overclaim. **Severity:** high (systemic).

Both modules define `_solve`/`_check` over raw constraints and never construct a
`TransitionSystem`, an initial state, or an action. The constraints frequently
encode the conclusion or a literal example, so the UNSAT result is a property of the
formula, not of the C++ code.

Representative examples in `formal/memory_opt.py`:

- `:69`: `(maxs <= 0, maxs >= 1)` is UNSAT for any code; it does not model the
  constructor guard in `src/cuda/memory_opt/memory_optimizer.cpp:134-146`.
- `:79`: the "historical max_steps=0" check is three true integer literals.
- `:98`: the "old reset" check fixes a=b=c=d=1,2,3,4 and `last=d`, then asserts
  `last != total`; the old reset behaviour is not modelled at all.
- `:110`: `total` is defined as `a+b+c+d` with a,b,c,d fixed, then compared with
  10; UNSAT is arithmetic, not a proof of the C++ summation loop at
  `memory_optimizer.cpp:151-192`.
- `:120`: `ready` is defined at `:63` as `cur >= maxs - 1`, then the check asserts
  `ready != (cur >= maxs - 1)`; this is UNSAT by definition. It also omits the
  source's `has_gradients_` term: `memory_optimizer.cpp:199-201` returns
  `has_gradients_ && current_step_ >= max_accumulation_steps_ - 1`.
- `:130`: `(0 == 0, 0 != 0)` is UNSAT regardless of `reset()`.
- `:142`, `:155-157`, `:164-173`: `copied`, `written`, and `ratio` are defined by the
  same conditional the proof then contradicts. The source ratio is a cumulative
  `total_original_bytes_ / total_compressed_bytes_` (`memory_optimizer.cpp:46`), not
  the per-call `orig / comp` of the model.

Representative examples in `formal/metrics_health.py`:

- `:70`: `used` is defined as `total - avail`; `used < 0` or `used > total` is then
  UNSAT by arithmetic, not by source inspection.
- `:82-86`: `util` is defined by the source formula and then asserted out of
  `[0,100]`; again UNSAT by arithmetic.
- `:97`: the zero-total "counterexample" is only `total == 0`; there is no division
  or NaN term. Z3's real division by zero is unconstrained, so this does not show
  what the C++ `0.0 / 0.0` produces at
  `include/cuda/performance/memory_metrics.h:44-50`.
- `:134-135`: `status` is defined as `If(u >= crit, 2, If(u >= warn, 1, 0))`, then
  the check asserts the opposite of that definition; UNSAT by construction.
- `:184-189`: the historical threshold check fixes 0.9/0.2/0.95 literals; the old
  setter is not modelled.

Both modules have zero sanity mutants in the suite output, so the top-level "32/32
sanity mutants" does not cover them. The 17 rows from these two modules are presented
as model evidence in the suite (12 proofs and 5 counterexamples). README `:962-968`
says these properties are "Proved"; that wording is not justified. Recommended
correction: classify these modules as arithmetic checks, remove them from the
bounded-proof count, and replace them with transition systems (for readiness/reset
and for compressor state) before citing them as safety evidence. The same raw
constraint pattern appears in the newly committed `formal/beam_sampling.py`
(`5adb503`), outside this audit's eight models; the lead should classify it the same
way.

### F-06: The pipeline StageBalance history does not reproduce the cited numbers

**Class:** model bug and wording overclaim. **Severity:** medium.

The model has three stage slots: `t0 = 0`, `t1 = 10`, `t2 = 10`
(`formal/pipeline.py:475-494`). Its `old_mean` is `(t0 + t1 + t2) / 3`, i.e.
20 / 3 = 6.667 ms (`:481`). The trace and evidence claim `old mean = 10/3 = 3.33 ms`
(`:499-501`), and README `:1081` repeats 3.333 ms. That value requires six slots:
the cited commit `8ae64c7` describes two equal 10 ms stages profiled at indices 0
and 5 with four unprofiled gaps, so the old mean is 20 / 6 = 3.333 ms and the old
variance is 141%; the three-slot model gives 6.667 ms and 70.7%. The current mean
(`:480`) is 10 ms in both layouts, so the check is SAT either way and the error is
not detected by the solver.

Recommended correction: model the six-slot layout, or keep three slots and change
the trace/evidence to 6.667 ms / 70.7%; update README `:1081` accordingly.

### F-07: Several "historical counterexamples" are literal assertions

**Class:** model bug and bounded limitation. **Severity:** medium.

- The negative-stage check (`formal/pipeline.py:505-519`) constrains only
  `-1 < 0`, `-1 < 3`, and `3 == 3`. It is SAT for arithmetic reasons and does not
  model the out-of-bounds write described in commit `8ae64c7`. README result row
  `:1366` calls it a counterexample.
- The ActivationBuffer leak check (`formal/pipeline.py:448-464`) runs on the
  `old_leak` variant whose initial `pong_alloc` is already `false`
  (`:347-361`). The counterexample is state 0; there is no failed-`cudaMalloc`
  transition, so the model does not reproduce the constructor failure described in
  README `:1080` and commit `cef01b8`. The README limitations (`:1734-1737`) admit
  that allocation failure is not modelled, which conflicts with the result table.
- The same pattern appears in the FP8 history checks
  (`formal/fp8.py:340-381`): they assert that fixed bit patterns decode to fixed
  values and that 2 is closer than 1 to 1.9545; the old encoder is never modelled.

Recommended correction: label these as hand-checked assumptions, or add the missing
transitions (allocation success/failure, vector index write) and let the SAT model
produce the trace. A SAT query with only numeric literals is not a reproduced
execution.

### F-08: The MemoryPool caller-size trace is an Int trace, not a `size_t` trace

**Class:** bounded limitation (partly disclosed) and minor wording overclaim.
**Severity:** low.

`formal/memory_pool.py:317-320` models the old caller-size subtraction with Z3
`Int` and no clamping; the check at `:681-705` asserts `total_allocated < 0` and
reports -8. The C++ counters are `size_t` (`include/cuda/memory/memory_pool.h:157-158`),
so the old code wrapped: commit `095b7a4` recorded 18446744073709551516 for the
100/200 example. For the model's 32/40 example the wrapped value would be
2^64 - 8 = 18446744073709551608, not -8. README `:228-231` discloses the Int
choice, but the results table at `:1057` states `total_allocated = -8` without the
caveat.

Recommended correction: make the result table say "model -8; C++ `size_t` wraps",
or model the counters as unsigned bit-vectors. The fixed-path accounting identities
themselves are unaffected, because no reachable fixed-path state wraps.

### F-09: The README's Results totals and component count are stale

**Class:** wording overclaim. **Severity:** medium.

At `5adb503` the README says 461 total checks (`README.md:36-40`) and also says
395 total checks in the Results section (`:1039-1043`). The `5adb503` commit added
`beam_sampling` and eight checks and raised the top count from 453 to 461, but it
left the Results section at 395. The current suite header reports 461 (see the
reproduction below), so the top count is right and the Results section is stale.
The README also says the project covers "twelve real Nova runtime components"
(`:4`, `:45`), while the current suite reports 47 components and the README itself
has 46 model sections at `5adb503`.

This is documentation drift, not a model defect, but it is the first thing a reader
uses to judge the suite. Recommended correction: make `verify.py` output the single
source of truth, quote it verbatim, update both count locations in one edit, and
replace "twelve components" with the actual count.

### F-10: The preemption non-negativity proof has an extra precondition

**Class:** bounded limitation (disclosed). **Severity:** low.

`initialize` in the model is guarded by `cfg_in >= 0`
(`formal/preemption.py:207-212`), and the non-negativity invariant
(`:312-313`, checked at `:399-405`) depends on it. The C++ `initialize()` simply
copies the config and stores `shutdown_timeout.count()`
(`src/cuda/preemption/preemption_handler.cpp:341-344`); the type permits a negative
`ShutdownConfig::shutdown_timeout`. README limitations `:1615-1620` disclose this,
but the proof row at `:75` does not state the precondition. Recommended correction:
state the implication in the proof name, or model a negative config explicitly and
show the resulting negative budget.

### F-11: The FP8 special-value proof checks a table against itself

**Class:** model bug and wording overclaim. **Severity:** medium.

`_special_kind` maps `0x7C`/`0xFC`/`0x7D` to tags by bit equality
(`formal/fp8.py:83-101`); `decode_kind` returns that table (`:144-145`);
`decode_value` maps every special bit pattern to 0 (`:138-141`). The check at
`:276-297` then asserts that `0x7C` has tag `POS_INF`, `0x7D` has tag `NAN`, and so
on. That is UNSAT by the definition, not because the C++ maps the values correctly.
The C++ `fp8_to_float` returns infinity/NaN for those codes
(`include/cuda/quantize/fp8_types.hpp:286-300`), while the model's `decode_value`
returns 0, so the model actually disagrees with the source for the cases the check
names. Recommended correction: assert the decoded value/classification against a
separate specification of `fp8_to_float`, and do not use `decode_value` for specials
unless it is fixed to return infinity/NaN.

### F-12: The GraphExecutor ownership proof is largely internal bookkeeping

**Class:** bounded limitation. **Severity:** low.

`_inv_resources` (`formal/graph_executor.py:245-260`) computes `live_graphs` from
`graphs_allocated - graphs_freed - leaked_graphs` and compares that with the
`graph_live` Boolean. In the fixed variant the ghost counters are updated in the
same action that sets the Boolean, and `leaked_graphs` is never incremented (only the
`old_end` branch at `:128-130` does that), so `leaked_graphs == 0` and the equality
are true by construction. The proof does not independently observe ownership; it
checks that the model's own update rules are consistent. This is why the proof
survives the source gap in F-03. Recommended correction: derive the ghost counts
from a separate ownership model (or at least add a mutant where a handle is dropped
without a decrement), and state that the proof is about the abstraction, not the
C++ destructor.

### F-13: The 1F1B coverage proof is a K=2,M=2 transcript

**Class:** bounded limitation. **Severity:** low.

`_schedule_script("fixed")` (`formal/pipeline.py:191-201`) is a Python transcription
of the current nested loops at `src/cuda/pipeline/pipeline_scheduler.cpp:88-97`;
`build_schedule_system` turns that list into one guarded action per step
(`formal/pipeline.py:219-255`), so the coverage proof at `:277-339` is essentially a
check that the list contains every pair. This is useful as a transcription check for
K=2,M=2 and the old script matches commit `8638fcc`'s old body, but it does not prove
the loop for symbolic K/M. The README already calls it a transcript
(`:581-592`); treat it as such and do not list it with the parametric proofs.

## Trust ranking

The ranking is from highest to lowest confidence in the claim as a statement about
the C++ source, within the stated model abstraction.

| Rank | Claim area                                                                                                | Trust                | Why                                                                                                                                                                            |
| ---- | --------------------------------------------------------------------------------------------------------- | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | FP8 E4M3 subnormal decode (`formal/fp8.py:214-229`)                                                       | high                 | Exact rational model over all 256 codes and the source now has the matching branch (`fp8_types.hpp:177-184`).                                                                  |
| 2    | KV block-count conservation and fragmentation scan (`formal/kv_cache.py:375-542`, `:955-1070`)            | high                 | Counter updates match `kv_cache_allocator.h:303-497`; scan matches `analyze_fragmentation` at `:847-880`. The release-path *history* is stale (F-01).                          |
| 3    | MemoryPool fixed-path accounting (`formal/memory_pool.py:358-491`)                                        | high                 | The identities follow the source's recorded-size release and block-empty rewind at `memory_pool.cpp:187-252`. The caller-size replay is only a type-level illustration (F-08). |
| 4    | Pipeline bubble and recommendation arithmetic (`formal/pipeline.py:104-178`)                              | high as arithmetic   | The formula matches `pipeline_scheduler.cpp:148-167`; the proof is about the formula, not the scheduler's execution.                                                           |
| 5    | Preemption `extend_timeout` refusal/exactness/accounting (`formal/preemption.py:242-445`)                 | high with conditions | Matches `preemption_handler.cpp:518-552`; non-negativity assumes `cfg >= 0` (F-10), and the deadlock row is not a proof (F-04).                                                |
| 6    | GraphExecutor parameter bound (`formal/graph_executor.py:263-280`, `:314-337`)                            | high                 | Guard and growth match `graph_executor.cu:128-141`; ownership/flag claims are not supported (F-03, F-12).                                                                      |
| 7    | Pipeline 1F1B coverage (`formal/pipeline.py:277-339`)                                                     | medium               | Exact transcript for K=2,M=2; no symbolic K/M proof (F-13).                                                                                                                    |
| 8    | Preemption phase range and reset no-ops (`formal/preemption.py:265-317`, `:391-438`)                      | medium               | Bookkeeping matches the source, but concurrency between `phase` and `shutdown_complete` is abstracted (source `:346-370`, `:490-494`).                                         |
| 9    | Pipeline ActivationBuffer/StageBalance history (`formal/pipeline.py:448-519`)                             | low                  | Initial-state and literal-arithmetic checks (F-06, F-07).                                                                                                                      |
| 10   | `memory_opt` and `metrics_health` rows (`formal/memory_opt.py:60-178`, `formal/metrics_health.py:61-200`) | not usable as proofs | No transition system; queries encode the conclusion (F-05).                                                                                                                    |

## Reproducible commands

All commands below are read-only for the repository. The audit did not build the C++
tree and did not run any GPU code.

### Suite and counts

```bash
cd /workspace/nova
git rev-parse --short HEAD
git status --short

cd tools/formal
# Environment already present in the checkout; uv sync --locked also works.
uv run python verify.py
```

The current run should be compared with the two README counts. The current suite
(`5adb503`) produced:

```text
z3 5.5.0, 461 queries across 47 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        272/272 passed
known counterexamples reproduced (SAT): 88/88
reachability / witness checks:          69/69
harness sanity mutants reported SAT:    32/32
total checks:                           461/461 passed
Result: PASS
```

The header line is authoritative: 461 checks across 47 components. The eight extra
checks relative to the `32b76f9` README total (453) are the beam/sampling rows added
by `5adb503`.

### Preemption deadlock query is vacuous

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from dataclasses import replace
import z3
from formal import preemption
from formal.bmc import symbolic_path, reachable

def status(system):
    path = symbolic_path(system, preemption.PROOF_DEPTH, require_enabled=False)
    return preemption.run_check(
        path, component="audit", name="stuck", kind="reachability",
        expected="unsat", query=reachable(path, preemption._no_stuck_active_round),
    ).verdict.status

print("original:", status(preemption.build_system("fixed")))

no_worker = preemption.build_system("fixed")
no_worker._actions = [a for a in no_worker.actions if a.name != "worker_step"]
print("worker removed:", status(no_worker))

false_guard = preemption.build_system("fixed")
false_guard._actions = [
    replace(a, guard=(lambda s, p: z3.BoolVal(False))) if a.name == "worker_step" else a
    for a in false_guard.actions
]
print("worker guard false:", status(false_guard))
PY
```

Observed output: all three lines print `unsat`, including the system with no worker
action.

### Pipeline StageBalance arithmetic

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from fractions import Fraction
import math

def var(xs):
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs)) / mean * 100

print("model old mean (3 slots):", Fraction(0 + 10 + 10, 3))
print("cited old mean (6 slots):", Fraction(2 * 10, 6))
print("variance 3 slots:", round(var([0, 10, 10]), 3))
print("variance 6 slots:", round(var([0, 0, 0, 0, 10, 10]), 3))
PY
```

Observed output: 20/3, 10/3, 70.711, 141.421, matching F-06.

### Source evidence

```bash
cd /workspace/nova
git show a9999f2 -- include/cuda/quantize/fp8_types.hpp
git show 8704f06 -- include/cuda/memory/kv_cache_allocator.h
git show 723c1dc -- include/cuda/memory/kv_cache_allocator.h
git show 8ae64c7 -- src/cuda/pipeline/stage_balance.cpp
git show 43e730d -- src/cuda/production/graph_executor.cu
sed -n '75,120p' src/cuda/production/graph_executor.cu
sed -n '454,497p' include/cuda/memory/kv_cache_allocator.h
sed -n '244,320p' include/cuda/quantize/fp8_types.hpp
```

### Formatting check

```bash
cd /workspace/nova
rumdl check tools/formal/AUDIT.md
```

## Appendix A: models audited

| Model                      | Lines | Checks in audited run | Primary source                                                                                |
| -------------------------- | ----- | --------------------- | --------------------------------------------------------------------------------------------- |
| `formal/preemption.py`     | 640   | 16                    | `src/cuda/preemption/preemption_handler.cpp`                                                  |
| `formal/kv_cache.py`       | 1099  | 26                    | `include/cuda/memory/kv_cache_allocator.h`                                                    |
| `formal/memory_pool.py`    | 733   | 17                    | `src/memory/memory_pool.cpp`                                                                  |
| `formal/fp8.py`            | 433   | 11                    | `include/cuda/quantize/fp8_types.hpp`                                                         |
| `formal/pipeline.py`       | 524   | 14                    | `src/cuda/pipeline/*.cpp`                                                                     |
| `formal/graph_executor.py` | 450   | 9                     | `src/cuda/production/graph_executor.cu`                                                       |
| `formal/memory_opt.py`     | 179   | 9                     | `src/cuda/memory_opt/memory_optimizer.cpp`                                                    |
| `formal/metrics_health.py` | 201   | 8                     | `src/cuda/memory_error/memory_error_handler.cpp`, `include/cuda/performance/memory_metrics.h` |

The eight models account for 110 of the 461 checks in the audited run. Check counts
were parsed from the `verify.py` table by component and kind.

## Appendix B: audit limits

- The C++ tree was not built or executed. The GraphExecutor trace in F-03 is a
  static source trace; it is a defect candidate, not a sanitizer-confirmed failure.
- GPU state, concurrency, callbacks, and real `cudaMalloc`/`cudaFree` behavior were
  not exercised, matching the models' own limitations.
- The working tree was being edited and committed by another agent during the audit.
  The model files and sources cited here were unchanged; README and `verify.py`
  line/count claims are pinned to the named commits. Re-run the commands if the
  checkout has moved further.
- The audit checks whether an UNSAT result supports the property over the modelled
  domain. It does not attempt an independent proof of the source's correctness, and
  it does not review the models outside the eight listed above.
