# Follow-up audit: remediation of the Nova Z3 findings

**Audit date:** 2026-12-13

**Base:** `0f1cc41` (HEAD while this report was written). The remediation under review is
`7762a01` ("remove tautologies, align models with fixed source"); the GraphExecutor
source fix is `f37d3cc`; the count update is `0f1cc41`.

**Scope:** re-check findings F-01 through F-08 of `tools/formal/AUDIT.md`, audit the
rewritten `memory_opt.py`, `metrics_health.py`, and `graph_executor.py`, and check the
remediated `kv_cache`, `fp8`, `pipeline`, `preemption`, and `memory_pool` files plus
README/COVERAGE counts. Only this file was written. No model, product code, test, or
build was modified; no commit was made.

**Method:** read the remediated model code and the corresponding C++ source, not the
commit messages. Ran the pure-Python suite (`verify.py`) to check the counts, and used
short in-process probes against the model functions for the state values reported
below. The C++ was not built or run, and no GPU test was run. The GraphExecutor property
added by `f37d3cc` was read but not executed, because a serial ctest/GPU run is in
progress.

## Summary

The current suite reports **463/463 checks, exit 0** (275/275 proofs, 83/83 known
counterexamples, 72/72 reachability/witness checks, 33/33 sanity mutants) across 47
components. This matches `README.md:33-40`, `README.md:1040-1049`, and
`COVERAGE.md:24`.

Of the eight findings requested for re-check:

- **Five are closed:** F-01 (KV current/history split), F-03 (GraphExecutor recapture),
  F-04 (preemption deadlock claim), F-06 (pipeline StageBalance numbers), F-08
  (MemoryPool `size_t` explanation).
- **Three are partial:** F-02 (FP8 model fixed, documentation stale), F-05
  (`memory_opt`/`metrics_health` are now transition systems, but new overclaims and
  source mismatches remain), F-07 (negative-stage row removed, activation-leak row still
  an initial-state assertion; FP8 history text incomplete).
- **No original finding is fully open.** The reporting item for README/COVERAGE counts
  is closed; only minor metadata drift remains.

The remediation is real, not just relabelling: `memory_opt.py` and `metrics_health.py`
now use `TransitionSystem`, and `graph_executor.py` now models the pre-`f37d3cc` flag
state separately. The rewritten modules still contain several proof-shaped checks that
restate a hand-written guard or effect, plus concrete state mismatches. Those are listed
as N-01 through N-09 below. All N-* entries are open residual findings as of `0f1cc41`;
`memory_opt` and `metrics_health` still have zero sanity mutants, so their guard
checks are not mutation-tested.

## Remediation status

| ID   | Original finding                                                                 | Status                      | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---- | -------------------------------------------------------------------------------- | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| F-01 | KV model described fixed pre-`8704f06` code as current                           | **closed**                  | `formal/kv_cache.py:14-52` now documents current `free()`; current paths use `prefix_on`/`correct`; `historical_prefix_off` and `code` are explicitly historical (`:132`, `:209`, `:496-540`, `:789-840`). Current source is `include/cuda/memory/kv_cache_allocator.h:454-497`. README labels both traces historical (`README.md:250-285`).                                                                                                                                                    |
| F-02 | FP8 E5M2 "new findings" described pre-`a9999f2` code as current                  | **partial**                 | Model now has the current E5M2 subnormal decode (`formal/fp8.py:126-141`, `:256-278`) and historical E5M2 decode/encode (`:282-293`, `:398-426`). Source is `include/cuda/quantize/fp8_types.hpp:244-262,307-314`. But the module docstring still describes the pre-fix source (`formal/fp8.py:11-28`), and README claims E4M3 encoder history that is no longer modelled (`README.md:517-519`, `:542-544`); see N-09.                                                                          |
| F-03 | GraphExecutor model cleared a flag the source did not                            | **closed**                  | Source `cleanup_exec()` now sets `instantiated_ = false` (`src/cuda/production/graph_executor.cu:177-188`, commit `f37d3cc`). Model fixed path clears the flag in `end_capture` (`formal/graph_executor.py:126-146`) and proves it (`:267-275`, `:330-341`); the old variant retains it and reproduces the null-exec launch (`:379-407`). A property test, `GraphExecutorRecaptureClearsInstantiated`, was added to `tests/property/fix_properties.cpp`; it was not run here (GPU prohibition). |
| F-04 | Preemption "no stuck round" query was vacuous                                    | **closed**                  | The query `_no_stuck_active_round` and its reachability check are gone; no `reachable(` import remains in `formal/preemption.py`. README now states that no deadlock/liveness claim is made and why (`README.md:81-83`). There is no replacement liveness proof; that is an explicit limitation, not an overclaim.                                                                                                                                                                              |
| F-05 | `memory_opt`/`metrics_health` were arithmetic scripts, not transition systems    | **partial**                 | Both modules now build `TransitionSystem` instances with actions, guards and one-step invariants (`formal/memory_opt.py:53-213`, `formal/metrics_health.py:53-208`). The old raw contradictions are gone. New residual issues: N-01 through N-07 below.                                                                                                                                                                                                                                         |
| F-06 | Pipeline StageBalance claimed 3.333 ms where its three-slot model gives 6.667 ms | **closed**                  | Model computes 20/3 = 6.667 ms (`formal/pipeline.py:481`), trace/evidence now say 6.667 (`:496-501`), README result row says 6.667 (`README.md:1084`) and explains that the six-slot citation is a different layout not modelled (`:587-590`).                                                                                                                                                                                                                                                  |
| F-07 | Several historical "counterexamples" were literal assertions                     | **partial**                 | Negative-stage literal row was removed (`formal/pipeline.py:504-509`); README says the out-of-bounds write is documented history, not a modelled transition (`README.md:589-591`). The ActivationBuffer leak check is still an initial-state assertion (`formal/pipeline.py:347-361`, `:448-464`), and README still presents the failed-`cudaMalloc` result (`README.md:585-586`, `:1083`, `:1387`); see N-08.                                                                                  |
| F-08 | MemoryPool caller-size trace used Int and reported -8 as C++ behavior            | **closed**                  | Model name/detail/evidence now say "Int model -8; C++ size_t wraps to 2^64-8" (`formal/memory_pool.py:690-704`); README result row matches (`README.md:1063`) and section 4 discloses it (`:228-231`). Source counters are `size_t` (`include/cuda/memory/memory_pool.h:157-158`). The bounded limitation remains, but is no longer an overclaim.                                                                                                                                               |
| F-09 | README/COVERAGE counts and component count were stale                            | **closed** (minor metadata) | `verify.py` reports 463/463 across 47 components; `README.md:33-40` and `:1040-1049` both say 463; `COVERAGE.md:24` says 463 across 35 modules. All agree. Minor: README line 33 still says "last recorded run (2026-12-12)", and `COVERAGE.md:3` says generated from `b7d2adf`, neither of which is the remediation commit.                                                                                                                                                                    |

## Rewritten model audit: `memory_opt.py`

### State and transition match

The accumulator now has `step`, `count`, `sum`, `has`, and ghost fields
(`formal/memory_opt.py:53-111`). `add_gradient` increments the count, adds the value,
sets `has`, and records the step, matching `src/cuda/memory_opt/memory_optimizer.cpp:151-183`
for a scalar integer abstraction. The `old_reset` variant resets when the step changes
after at least one add and produces sum 4 for the 1,2,3,4 replay (`:293-345`), matching
the pre-fix reset behaviour described at source `:152-166`.

The compressor has cumulative `orig`/`comp`/`ratio` and a separate `written` result
(`formal/memory_opt.py:148-213`). The copy, codec and refusal actions correspond to
`memory_optimizer.cpp:54-105` in structure, and `_inv_refuse` correctly records that the
source increments `total_original_bytes_` before the capacity test.

### New findings

**N-01 (medium, model overclaim): the constructor "refusal proof" is still a
hand-written-guard tautology.** `_guard_refusal_check` builds a one-action system whose
guard is `max_steps >= 1`, runs `concrete_path` with `max_steps = 0`, and asks a query of
`z3.BoolVal(True)` (`formal/memory_opt.py:237-267`). `concrete_path` adds the action
guard itself as a constraint (`formal/bmc.py:248-267`, guard asserted at `:265-266`), so
the query is UNSAT exactly because the model's guard is false. The C++ constructor throw
at `memory_optimizer.cpp:144-146` and the absence of a constructed object are not
modelled: there is no error state or post-state. This is better than the old raw
`maxs <= 0 && maxs >= 1` contradiction, but it verifies the model guard, not the C++
exception. The same pattern is in `metrics_health.py` (N-01b below).

**N-03 (medium, model bug): `reset()` uses `step = -1`, source uses 0.**
`formal/memory_opt.py:93-102` sets `step = -1`; the invariant at `:136-145` then requires
`step == -1`. Source `GradientAccumulator::reset()` sets `current_step_ = 0`
(`src/cuda/memory_opt/memory_optimizer.cpp:193-197`). A probe through the model gives
`step = -1` after add/reset. The public `current_step()` accessor would report 0 in C++,
not -1, so the postcondition is not a source property. The initial "no step" sentinel
could be -1, but reset should restore the source value.

**N-04 (medium, over-strong precondition): codec output is restricted to
`compressed <= size`.** The codec action guard requires `compressed <= params["size"]`
(`formal/memory_opt.py:196-205`), and the invariant `_inv_copy_written` proves
`written <= last_size` (`:220-227`). The source has no such comparison: it passes the
codec's `compressed_size` straight to `record()` and returns it
(`memory_optimizer.cpp:66-86`, `:104-105`). Codec output is not bounded by input size in
general, so the proof excludes source behaviours; the README result row "copy/codec write
at most input" (`README.md:1525`) is only true over the restricted model domain. The
absence of the codec-error fallback to copy is a separate bounded limitation
(`memory_optimizer.cpp:67-75`).

**N-05 (medium, model bug): refusal recomputes the compression ratio, source does
not.** `finish()` always assigns
`ratio = If(new_comp > 0, new_orig/new_comp, 1)` (`formal/memory_opt.py:167-178`), and
`compress_refuse` calls `finish` with `comp = 0` (`:186-188`). In the source, `record()`
is the only writer of `compression_ratio_` (`memory_optimizer.cpp:43-47`), and every
refusal returns before `record()` (`:56`, `:71`, `:80`, `:98`), so the ratio keeps its
previous value. Probe: copy(4, cap 8) followed by refuse(6, cap 5) leaves the model at
`orig=10, comp=4, ratio=2.5`; the source would leave `compression_ratio_` at 1.0. No
current check asserts the ratio after a refusal, so this mismatch is not exercised.

**N-07 (low, over-strong precondition and a weak witness): accumulator values are
restricted, and readiness is hand-instantiated.** `add_gradient` is guarded by
`value >= 0` and `step >= 0` (`formal/memory_opt.py:104-109`), while source
`memory_optimizer.cpp:151-167` accepts signed gradients and arbitrary integer steps.
The readiness witness (`formal/memory_opt.py:347-370`) hardcodes `MAX_STEPS = 2`
(`:39`), checks `step >= 1`, `has` and `sum == 3`, and never models
`is_ready_to_apply()` (`memory_optimizer.cpp:199-201`) or `max_accumulation_steps_` as
state. The README wording "readiness is witnessed after two adds at max_steps=2"
(`README.md:971`) is technically a witness of those hand-set conditions, not of the
readiness function.

## Rewritten model audit: `metrics_health.py`

### State and transition match

The metrics system samples `total`/`avail`, computes `used` and `util` in the action
effect (`formal/metrics_health.py:81-107`), and the health system configures thresholds
and observes utilization (`:146-208`). The success effect and status mapping match
`include/cuda/performance/memory_metrics.h:44-50` and
`src/cuda/memory_error/memory_error_handler.cpp:98-107`. The fixed configure guard
matches the setter's `warning>=0`, `critical<=1`, `warning<critical` conditions
(`memory_error_handler.cpp:199-206`); the old inverted-threshold variant is retained as
historical (`formal/metrics_health.py:360-383`).

### New findings

**N-01b (medium, model overclaim): the invalid-threshold "proof" is a guard
tautology.** `_invalid_config_path` selects `configure(warning=0.9, critical=0.2)` in the
fixed system (`formal/metrics_health.py:263-267`); the configure guard rejects
`warning >= critical` (`:181-191`), and the check asks `BoolVal(True)` (`:303-315`). The
UNSAT result is exactly "the hand-written guard is false"; the source setter's throw and
the previous-threshold state (`memory_error_handler.cpp:199-206`) are not modelled. The
README wording "invalid pair path is UNSAT" (`README.md:955`) is true of the model, but it
is not independent evidence for the setter.

**N-02 (medium/high, model bug and overclaim): "failed sample preserves the previous
snapshot" has no source counterpart.** The model has a persistent `measured`/previous
snapshot and a `sample_failure` action that only changes `last`
(`formal/metrics_health.py:95-96`); `_inv_failure_preserves` then asserts every field
equals its `prev_*` ghost (`:133-143`). Source `get_metrics()` constructs a local
`MemoryMetrics metrics;`, calls `CUDA_CHECK(cudaMemGetInfo(...))`, and on failure the
macro throws `CudaException` (`include/cuda/performance/memory_metrics.h:44-50`;
`include/cuda/device/error.h:112-118`). There is no previous snapshot in the function
and no return value on failure, so the detail string "CUDA_CHECK leaves fields on
failure" (`formal/metrics_health.py:299`) is false. The check is true by the model's
failure action, not by the source.

**N-06 (low, model/source state mismatch): initial health thresholds differ from the
source defaults.** The model initializes `warning=0.7`, `critical=0.9`
(`formal/metrics_health.py:150-151`); the monitor defaults are `0.9f` and `0.95f`
(`src/cuda/memory_error/memory_error_handler.cpp:27-28`). The symbolic health path can
call `observe` without `configure`, so the initial state uses thresholds the source does
not have. The 0.8-warning witness configures 0.7/0.9 (`:337-358`), so it does not expose
this. The proof's status mapping is still consistent within the model, but the initial
values are wrong.

## Rewritten model audit: `graph_executor.py`

The fixed model now matches the fixed source. `end_capture` clears `instantiated`
together with `exec_live` (`formal/graph_executor.py:126-146`; source
`src/cuda/production/graph_executor.cu:177-188`). The proof at `:330-341` checks
`graph_live && !exec_live && !instantiated` after an end action; the old variant keeps
the flag (`:140`) and the concrete trace `instantiate -> begin -> end -> launch` reaches
a launch with `exec_live=false` (`:379-407`), matching the pre-`f37d3cc` source. The
launch guard is now `instantiated` only (`:209-216`), matching
`graph_executor.cu:111-116`; this is important because the stronger
`instantiated && exec_live` guard would hide the historical state.

No new model bug was found in the fixed path. The remaining `_inv_resources`
(`formal/graph_executor.py:249-264`) is still an abstraction of the model's own counters:
`leaked_graphs` is never incremented in the fixed variant (only the `old_end` branch at
`:129-134` does), and `live_graphs` is updated by the same action that sets
`graph_live`. The README now calls it "an abstraction of the model's own counters"
(`README.md:801-806`), so this is an explicit limitation, not a new overclaim. The
`old_end` variant does not combine the old graph-leak behavior with the old instantiated
behavior; that is a bounded combination, not a claim.

One documentation detail remains: `formal/graph_executor.py:3` pins the source base to
`e0ec26b`, which predates `f37d3cc`, and the update-param detail strings still cite
`:139-151` (current source is `:128-141`). The behavior is correct; the citations are
stale.

## Other remediated areas

### KV cache

The current/historical split is correct. The current `correct` refcount variant
(`formal/kv_cache.py:588-676`) keeps the shared block while `ref_count > 1`, matching
`kv_cache_allocator.h:480-493`; the old `code` variant is used only for the historical
trace (`:789-840`). The prefix-off double-free is historical, and a current prefix-off
witness is added (`:542-567`).

Residual, low severity: that current witness uses the separate `free_missing` action
(`formal/kv_cache.py:544-560`) instead of attempting a second `free_sequence`; a
regression in the `free_sequence` guard would not be caught by it. The docstring still
pins `HEAD 7aee3b5` (`:3`) and the refcount detail strings still cite
`kv_cache_allocator.h:646-698`, while the current fork/merge code is at `:707-768`.
These are traceability issues, not current-behaviour claims.

### FP8

The E5M2 current and historical decoders/encoders are now separated
(`formal/fp8.py:126-141`, `:152-180`, `:282-293`, `:398-426`), and the special-value
checks use FP predicates rather than a lookup table compared with itself
(`:316-350`). The current source branches are at `fp8_types.hpp:244-262,307-314`.

**N-09 (medium, wording overclaim): the module docstring and README still describe the
pre-fix source and a history that is no longer modelled.** `formal/fp8.py:11-28` still
says the E5M2 encoder "is still the pre-`c7dc74f` formula" and the decoder "has no
subnormal branch", and calls the missing branch "part of the model"; the code now does
the opposite. README `:517-519` says encoder history is modelled for E4M3 carry
(`1.9545 -> 1.0`) and E4M3 subnormal (`0.01 -> 0.046875`), but those checks were removed
from the model; only the E5M2 historical encoder remains. README `:542-544` also says the
probe's recorded output includes the old `0x10` line while the current header produces
`0x01`; the preceding paragraph says the probe was not regenerated, so this is
internally contradictory. The current E5M2 finding is correctly labelled historical, so
the remaining issue is documentation accuracy.

### Pipeline

The StageBalance 3-slot numbers are fixed (F-06). The negative-stage literal assertion is
removed and README says the write is documented history, not a modelled transition.

**N-08 (medium, model overclaim): the ActivationBuffer leak is still an initial-state
assertion.** `build_activation_system("old_leak")` starts with `pong_alloc = false`
(`formal/pipeline.py:347-361`), and the check at `:448-464` asks whether the initial state
violates the both-or-none invariant; there is no failed-`cudaMalloc` action or transition.
The source `activation_buffer.cpp:32-50` has a failed second allocation path that frees
`ping_`; the model does not reproduce it. README still says "a failed second allocation
left 1 live buffer" (`README.md:585-586`, `:1083`) while the limitations section says
allocation failure is not modelled (`:1734-1737`). This is the remaining part of F-07.

### Preemption

The deadlock query was removed rather than repaired; README explicitly says the query
cannot distinguish a removed worker from a genuine deadlock and makes no liveness claim
(`README.md:81-83`). The `extend_timeout` safety proofs and the progress witness remain.
The non-negativity proof name now says "given cfg >= 0" (`formal/preemption.py:392`);
the README proof list at `:75` still says "budget, config and observable remaining time
are non-negative" without the qualifier, while the limitations section discloses the
non-negative-config assumption (`README.md:1616-1621`). Low-severity wording drift.

### MemoryPool

The Int/`size_t` caveat is now explicit in the model, evidence and README result row
(F-08). The fixed-path proofs are unchanged and remain credible within the 2-block,
3-slot abstraction. No new issue found in the remediated lines.

## New findings summary

| ID    | Class                                   | Severity    | Model anchor                                            | Source anchor                                                                            | Issue                                                                                                                             |
| ----- | --------------------------------------- | ----------- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| N-01  | model overclaim                         | medium      | `formal/memory_opt.py:237-267`; `formal/bmc.py:265-266` | `src/cuda/memory_opt/memory_optimizer.cpp:144-146`                                       | Constructor "refusal proof" is UNSAT solely because the hand-written guard rejects `max_steps=0`; no throw/error state.           |
| N-01b | model overclaim                         | medium      | `formal/metrics_health.py:263-267,303-315`              | `src/cuda/memory_error/memory_error_handler.cpp:199-206`                                 | Invalid-threshold "proof" is the same guard tautology; no setter throw or previous state.                                         |
| N-02  | model bug / overclaim                   | medium-high | `formal/metrics_health.py:95-96,133-143,293-302`        | `include/cuda/performance/memory_metrics.h:44-50`; `include/cuda/device/error.h:112-118` | Source `get_metrics` has no persistent snapshot and throws on failure; model invents a preserving failure action.                 |
| N-03  | model bug                               | medium      | `formal/memory_opt.py:93-102,136-145`                   | `src/cuda/memory_opt/memory_optimizer.cpp:193-197`                                       | Model reset sets step -1; source sets 0.                                                                                          |
| N-04  | over-strong precondition                | medium      | `formal/memory_opt.py:196-205,220-227`                  | `src/cuda/memory_opt/memory_optimizer.cpp:66-86,104-105`                                 | Codec output is forced `<= input_size`; source has no such bound, so "write at most input" is proved over a restricted domain.    |
| N-05  | model bug                               | medium      | `formal/memory_opt.py:167-188`                          | `src/cuda/memory_opt/memory_optimizer.cpp:43-47,56-98`                                   | Refusal recomputes the cumulative ratio; source leaves `compression_ratio_` unchanged until the next successful `record()`.       |
| N-06  | model bug                               | low         | `formal/metrics_health.py:150-151`                      | `src/cuda/memory_error/memory_error_handler.cpp:27-28`                                   | Initial thresholds 0.7/0.9 vs source defaults 0.9/0.95; observe-before-configure uses wrong values.                               |
| N-07  | over-strong precondition / weak witness | low         | `formal/memory_opt.py:39,104-109,347-370`               | `src/cuda/memory_opt/memory_optimizer.cpp:151-167,199-201`                               | Adds are restricted to non-negative values/steps; readiness witness hardcodes max_steps=2 and does not model `is_ready_to_apply`. |
| N-08  | model overclaim                         | medium      | `formal/pipeline.py:347-361,448-464`                    | `src/cuda/pipeline/activation_buffer.cpp:32-50`                                          | Activation leak is an initial state, not a failed-allocation transition; README still presents it as a replay.                    |
| N-09  | wording overclaim                       | medium      | `formal/fp8.py:11-28`; `README.md:517-519,542-544`      | `include/cuda/quantize/fp8_types.hpp:244-262,307-314`                                    | Module docstring still describes pre-fix source; README claims E4M3 encoder history that is no longer modelled.                   |

## Updated trust ranking

| Rank | Claim                                                                                                                                | Trust                | Reason                                                                                                                                           |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------ | -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | KV current count/refcount/scan (`formal/kv_cache.py:130-375,588-676,846-1070`)                                                       | high                 | Current source `kv_cache_allocator.h:454-497` matches the `correct`/current paths; historical variants are separated. Minor line-ref drift only. |
| 2    | MemoryPool fixed-path accounting (`formal/memory_pool.py:358-491`)                                                                   | high                 | Unchanged from the first audit; Int/`size_t` caveat now explicit.                                                                                |
| 3    | Pipeline bubble arithmetic (`formal/pipeline.py:104-178`)                                                                            | high as arithmetic   | Formula matches `pipeline_scheduler.cpp:148-167`; not an execution proof.                                                                        |
| 4    | GraphExecutor recapture/flag proof (`formal/graph_executor.py:267-341`)                                                              | high                 | Source fix `f37d3cc` matches the model; old variant replays the null-exec state. Property test exists but was not run here.                      |
| 5    | Preemption `extend_timeout` safety proofs (`formal/preemption.py:242-430`)                                                           | high with conditions | Source matches; non-negativity assumes `cfg >= 0`. Deadlock claim removed rather than proved.                                                    |
| 6    | FP8 E4M3/E5M2 current decoder (`formal/fp8.py:104-141,251-350`)                                                                      | medium-high          | Current branches match source; module docstring is stale (N-09).                                                                                 |
| 7    | `memory_opt` add-sum/sum-reset proofs (`formal/memory_opt.py:118-145,304-345`)                                                       | medium               | Transition-based, but reset step value is wrong (N-03) and adds are restricted (N-07).                                                           |
| 8    | `memory_opt` compressor copy/refusal (`formal/memory_opt.py:180-234,372-416`)                                                        | medium-low           | Copy path and original-byte accounting match; codec bound (N-04) and refusal ratio (N-05) do not.                                                |
| 9    | `metrics_health` success sample/status mapping (`formal/metrics_health.py:81-130,167-239`)                                           | medium-low           | Success effect matches source; failure snapshot (N-02) and defaults (N-06) are wrong.                                                            |
| 10   | Guard-refusal and activation rows (`formal/memory_opt.py:237-267`, `formal/metrics_health.py:263-315`, `formal/pipeline.py:448-464`) | low                  | Model-guard tautologies or initial-state assertions; do not treat as source proofs.                                                              |

## Reproducible commands

All commands are read-only for the repository. No C++ build or GPU test was run.

### Suite and counts

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed header and summary:

```text
z3 5.5.0, 463 queries across 47 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        275/275 passed
known counterexamples reproduced (SAT): 83/83
reachability / witness checks:          72/72
harness sanity mutants reported SAT:    33/33
total checks:                           463/463 passed
Result: PASS
```

### Model state probes

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from formal import memory_opt, metrics_health
from formal.bmc import concrete_path, solve, eval_expr

p = concrete_path(memory_opt.build_accumulator("fixed"), [
    ("add_gradient", {"step": 0, "value": 1}),
    ("reset", {}),
])
v = solve(p)
print("reset step:", eval_expr(v.model, p.states[-1]["step"]))  # -1

p = concrete_path(memory_opt.build_compressor(), [
    ("compress_copy", {"size": 4, "capacity": 8}),
    ("compress_refuse", {"size": 6, "capacity": 5}),
])
v = solve(p)
print("ratio after refusal:", eval_expr(v.model, p.states[-1]["ratio"]))  # 2.5

h = metrics_health.build_health("fixed")
print("initial thresholds:", h.init["warning"], h.init["critical"])  # 7/10, 9/10
PY
```

The probe values are the N-03, N-05 and N-06 evidence (source values are 0, 1.0 and
0.9/0.95 respectively).

### Source evidence

```bash
cd /workspace/nova
git show f37d3cc -- src/cuda/production/graph_executor.cu
sed -n '177,188p' src/cuda/production/graph_executor.cu
sed -n '93,107p' src/cuda/memory_error/memory_error_handler.cpp
sed -n '193,201p' src/cuda/memory_opt/memory_optimizer.cpp
sed -n '39,105p' src/cuda/memory_opt/memory_optimizer.cpp
sed -n '512,545p' tools/formal/README.md
```

### Formatting check

```bash
cd /workspace/nova
rumdl check tools/formal/AUDIT_FOLLOWUP.md
```

## Appendix A: audited rewritten modules and counts

| Module                     | Checks in 463-run | Proofs | Counterexamples | Witnesses/reachability | Sanity |
| -------------------------- | ----------------- | ------ | --------------- | ---------------------- | ------ |
| `formal/memory_opt.py`     | 9                 | 6      | 1               | 2                      | 0      |
| `formal/metrics_health.py` | 8                 | 6      | 1               | 1                      | 0      |
| `formal/graph_executor.py` | 12                | 5      | 3               | 1                      | 3      |

Counts were parsed from the `verify.py` table by component and kind. `memory_opt`
contributes `memory_opt/accum` and `memory_opt/compression`; `metrics_health`
contributes `memory/metrics` and `memory/health-thresholds`.

## Appendix B: limits

- The C++ tree was not built or run; the GraphExecutor property test and all GPU
  behavior are outside this audit because a serial ctest is in progress.
- The model probes evaluate only the abstract transition systems; they do not execute
  the C++.
- The working tree was checked at `0f1cc41`; later commits may move line numbers. Only
  this file was added during the follow-up.
- The audit does not re-review models outside the remediation scope; it checks the
  rewritten modules and the eight original findings.
