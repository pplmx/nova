# Final sign-off: Nova formal model remediation

**Date:** 2026-12-13

**Base:** `31fec0c` (repository HEAD while this report was written). The model changes under sign-off are `7fc08da` (follow-up remediation); the preceding remediation was `7762a01`, and the GraphExecutor source fix was `f37d3cc`.

**Scope:** the nine N findings in `tools/formal/AUDIT_FOLLOWUP.md`, the three original partial findings F-02/F-05/F-07, spot audits of `memory_opt.py`, `metrics_health.py`, `pipeline.py` (ActivationBuffer), and `fp8.py`, plus the README/COVERAGE totals. Only this file was written; no model, product code, test, or build was changed, and no commit was made.

**Method:** read the remediated models and the cited C++ source rather than trusting the `7fc08da` message; ran the pure-Python suite; ran `ruff`/`ty`/`rumdl`; used small in-process probes for the model values and transition traces below. No C++ build and no GPU test was run because a serial ctest is in progress.

## Executive sign-off

- Current suite: **465/465 checks, exit 0** — 273/273 proofs, 83/83 known counterexamples, 76/76 reachability/witness checks, 33/33 sanity mutants, **47 components**.
- All **N-01 through N-09** are closed for the model defects they named. The error paths that used to be `BoolVal(True)`/guard-UNSAT proofs are now explicit error transitions classified as **witness**, not proof.
- The original F-02 (FP8 documentation/current-history), F-05 (`memory_opt`/`metrics_health` tautology), and F-07 (literal historical counterexamples) are **closed**; only low-severity residuals remain.
- No high-severity open model or source-mapping issue was found.
- The model suite can be signed off as **bounded evidence within its stated abstractions**, not as an unbounded proof.
- Publication sign-off is **conditional**: one open README limitation sentence (R-01) still contradicts the remediated model and section 14 of the same README. It is a one-sentence documentation correction, not a model change.

## N-finding status

| ID    | Status     | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ----- | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| N-01  | **closed** | `memory_opt._constructor_failure_check` now has a no-guard `construct` transition that sets `error=True, constructed=False`, and the check is `kind="witness", expected="sat"` (`formal/memory_opt.py:272-304`). The source throw is `src/cuda/memory_opt/memory_optimizer.cpp:144-146`. There is no `BoolVal(True)` query over a false guard.                                                                                                                  |
| N-01b | **closed** | The health `configure` action is unguarded; an invalid pair goes through the action effect with `error=True` and keeps the previous thresholds, and the check is a witness (`formal/metrics_health.py:157-168`, `:297-318`). The source setter is `src/cuda/memory_error/memory_error_handler.cpp:199-206`.                                                                                                                                                     |
| N-02  | **closed** | `sample_throw` sets `measured=False, error=True` and the check is a witness named "failed get_metrics throws and returns no snapshot" (`formal/metrics_health.py:99-106`, `:280-296`). Source `get_metrics` uses a local `MemoryMetrics` and `CUDA_CHECK` throws (`include/cuda/performance/memory_metrics.h:44-50`; `include/cuda/device/error.h:112-118`). The old "preserves previous snapshot" invariant is gone.                                           |
| N-03  | **closed** | `reset()` now sets `step=0` (`formal/memory_opt.py:103-113`), matching `memory_optimizer.cpp:193-197`. Probe after add/reset printed `0`.                                                                                                                                                                                                                                                                                                                       |
| N-04  | **closed** | The codec guard no longer contains `compressed <= size` (`formal/memory_opt.py:220-229`); copy and codec have separate invariants (`:243-257`). A probe with `size=4, compressed=6, capacity=8` is SAT and writes 6, so the old stronger-domain assumption is gone. Source codec returns `compressed_size` without an input bound (`memory_optimizer.cpp:66-105`).                                                                                              |
| N-05  | **closed** | `finish` takes a `record` flag; refusal passes `False` and preserves the previous ratio (`formal/memory_opt.py:185-212`); `_inv_refuse` asserts the unchanged `comp`/`ratio` (`:260-269`). Probe copy(4)+refuse(6,cap 5) gives `orig=10, comp=4, ratio=1`, matching source `record()` only on success (`memory_optimizer.cpp:43-47`, `:56-98`).                                                                                                                 |
| N-06  | **closed** | Health init is now `0.9/0.95` (`formal/metrics_health.py:143-154`), matching `memory_error_handler.cpp:27-28`. Probe printed `9/10, 19/20`.                                                                                                                                                                                                                                                                                                                     |
| N-07  | **closed** | The `value>=0` and `step>=0` guards were removed from `add_gradient` (`formal/memory_opt.py:115-121`); source `memory_optimizer.cpp:151-167` has no such guards. A `check_ready` action now runs the source predicate `has && step >= max_steps-1` (`:96-101`), and the readiness witness checks the computed `ready` value (`:384-407`). `max_steps=2` is still a fixed bounded instance; README says so.                                                      |
| N-08  | **closed** | ActivationBuffer now starts with both buffers released and has explicit `allocate` and `allocate_pong_failure` transitions (`formal/pipeline.py:349-427`). The old-leak path reaches `ping=true,pong=false` at step 1; a probe of `negated_invariant` returned SAT with first violation 1, while the fixed variant is UNSAT. Source is `src/cuda/pipeline/activation_buffer.cpp:32-50`.                                                                         |
| N-09  | **closed** | The FP8 module docstring now describes the current E5M2 branches and says the E4M3 encoder history is not modelled (`formal/fp8.py:1-19`); README says only the E5M2 historical encoder is modelled and the E4M3 carry/subnormal encoder history is not counted (`README.md:514-520`). The probe paragraph is explicitly historical, not a current header measurement (`:536-545`). Source `fp8_types.hpp:244-262,307-314` matches the current decoder/encoder. |

## Original partial findings

| ID                                    | Status     | Evidence                                                                                                                                                                                                                                                                                         |
| ------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| F-02 (FP8 current/history)            | **closed** | Current E5M2 decode is modelled with the `exp_bits == 0` branch (`formal/fp8.py:126-141`); historical pre-`a9999f2` decode/encode remain explicitly `old_*` (`:152-180`, `:282-293`, `:398-426`). README no longer claims E4M3 encoder history (`README.md:514-520`).                            |
| F-05 (memory_opt/metrics tautologies) | **closed** | Both modules are `TransitionSystem`-based; guard queries are replaced by error-transition witnesses at `formal/memory_opt.py:272-304` and `formal/metrics_health.py:297-318`. The former raw contradictions (`maxs <= 0 && maxs >= 1`, `0 == 0 && 0 != 0`, `ready != (cur >= maxs-1)`) are gone. |
| F-07 (literal historical checks)      | **closed** | Negative-stage literal row remains removed (`formal/pipeline.py:504-509`); ActivationBuffer pong failure is now a transition (`:412-416`, `:486-502`); README section 14 says allocation success/pong failure are modelled (`README.md:594-598`).                                                |

## Spot audit 1: `memory_opt.py`

The accumulator state is `step/count/sum/has/max_steps/ready` plus ghosts (`formal/memory_opt.py:54-122`).
`add_gradient` sums and records without value/step guards, matching `src/cuda/memory_opt/memory_optimizer.cpp:151-183`
for the documented scalar abstraction. `reset` restores `step=0`, `has=False`, `ready=False`, matching `:193-197`.
`check_ready` computes the same predicate as `is_ready_to_apply` (`:199-201`) and is a separate action, so the witness
is a check of that predicate rather than an unconditional invariant.

The compressor state is `orig/comp/ratio/written/last_compressed` (`formal/memory_opt.py:160-236`). Copy writes exactly
`input_size`; codec writes the reported `compressed` size without an assumed `<= input` bound; refusal returns 0,
increments original bytes, and leaves `comp`/`ratio` unchanged (`:185-269`). The success, refusal, and codec paths match
the structure of `memory_optimizer.cpp:39-105`. The remaining non-source abstraction is the codec-error fallback to a
copy (`memory_optimizer.cpp:67-75`, `:78-83`), which README lists as not modelled.

Residual low limitation R-03: `ready` is a materialized result of the last `check_ready` action (`formal/memory_opt.py:96-101`), while the source `is_ready_to_apply()` is a pure function. After a later `add_gradient` without another check, the stored `ready` may be stale. No proof uses `ready` as a continuous invariant; the readiness check is explicitly a witness. If the model is later cited as a continuous readiness state, it should be recomputed on add or documented as "last observed".

## Spot audit 2: `metrics_health.py`

The metrics system has `sample_success` and `sample_throw` (`formal/metrics_health.py:55-119`). Success computes `used=total-avail` and `util=used/total*100`; throw sets `error=True, measured=False`. Source `get_metrics` constructs a local metrics object and throws on `cudaMemGetInfo` failure, so the "no snapshot" witness is honest; it no longer claims a previous snapshot.

The health system initializes `0.9/0.95` (`:143-154`) and has an unguarded `configure` whose fixed variant stores only
valid pairs and records `error=True` for invalid pairs while preserving the previous thresholds (`:157-168`). The
invalid-threshold check is a witness (`:297-318`), matching the source setter's throw-before-store behavior
(`memory_error_handler.cpp:199-206`). `observe` maps `u >= critical` to Critical, `u >= warning` to Warning, otherwise
Healthy and `healthy = u < critical` (`:177-189`), matching `:98-107`. The historical `old_inverted` configure remains a
separate variant.

No new guard tautology or previous-snapshot overclaim remains. Zero-total division is correctly left as an arithmetic limitation in README, not counted as a proof.

## Spot audit 3: `pipeline.py` ActivationBuffer

`build_activation_system` starts with both buffers released, has an `allocate` success transition and an
`allocate_pong_failure` transition (`formal/pipeline.py:349-427`). The fixed failure effect releases both; the old-leak
effect leaves `ping_alloc=True, pong_alloc=False` (`:372-389`). The fixed invariant proof is UNSAT over the fixed
transitions, and the old-leak trace is SAT with first violation at step 1; the transition is therefore real rather than
an initial-state assertion. This matches the source cleanup in `activation_buffer.cpp:32-50` and the historical leak
described by commit `cef01b8`.

The model only represents a pong allocation failure, not a ping allocation failure; the source has both allocation sites. README section 14 states the pong-failure abstraction; the global limitations section is stale (R-01). This is a bounded limitation, not a false safety claim.

## Spot audit 4: `fp8.py`

The current E5M2 decoder includes the `exp_bits == 0` subnormal branch (`formal/fp8.py:126-141`), matching
`fp8_types.hpp:307-314`; the current E5M2 encoder is not modelled directly, but the historical pre-`a9999f2` encoder is
kept as an `old_*` model (`:398-426`). The E4M3/E5M2 special checks use Z3 FP `+inf/-inf/NaN/signed zero` rather than a
bit-tag table compared with itself (`:315-350`). Finite bounds and E4M3 exp-field-15 checks remain as before. The E4M3
encoder history is explicitly not modelled and not counted (`README.md:514-520`), resolving N-09.

The special-value decoder is still a hand-written model of the source's five special returns; it is model-level, not an execution of `fp8_to_float`. README says so in the FP8 limitations, and the probe output is explicitly labelled historical. No new tautology or false current-source claim was found.

## Residual low-severity items

**R-01 (closed, documentation contradiction).** `README.md:1741-1746` said ActivationBuffer "models the live/released ping/pong state, not cudaMalloc failure transitions", while `README.md:594-598` says it models allocation success and pong failure and the model has `allocate_pong_failure` (`formal/pipeline.py:412-416`). The global limitation now says the pong allocation-failure transition is modelled, so the contradiction is gone. No check changed.

**R-02 (closed, traceability).** The module docstrings no longer pin an old source head; they say "sources at verification time" or "Source of truth ... at verification time". The line references were already consistent with the checks.

**R-03 (low, bounded abstraction).** `memory_opt.ready` is a cached value of the last `check_ready` action, not a continuously maintained source state; it is only used by the readiness witness. `max_steps` is fixed at 2 for the witness, while the source constructor accepts a parameter. Both are declared model limits; they are not presented as unbounded readiness proofs.

## Final credibility statement

The suite is **not** an unbounded verification of Nova. Every proof is conditional on:

- the bounded step count and the finite abstraction in the corresponding module;
- the hand-written mapping from the C++ transition/guard to the model action;
- the omitted behaviour listed in README limits (threads, real CUDA calls, allocation failures beyond the modelled pong case, codec error fallback, float payload details, and so on).

Within those limits, the remediated rows that survived this spot audit are credible: KV current count/refcount/scan,
MemoryPool fixed-path accounting, pipeline bubble arithmetic, GraphExecutor recapture, preemption `extend_timeout`, the
current FP8 decoders, and the rewritten `memory_opt`/`metrics_health` transitions. The error-path rows are correctly
classified as witnesses, not proofs. The FP8 special-value and `memory_opt.ready` rows remain model-level abstractions
and must not be quoted as source-execution results.

**Sign-off decision:** model suite **approved as bounded evidence**. R-01 and R-02 are closed; R-03 remains a declared bounded-abstraction limitation. This is not an unconditional, unbounded proof of the C++ runtime.

## Reproducible evidence

```bash
cd /workspace/nova
git rev-parse --short HEAD

cd tools/formal
PYTHONPATH=. .venv/bin/python verify.py
```

Observed:

```text
z3 5.5.0, 465 queries across 47 real components, bound depth <= 10 steps
bounded proofs (UNSAT expected):        273/273 passed
known counterexamples reproduced (SAT): 83/83
reachability / witness checks:          76/76
harness sanity mutants reported SAT:    33/33
total checks:                           465/465 passed
Result: PASS
```

Tooling:

```bash
cd /workspace/nova/tools/formal
.venv/bin/ruff check formal verify.py
.venv/bin/ruff format --check formal verify.py
.venv/bin/ty check

cd /workspace/nova
rumdl check tools/formal/README.md tools/formal/COVERAGE.md tools/formal/AUDIT_SIGNOFF.md
```

Observed: `ruff` all checks passed; `38 files already formatted`; `ty` all checks passed; `rumdl` no issues. A probe of the remediated model states:

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from formal import memory_opt, metrics_health, pipeline
from formal.bmc import concrete_path, solve, eval_expr, symbolic_path, negated_invariant, first_violation

p = concrete_path(memory_opt.build_accumulator("fixed"), [
    ("add_gradient", {"step": 0, "value": 1}), ("reset", {})])
v = solve(p)
print("reset step:", eval_expr(v.model, p.states[-1]["step"]))  # 0

p = concrete_path(memory_opt.build_compressor(), [
    ("compress_codec", {"size": 4, "compressed": 6, "capacity": 8})])
v = solve(p)
print("codec 6>4:", v.status, eval_expr(v.model, p.states[-1]["written"]))  # sat, 6

p = concrete_path(memory_opt.build_compressor(), [
    ("compress_copy", {"size": 4, "capacity": 8}),
    ("compress_refuse", {"size": 6, "capacity": 5})])
v = solve(p)
print("refusal ratio:", eval_expr(v.model, p.states[-1]["ratio"]))  # 1

h = metrics_health.build_health("fixed")
print("health defaults:", h.init["warning"], h.init["critical"])  # 9/10, 19/20

for variant in ("old_leak", "fixed"):
    path = symbolic_path(pipeline.build_activation_system(variant), 2)
    inv = pipeline._inv_activation_buffers
    v = solve(path, negated_invariant(path, inv))
    print(variant, v.status, first_violation(path, v.model, inv) if v.status == "sat" else None)
PY
```

Observed: `0`, `sat 6`, `1`, `9/10 19/20`, `old_leak sat 1`, `fixed unsat`.

## Appendix A: counts

| Item                 | Actual | README/COVERAGE                                         |
| -------------------- | ------ | ------------------------------------------------------- |
| components           | 47     | 47 (`README.md:45`)                                     |
| modules              | 35     | 35 (`COVERAGE.md:24`)                                   |
| total checks         | 465    | 465 (`README.md:36-40`, `:1047-1051`; `COVERAGE.md:24`) |
| proofs               | 273    | 273                                                     |
| counterexamples      | 83     | 83                                                      |
| reachability/witness | 76     | 76                                                      |
| sanity               | 33     | 33                                                      |

Per-module counts for the four spot-audited files (from the verify table):

| Module/component           | Total | Proofs | Counterexamples | Witnesses | Sanity |
| -------------------------- | ----- | ------ | --------------- | --------- | ------ |
| `memory_opt/accum`         | 6     | 3      | 1               | 2         | 0      |
| `memory_opt/compression`   | 5     | 3      | 0               | 2         | 0      |
| `memory/metrics`           | 3     | 2      | 0               | 1         | 0      |
| `memory/health-thresholds` | 5     | 2      | 1               | 2         | 0      |
| `pipeline`                 | 13    | 6      | 5               | 2         | 0      |

## Appendix B: limits of this sign-off

- The C++ tree was not built or run, and no GPU/ctest was run. The source evidence is static reading; GraphExecutor's property test was read, not executed.
- The in-process probes evaluate the abstract transition systems, not the C++.
- Only the eight follow-up areas and the named spot audits were reviewed; other modules remain covered by the earlier audit report and were not re-reviewed here.
- Line numbers are those at `31fec0c`; future source/model moves require re-checking them.
