# Final sign-off: second formal-audit remediation

**Date:** 2026-12-13

**Base:** `11c49e8` (repository HEAD while this report was written). The remediation under
review is `11c49e8` ("remove fake proofs found by the second audit"); the preceding audit is
AUDIT_2.md. Only this file was written; no model, product code, test, README, or COVERAGE file
was changed, and no commit was made.

**Method:** read the rewritten `checkpoint.py`, `fft_activation.py`, `retry.py`, and
`streaming_cache.py`, checked the remaining high findings against the C++ source, ran the full
suite and the language/format tooling, and used small in-process probes for the new transitions.
No C++ build and no GPU/ctest was run.

## Executive sign-off

- Current suite: **446/446 checks, exit 0** — 251/251 proofs, 73/73 known counterexamples,
  80/80 reachability/witness checks, 9/9 arithmetic/formula constraints, 33/33 sanity mutants,
  47 components. This matches `README.md:36-41`, `README.md:1065-1070`, and
  `COVERAGE.md:24`.
- All high findings from AUDIT_2 are **closed for the raw tautology/proof-shape issue**:
  retry's vacuous liveness row is removed; checkpoint is a byte-offset transition system;
  fft_activation has plan/launch transitions with error/empty witnesses; streaming's old
  weighted branch no longer frees the whole pool; timeout/ownership gaps are explicit
  limitations; comm/int8 rows are in the **arithmetic** category, not proofs.
- No new raw `BoolVal(True)` query or definitional contradiction was found in the four
  spot-audited rewrites. Error, empty, and launch rows are labelled `witness`, not `proof`.
- Residual items are **bounded limitations**, not open high-risk proof failures:
  the FFT tag table is an abstract model rather than the source switch; the checkpoint decoder
  allows reads before a successful prefix and does not model shape/element overflow; the
  streaming old branch has an abstract `freed_blocks` parameter. These are documented in the
  report and in README; they do not make a current proof row false, but they limit what the row
  can be cited for.
- **Sign-off: approved as bounded evidence within the stated abstractions.** This is not an
  unbounded proof of the C++ runtime.

## High-finding status

| AUDIT_2 finding                                                   | Status                                    | Evidence                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Retry liveness query false by construction                        | **closed**                                | `_no_stuck_running_state` and its `stuck_path` check are removed from `formal/retry.py`; the result table no longer has the row (`README.md:114-151`). The remaining retry proofs are the attempt-bound/delay transitions and witnesses.                                                                                                                                                    |
| Checkpoint proof/history rows were raw contradictions or literals | **closed**                                | `formal/checkpoint.py:45-127` is now a decoder transition system (`read_prefix`, `read_field`, `decode_tensor`, `verify_checksum`); `:159-248` has one bounds proof and four error/empty **witnesses**. The old `in_bounds && offset+count>blob`, prefix, truncated, checksum and manifest-line-count rows are gone; so are the `35abd24`/`35555f0`/`91a4c76` literal replays.              |
| FFT type/validation/history rows were tautologies                 | **closed** (residual model-level mapping) | `formal/fft_activation.py:50-139` is a plan-creation transition with rank/dim/type inputs and a non-identity tag table; `:175-245` has one plan-mapping proof plus zero-length and activation **witnesses**. The old `mapped != t`, `n==0 && n>0`, literal historical, and alpha raw-contradiction rows are removed. The mapping is still a hand abstraction, not the C++ switch; see R-02. |
| Streaming old weighted branch freed the whole pool                | **closed**                                | `formal/streaming_cache.py:187-232` frees `freed_blocks` for the weighted branch (capped by total) instead of setting `free=total`; the no-weight replay remains `freed_blocks=0`. A weighted witness at `:525-550` covers the abstract case. The queue counters are now explicitly labelled model ghosts (`:32-35`, README `:357-370`).                                                    |
| Timeout negative-timeout/cancellation gaps                        | **closed as explicit limitation**         | The model still guards `timeout >= 0` (`formal/timeout_ctx.py:159`, `:466`, `:476`); README states negative timeouts, cancellation, and the one-parent/one-child abstraction are out of scope (`README.md:197-201`). No proof claims those cases.                                                                                                                                           |
| Ownership empty-release/count-0/reset gaps                        | **closed as explicit limitation**         | Release guards remain non-empty (`formal/ownership.py:366-370`, `:965`); README says empty release, Buffer count-0 construction, and reset-from-live/foreign/arbitrary-pointer are outside the model (`README.md:483-487`). The fixed proofs are conditional on those guards and are labelled accordingly.                                                                                  |
| Comm/int8 history rows were proof-shaped arithmetic               | **closed**                                | `comm_recovery.py` delay rows use `kind="arithmetic"`; the old historical clamp-before-jitter row is removed. `int8_quant.py` rows are `kind="arithmetic"`; the old asymmetric literal row is removed (`README.md:570-585`, `:802-808`). `verify.py` reports 9/9 arithmetic constraints.                                                                                                    |

## Spot audit 1: `checkpoint.py`

The rewritten model is a byte-offset transition system (`formal/checkpoint.py:45-127`):
`read_prefix` validates `actual >= 8 && declared == actual-8` and starts at offset 8;
`read_field` advances a generic width or errors; `decode_tensor` consumes
`8+name+8+shape+4+data` bytes only when the whole record fits; `verify_checksum` errors on a
mismatch after a successful decode. `_inv_ok_bounds` (`:139-144`) checks the `OK` state keeps
`offset` in `[0, blob]` and a non-negative payload. The single proof at `:159-169` exercises
that invariant; the prefix-mismatch, truncated-tensor, checksum-mismatch, and empty-payload
rows are `kind="witness"` (`:171-247`).

This matches the source's `in_bounds` (`checkpoint_manager.cpp:405-408`), prefix/actual size
validation (`:547-558`), bounded decoder (`:429-520`), and checksum branch (`:576-603`) at the
byte-count level. The former proof rows were contradictions of their own definitions; those
are gone.

Residual bounded limitation R-01: `read_prefix`, `read_field`, `decode_tensor`, and
`verify_checksum` are not guarded on a successful prefix, and `read_field` can run in the
initial state. The source decoder first reads the prefix and then walks fields. The model is
therefore an over-approximation; the bounds proof is a safe invariant over that
over-approximation, but the row should not be read as "the source decoder path was executed."
The source's `shape_size % 8`, negative shape dimensions, element-product overflow, dtype
handling, and map writes are also not modelled; README says byte-count abstraction, not
serialized bytes/map writes.

## Spot audit 2: `fft_activation.py`

`build_plan` (`formal/fft_activation.py:50-115`) has a `create_plan` transition with rank,
dimensions, and type. `dims_ok` requires nx positive/within INT_MAX, ny for rank 2/3, nz for
rank 3, and rank 1..3; `type_ok` is 0..3. `mapped` is a **non-identity** table
(0x100/0x200/0x300/0x400); `_inv_plan_mapping` (`:122-139`) checks rank and the type-to-tag
implications. The zero-length row is a witness (`:190-208`), and the two activation rows are
witnesses (`:210-245`).

The zero-length and activation raw contradictions are removed, and the old historical
literal rows are gone. `build_activation` (`:142-168`) increments `launches` only when
`n > 0` and stores `alpha`; the n=0 and n=7 rows are witnesses, not proofs.

Residual bounded limitation R-02: the tag table (0x100/0x200/0x300/0x400) is an abstract
model, not the source's `CUFFT_R2C/D2Z/C2R/C2C` enum values (`include/cuda/fft/fft_types.h:45`),
and `_inv_plan_mapping` verifies the model's table rather than executing the source switch
(`src/cuda/fft/fft.cu:65-139`). A wrong hand transcription of the switch would not be caught
by this proof. The model also does not model `size_ = nx*ny*nz` overflow (README states this),
so the plan proof is branch mapping/rank only. The activation rows are witnesses of a
launch-count abstraction, not kernel execution.

## Spot audit 3: `retry.py`

The blocking liveness row was removed; `rg` finds no `_no_stuck_running_state` and no
`stuck_path` in `formal/retry.py`. The remaining attempt-bound system (`:72-218`) and delay
system (`:297-385`) are transition systems: `attempts <= max_attempts`, running below cap,
per-attempt increments, circuit rejection, reset, capped backoff, and jitter bounds are
postconditions of actual actions. The historical `calculate_backoff(0)`/fixed-rejection
arithmetic rows are also gone (`README.md:141-151`). The jitter non-monotonicity row remains
an intentional SAT witness, not a safety proof.

Residual limitation: the delay model fixes `max_attempts=5`, as documented; the circuit
breaker's real atomics/thread state are not modelled. No new tautology was found in the
remaining retry rows.

## Spot audit 4: `streaming_cache.py`

The queue model still uses ghost counters `requests/completed/pending`; the docstring now says
they are model bookkeeping, not members of the source class (`formal/streaming_cache.py:32-35`),
and README repeats that (`README.md:357-370`). The fixed eviction action frees
`request + extra` under the capacity guard; `_inv_evict_fulfills` is a postcondition of that
action, not a sequence-level source proof. The old weighted branch now frees a parameterized
`freed_blocks` (`:187-232`) instead of the whole pool; the no-weight replay uses
`freed_blocks=0`, and the weighted case is a witness (`:530-550`).

This closes the specific "weighted branch frees the whole pool" error. Residual bounded
limitation R-03: `freed_blocks` is an unconstrained model parameter, not derived from a
sequence hold count; the weighted witness demonstrates the abstraction, not the source's
sequence ordering. The model remains a count abstraction with no sequence identities or
importance ordering; README says so.

## Other second-audit areas

- **timeout_ctx**: no model changes beyond qualifier names; README now explicitly states the
  non-negative timeout, cancelled-operation, one-operation, and one-child limitations
  (`README.md:197-201`). The fixed transition proofs match `timeout.cpp:24-209` within those
  bounds.
- **ownership**: no structural model change; README now explicitly states the non-empty
  release, Buffer count-0, and reset-from-live/foreign/arbitrary-pointer limitations
  (`README.md:483-487`). The fixed Buffer/unique_ptr proofs remain within the 3-block
  abstraction.
- **comm_recovery**: the circuit/classifier transition proofs remain; the delay rows are now
  `arithmetic`, and the old clamp-before-jitter historical row is removed. `verify.py` reports
  the arithmetic category separately (`README.md:1067-1068`).
- **int8_quant**: all formula checks are now `arithmetic`; the historical asymmetric literal
  example is removed. The README explicitly calls them formula constraints, not compiled-kernel
  proofs (`README.md:570-585`).

## Residual items and their status

| ID   | Item                                                                                                                                                   | Status                             | Impact                                                                                                                    |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| R-01 | Checkpoint decoder is an over-approximation: reads are not gated on a successful prefix; shape/element/dtype details are not modelled                  | bounded limitation, not open high  | The bounds proof is safe over the over-approximation; do not cite it as a full source decoder or checksum implementation. |
| R-02 | FFT tag table is abstract (0x100..) and the proof checks the model table, not the source `cufftType` switch; `size_t` product overflow is not modelled | bounded limitation, not open high  | Valid only as a branch/rank abstraction; not a proof of the compiled switch or overflow behavior.                         |
| R-03 | Streaming old weighted branch accepts an unconstrained `freed_blocks` parameter; queue counters are ghosts                                             | bounded limitation, not open high  | The witness covers the abstraction; no sequence-level eviction or source queue-counter proof.                             |
| R-04 | Timeout negative timeouts/cancellation and ownership empty release/count-0/reset paths are not modelled                                                | explicit limitation, not open high | Proofs are conditional on the documented guards; no current row claims those cases.                                       |
| R-05 | Retry delay fixes `max_attempts=5`; comm delay is Real and omits int cast/overflow; INT8 is exact Real                                                 | explicit limitation, not open high | These are documented formula/bounded-instance limitations; arithmetic rows are not source proofs.                         |

No high-risk proof row from AUDIT_2 remains open.

## Final credibility statement

The suite is **not** an unbounded verification of Nova. Every UNSAT row is conditional on:

- the bounded step count and finite abstraction of the corresponding model;
- the hand-written mapping from C++ state/guards to model actions;
- the omitted behavior listed in each README limitation section.

Within those bounds, the strongest second-batch evidence is: timeout_ctx single-operation and
capacity transitions, ownership Buffer/unique_ptr lifecycle transitions, comm_recovery
circuit/classifier transitions, and the retry attempt/delay transitions. Checkpoint,
fft_activation, and streaming_cache are useful bounded abstractions, but their proofs/witnesses
must not be quoted as source-execution, sequence-ordering, or compiled-switch proofs.

**Sign-off decision:** approved as bounded evidence at `11c49e8`; the current 446/446 run is
reproducible and the high proof-shape defects from AUDIT_2 are closed. Residual items R-01
through R-03 are documentation-bounded abstractions, not open high findings. This is not a
claim of unbounded verification or binary equivalence.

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
rumdl check tools/formal/README.md tools/formal/COVERAGE.md tools/formal/AUDIT_2_SIGNOFF.md
```

Observed: `ruff` all checks passed; `38 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

Spot-audit probes for the rewrites:

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from formal import checkpoint, fft_activation
from formal.bmc import concrete_path, solve, eval_expr

p = concrete_path(checkpoint.build_decoder(), [
    ("read_prefix", {"actual": 9, "declared": 99})])
v = solve(p)
print("checkpoint prefix fail status:", eval_expr(v.model, p.states[-1]["status"]))  # ERROR=1

p = concrete_path(checkpoint.build_decoder(), [
    ("read_prefix", {"actual": 8, "declared": 0}),
    ("verify_checksum", {"matches": True})])
v = solve(p)
print("empty payload:", eval_expr(v.model, p.states[-1]["status"]),
      eval_expr(v.model, p.states[-1]["tensors"]))  # OK, 0

p = concrete_path(fft_activation.build_plan(), [
    ("create_plan", {"rank": 1, "nx": 0, "ny": 1, "nz": 1, "type": 0})])
v = solve(p)
print("zero 1D plan:", eval_expr(v.model, p.states[-1]["error"]))  # True

p = concrete_path(fft_activation.build_activation(), [
    ("launch_activation", {"n": 0, "alpha": -0.25})])
v = solve(p)
print("empty launch:", eval_expr(v.model, p.states[-1]["launches"]))  # 0
PY
```

Observed: checkpoint prefix failure is `ERROR`, empty payload is `OK/0`; zero 1D plan is
`error`; empty activation launches 0. The checkpoint/FFT error and empty rows are witnesses,
not proofs.

## Appendix A: counts

| Item                   | Actual | README/COVERAGE                       |
| ---------------------- | ------ | ------------------------------------- |
| components             | 47     | 47 (`README.md:45`)                   |
| modules                | 35     | 35 (`COVERAGE.md:24`)                 |
| total                  | 446    | 446 (`README.md:36-41`, `:1065-1070`) |
| proofs                 | 251    | 251                                   |
| counterexamples        | 73     | 73                                    |
| witnesses/reachability | 80     | 80                                    |
| arithmetic             | 9      | 9                                     |
| sanity                 | 33     | 33                                    |

Per-module counts for the four spot-audited files (from `verify.py`):

| Component             | Total | Proofs | Counterexamples | Witnesses | Arithmetic | Sanity |
| --------------------- | ----- | ------ | --------------- | --------- | ---------- | ------ |
| `error/retry`         | 15    | 10     | 1               | 3         | 0          | 1      |
| `checkpoint`          | 5     | 1      | 0               | 4         | 0          | 0      |
| `fft/plan`            | 2     | 1      | 0               | 1         | 0          | 0      |
| `quantize/activation` | 2     | 0      | 0               | 2         | 0          | 0      |
| `memory/stream`       | 12    | 6      | 1               | 4         | 0          | 1      |

## Appendix B: limits of this sign-off

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; the model probes execute only abstract transition systems.
- The audit covers the high findings from AUDIT_2 and the four rewritten models; other
  second-batch models were spot-checked only at the level described above.
- Line numbers are those at `11c49e8`; future source/model moves require re-checking them.
- Nothing here claims unbounded verification, refinement against C++ semantics, or binary
  equivalence.
