# Second independent audit: eight additional Nova Z3 models

**Audit date:** 2026-12-13

**Base:** `9335c06` (repository HEAD while this report was written). The models audited are
`retry`, `timeout_ctx`, `ownership`, `checkpoint`, `streaming_cache`, `comm_recovery`,
`int8_quant`, and `fft_activation`. Only this file was written; no model, product code, test,
README, or COVERAGE file was changed, and no commit was made.

**Method:** read each model and its cited C++ source instead of relying on README claims;
checked state variables, transitions and guards, whether an UNSAT result follows from the
encoded transition system rather than from the query's own definition, and whether historical
SAT traces are actual old-code models. Ran the full suite, `ruff`, `ty`, and `rumdl`; used short
in-process probes where a claim needed a concrete model value or a reachability counterexample.
No C++ build and no GPU test was run.

## Summary

- Full suite: **465/465 checks, exit 0** — 273/273 proofs, 83/83 known counterexamples,
  76/76 reachability/witness checks, 33/33 sanity mutants, 47 components.
- Tooling: `ruff check`, `ruff format --check`, and `ty check` pass; `rumdl` passes.
- Eight models were audited. **Two are high-risk as proof sources**: `checkpoint` and
  `fft_activation` contain many rows whose UNSAT result is a raw arithmetic contradiction or
  a definition compared with itself, not evidence about the C++ implementation. `retry` has a
  high-risk vacuous liveness query. These rows are called out explicitly under "Rows that
  cannot be used as proofs".
- The strongest second-batch evidence is `timeout_ctx` (single-operation and capacity systems),
  the fixed `ownership` lifecycle proofs within their 3-block abstraction, `comm_recovery`'s
  circuit/classifier transitions, and the bounded `retry` counter/delay models.
- `streaming_cache` and `int8_quant` are credible only as count/formula abstractions; several
  historical rows are hand-written arithmetic examples rather than old-code executions.

## Audit table

| Model             | Claims examined                                                 | Model refs                                                             | Source refs                                                                                       | Verdict                                                                        |
| ----------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `retry`           | attempt bound, delay, jitter, liveness row, historical backoff  | `formal/retry.py:72-218`, `:297-385`, `:441-727`                       | `include/cuda/error/retry.hpp:244-321`                                                            | Core bound/delay supported; liveness row vacuous; historical checks arithmetic |
| `timeout_ctx`     | operation expiry, capacity accounting, parent/child propagation | `formal/timeout_ctx.py:92-235`, `:240-335`, `:380-543`                 | `src/cuda/error/timeout.cpp:24-209`; `src/cuda/error/timeout_context.cpp:5-24`                    | Core transition proofs supported; negative-timeout and cancellation omissions  |
| `ownership`       | Buffer/unique_ptr resize, move, release, reset, destructor      | `formal/ownership.py:126-420`, `:840-1035`, `:600-820`, `:1200-1365`   | `include/cuda/memory/buffer-inl.h:56-134`; `include/cuda/memory/unique_ptr.h:24-92`               | Fixed proofs credible; empty-release/count-0/reset omissions                   |
| `checkpoint`      | bounds, prefix, decoder, checksums, transactional load          | `formal/checkpoint.py:97-146`, `:147-350`                              | `src/cuda/checkpoint/checkpoint_manager.cpp:405-610`                                              | Most proof rows are tautologies; cannot be used as decoder/checksum proofs     |
| `streaming_cache` | prefetch queue, eviction count, threshold                       | `formal/streaming_cache.py:68-145`, `:155-255`, `:262-335`, `:324-519` | `src/cuda/memory/streaming_cache_manager.cpp:55-200`                                              | Count abstraction; old weighted variant mismatched; queue counters are ghosts  |
| `comm_recovery`   | circuit breaker, retry delay, classification                    | `formal/comm_recovery.py:97-180`, `:297-460`                           | `include/cuda/comm/comm_error_recovery.h:80-186`; `src/cuda/comm/comm_error_recovery.cpp:167-405` | Circuit/classifier supported; historical delay is hand arithmetic              |
| `int8_quant`      | rounding, clamp, dequantize, historical asymmetric form         | `formal/int8_quant.py:100-245`                                         | `include/cuda/quantize/int8_kernels.hpp:28-48`; `src/cuda/quantize/int8_kernels.cu:17-201`        | Formula-level credible; history is a literal example, not old kernel           |
| `fft_activation`  | type mapping, 1D validation, rank/size, activation launch       | `formal/fft_activation.py:66-205`                                      | `src/cuda/fft/fft.cu:20-270`; `src/cuda/quantize/fp8_activation.cu:55-110`                        | Many proof/history rows are tautologies; cannot be used as source proofs       |

## Findings

### Retry

**R-01 (model bug, high): the liveness query is false by construction.**
`_no_stuck_running_state` (`formal/retry.py:205-218`) computes
`circuit_check_enabled = phase == RUNNING` and returns
`phase == RUNNING && !(attempt_enabled || circuit_check_enabled)`. Since
`circuit_check_enabled` is the same `phase == RUNNING`, the conjunction is false for every
RUNNING state. The check at `:518-525` therefore cannot fail, regardless of whether the actual
loop actions are enabled. Probe: removing `attempt_success`, `attempt_failure`,
`attempt_failure_exhausted`, and `circuit_reject` still leaves the query UNSAT. The README claim
that "no running state has zero enabled loop steps" (`README.md:121-122`; result row `:1152`)
is unsupported. This row cannot be used as a liveness or deadlock proof.

**R-02 (model bug/wording overclaim, medium): historical backoff checks are arithmetic
literals.** The "historical `calculate_backoff(0)` returned 50 ms" row uses a raw
`solver_check` on `100 * 2^-1 == 50` (`formal/retry.py:700-720`), not a model of the pre-fix
function. The "fixed rejects attempt < 1" row is `attempt == 0 && attempt >= 1`
(`:715-727`), a raw contradiction. Source `include/cuda/error/retry.hpp:244-263` has the
index and cap checks, but neither row executes the C++ branch. They are arithmetic
observations, not historical traces or a proof of the fixed function.

The attempt-bound system (`:72-218`) and the delay/jitter action system (`:297-385`) are
otherwise credible within their stated abstractions: `attempts <= max_attempts`, running below
the cap, per-attempt increment, circuit rejection, reset, and capped/truncating delay formulas
are encoded as transitions and match `retry.hpp:244-321`. The delay model fixes
`max_attempts=5`, as documented.

### Timeout context / manager

**T-01 (bounded limitation, medium): negative timeouts are excluded by the model.** The
operation `start` guard requires `timeout >= 0` (`formal/timeout_ctx.py:154-161`); parent and
child starts likewise require `timeout >= 0` (`:463-478`). The C++ `start_operation` and
`timeout_context` constructor do not validate the sign of the `std::chrono::milliseconds`
argument (`src/cuda/error/timeout.cpp:24-45`; `src/cuda/error/timeout_context.cpp:5-24`).
Negative deadlines are therefore outside the model, and the "start sets deadline" / parent
propagation claims are conditional on a non-negative timeout.

**T-02 (bounded limitation, low): cancellation is not modelled.** The source watchdog excludes
cancelled operations (`timeout.cpp:181-209`), while the model's operation has only `tracked`,
`notified`, and `notifications`; `notify` is enabled for any expired, un-notified tracked
operation (`formal/timeout_ctx.py:170-179`). The README lists cancellation as out of scope. The
"watchdog reports only expired operations" proof is true of the model but does not cover the
cancelled branch.

**T-03 (bounded limitation, low): one operation/parent and one child slot.** The parent/child
system requires the previous child to be gone before a new parent starts
(`formal/timeout_ctx.py:457-478`), and the capacity model has one operation count. The source
manager supports a map of operations and independent parent contexts. The core transition
claims are credible only within these bounds.

The single-operation proofs — remaining non-increasing, expiry monotone, expired implies zero,
notification at most once, and the documented `now == deadline` boundary — match
`timeout.cpp:79-104` and `:181-209` and are the strongest part of this model. The capacity
accounting is also a faithful abstraction of `start_operation`/`end_operation` and
`active_count`.

### Ownership

**O-01 (over-strong guard, medium): empty `release()` is not modelled.** `Buffer`'s
`release_a` requires `data_a > 0` (`formal/ownership.py:366-370`); `unique_ptr`'s requires
`ptr_a > 0` (`:965`). Source `Buffer::release` / `unique_ptr::release` return null and clear the
object on an empty owner (`include/cuda/memory/buffer-inl.h:101-107`;
`include/cuda/memory/unique_ptr.h:66-73`). The fixed proofs cover only non-empty release; an
empty release is a legal no-op and can be a caller path.

**O-02 (bounded limitation, medium): `unique_ptr::reset` is only modelled from a RELEASED
block.** `reset_a_from_released` requires the target block to be in `RELEASED`
(`formal/ownership.py:974-991`). Source `reset(T*)` accepts any pointer, including a pointer
from another owner or the current pointer (`unique_ptr.h:76-82`); those calls are not modelled.
They include ownership-transfer misuse and the same-pointer reset that the source does not
guard; the model's fixed proofs therefore do not cover all legal/misuse API inputs.

**O-03 (bounded limitation, low): Buffer count 0 is not a transition.** `allocate_a/b` rejects
`count < 1` (`formal/ownership.py:180-190`); the source `Buffer(count)` calls `cudaMalloc` with
`count * sizeof(T)` even for zero (`buffer-inl.h:56-60`). The empty initial state is a proxy,
but the constructor path and its allocation result are not modelled.

The fixed Buffer/unique_ptr lifetime proofs — publication after allocation, failed resize
no-op, move transfer, move-assignment release, self-move no-op, release hand-off, reset, and
destructor free — match the source ordering in `buffer-inl.h:56-134` and
`unique_ptr.h:24-92` within the 3-block abstraction. The historical `1482b8a` resize and
`70df2f2` release-documentation traces correspond to the cited behaviour.

### Checkpoint

**C-01 (model bug/wording overclaim, high): most "proof" rows are raw contradictions or
definitions.** Representative rows:

- `every accepted field range is inside the blob` (`formal/checkpoint.py:154-169`) conjoins
  `in_bounds(blob, offset, count)` with `offset + count > blob_size`; `in_bounds` is
  `offset <= size && count <= size - offset` (`:52-54`), so the conjunction is UNSAT by
  arithmetic. Source `in_bounds` is `checkpoint_manager.cpp:405-408`.
- `a length prefix must equal the real payload size` (`:172-183`) conjoins
  `declared != actual - 8` with `read_blob_accepts`, which is defined as
  `actual >= 8 && declared == actual - 8` (`:56-58`). No `read_blob` execution is modelled;
  source is `checkpoint_manager.cpp:547-558`.
- `a truncated tensor record cannot decode` (`:211-228`) conjoins `required > payload` and
  `required <= payload`. There is no decoder transition; source is
  `checkpoint_manager.cpp:429-520`.
- `present checksums must match` (`:263-274`) defines
  `accepted = !present || matches`, then asserts `present`, `!matches`, and `accepted`. It is a
  definitional contradiction, not a model of the load path (`checkpoint_manager.cpp:576-603`).
- `manifest line count` (`:308-323`) asserts
  `5 + model_tensors + optimizer_tensors != 5 + model_tensors + optimizer_tensors`; pure
  algebra.

These rows cannot be used as proofs of the checkpoint decoder, bounds checks, or checksum
verification. README `:723-732` presents them under "Proven"; that is an overclaim.

**C-02 (model bug, high): the historical rows are literal examples.** `35abd24`
(`:185-210`) uses the constants 9, 8, 1<<63; `35555f0` (`:241-261`) uses `0 == 0` and
`True`; `91a4c76` (`:276-293`) uses `present`, `!matches`, and `True`. None models the old
allocator, old empty-vector `memcpy`, or old load path. The SAT results are arithmetic
tautologies and cannot be called historical replays. Source history is in
`checkpoint_manager.cpp:230-610`.

**C-03 (model-level limitation, medium): the transactional-load proof is a two-branch
action.** `build_load_system` (`formal/checkpoint.py:97-146`) has a free `decode_ok` Boolean,
fixed caller/decoded integers, and a `load` action that copies the decoded values only when
`decode_ok` is true. The proof at `:325-340` is true by the action effect; it does not model
the source's decode-into-temporaries or the all-or-nothing map move in
`checkpoint_manager.cpp:524-610`.

### StreamingCacheManager

**S-01 (model bug/bounded limitation, medium): the old weighted eviction variant overstates
the source.** `evict_old` sets `free = If(weighted, total, free)` (`formal/streaming_cache.py:187-196`),
so a single weighted sequence frees the whole pool. The pre-`c37dbdd` source ranked explicitly
weighted sequences and freed those whole sequences; it did not set every block free. The
no-weight counterexample used by the check is the documented defect and is credible, but the
`weighted = true` branch does not correspond to the old code.

**S-02 (wording overclaim, medium): the queue accounting invariant uses ghost counters.**
`_inv_queue_accounting` (`:126-131`) proves `requests == pending + completed`, and
`_inv_sync_drains` (`:134-141`) proves `completed` increases by `prev_pending`. Source
`StreamingCacheManager` keeps only `pending_prefetch_`; it has no `requests` or `completed`
members (`streaming_cache_manager.cpp:55-71`, `:180-200`). These are model bookkeeping
identities, not source counters. README `:357` says they are "Proven" without distinguishing
the abstraction.

**S-03 (bounded limitation, low): fixed eviction is a count abstraction.**
`evict_fixed` frees `request + extra` with `extra >= 0` and the capacity guard
(`formal/streaming_cache.py:174-185`); the proof `_inv_evict_fulfills` (`:241-248`) is a direct
effect of that action. Source `evict_importance_weighted` ranks sequences and frees whole
sequences, then lets the allocator evict the remainder (`streaming_cache_manager.cpp:76-140`).
No sequence identity or importance ordering is modelled. The threshold proof
`10*free < total` (`:313`) is a faithful integer abstraction of
`free/total < 0.1` for integer counts, but the source uses `float`; exact boundary rounding is
listed as out of scope.

The no-weight historical trace (`formal/streaming_cache.py:438-460`) matches commit `c37dbdd`:
with no recorded weights the old path freed 0 while the allocator had blocks to free. The
fixed witness "3 freed for a 1-block request" is consistent with whole-sequence overshoot.

### CommErrorRecovery

**CR-01 (model bug/wording overclaim, medium): the historical delay check is hand
arithmetic.** The "clamp-before-jitter" row (`formal/comm_recovery.py:342-369`) sets fixed
values (500/400/2/6), defines `old_delay = old_clamped + old_jitter`, and asserts
`old_delay > ceiling`. There is no model of the old `get_retry_delay_ms` body; source history
is `include/cuda/comm/comm_error_recovery.h:106-130`. The SAT result is an arithmetic example,
not a replay of old code.

**CR-02 (bounded limitation, medium): the current delay model uses Real values and omits the
source's integer cast/overflow.** `_delay_checks` (`:297-340`) computes
`base * multiplier**(attempt-1)` and a Real `current_delay`; source `get_retry_delay_ms`
casts the product to `int` and clamps, then uses `std::pow`/`int` arithmetic
(`comm_error_recovery.h:106-130`). The model's "never exceeds max_delay" property is true in
Real arithmetic but does not model the narrowing/overflow boundary.

The circuit system (`:97-180`) is a credible abstraction of `record_success`,
`record_failure`, `reset_circuit_breaker`, and `is_circuit_open` (`comm_error_recovery.h:80-104`;
`.cpp:167-190,209-227`): threshold 5, 60 s window, expiry reset. The classifier/`should_retry`
mapping (`:378-460`) matches `comm_error_recovery.cpp:236-313,381-386` for the enumerated
categories and severities.

### INT8 quantization

**I-01 (wording overclaim, medium): the "proof" rows are properties of the hand-written
formulas, not the CUDA kernels.** `quantized code is clamped` (`formal/int8_quant.py:120-129`)
is `code = clamp_code(round_half_even(ratio))` followed by `code < QMIN || code > QMAX`, UNSAT
by the definition of `clamp_code` (`:65-79`). The in-range, saturation, zero, tie, dequant, and
zero-point rows are the same kind of arithmetic formula checks. Source
`src/cuda/quantize/int8_kernels.cu:17-68` is not executed or transition-modelled. README
`:545-570` partially discloses this ("a model rather than a proof about the compiled float
kernel"); any citation of these rows as kernel proofs is an overclaim.

**I-02 (model bug, medium): the historical asymmetric check is a fixed literal example.**
The row at `formal/int8_quant.py:210-245` sets `scale=1/254`, `zero_point=1/2`, derives
`code=-127`, and compares `fixed_dequant` with `old_dequant`. It does not model the old kernel
or its input; source comment/history is `int8_kernels.cu:47-68`. The SAT result is a hand
example, not an old-code replay.

**I-03 (bounded limitation, low): exact Real versus float.** `round_half_even`
(`formal/int8_quant.py:53-66`) is exact arithmetic; `__float2int_rn` is float rounding with
overflow/NaN tie behavior. The model assumes `scale > 0` and does not model zero/negative
scale, float last-bit ties, or `__float2int_rn` overflow. README states these limits.

The arithmetic properties themselves — clamp bounds, saturation, tie-to-even, half-scale
dequant error on the in-range domain — are correct for the formulas encoded.

### FFT plan mapping and FP8 activation

**F-01 (model bug/wording overclaim, high): the type-mapping proof is a tautology.**
`fft_checks` defines
`mapped = If(t == 0, 0, If(t == 1, 1, If(t == 2, 2, If(t == 3, 3, -1))))` and proves
`t in [0,3] && mapped != t` is UNSAT (`formal/fft_activation.py:66-79`). The source maps
`TransformType` enumerators to `CUFFT_R2C/D2Z/C2R/C2C` (`include/cuda/fft/fft_types.h:45`) in
the switches at `src/cuda/fft/fft.cu:65-139`; the model replaces that mapping with the identity
and cannot detect a wrong or missing switch case. The historical `38f1a67` row
(`formal/fft_activation.py:121-133`) is just `precision == 1` twice and `0 == 0`; it does not
model `make_fft_plan<T>` (`fft.cu:249-270`) or the old float-plan behavior.

**F-02 (model bug/wording overclaim, high): the 1D validation and rank/batch proofs are
arithmetic only.** The "1D plan rejects zero" row conjoins `n == 0` and `n > 0`
(`formal/fft_activation.py:80-90`); the rank/batch rows assert positive shape and
`product_expr <= 0` (`:106-120`). Neither models `create_plan_1d/2d/3d` or the constructor
publication of `size_` (`src/cuda/fft/fft.cu:20-140`). The historical `3e57b32` row
(`formal/fft_activation.py:134-149`) only asserts `t in [2,3]`; it has no rank, no old switch,
and no exception, so it cannot correspond to the cited rejection behavior.

**F-03 (model bug/wording overclaim, high): activation launch/alpha proofs are
tautologies.** `empty activation makes no launch` defines
`launches = If(n > 0, 1, 0)` and then asserts the complement (`formal/fft_activation.py:153-166`).
The historical empty-grid row is `n == 0 && grid == 0` (`:179-194`), and the alpha row is
`alpha == -0.25 && alpha != -0.25` (`:195-205`). Source `fp8_activation.cu:55-110` is not
executed or transition-modelled. These rows cannot be used as evidence for the
`empty_launch` branch, kernel launch count, or alpha forwarding.

**F-04 (bounded limitation, medium): the 3D size-overflow finding uses unbounded Int.**
The row (`formal/fft_activation.py:91-105`) sets `nx=ny=nz=INT_MAX` and asserts
`product > 2^63-1` with a mathematical integer product. Source `size_ = nx * ny * nz` is a
`size_t` multiplication (`fft.cu:31-44`); the model does not model the 64-bit wrap. The
observation "the mathematical product exceeds the range" is valid, but the exact C++
overflow value is not. The grid-coverage row (`:167-178`) is a correct arithmetic consequence
of `grid_for` and `kBlockSize=256` (`fp8_activation.cu:55-66`), not a source-execution proof.

## Rows that cannot be used as proofs

The following rows are explicitly **not usable as source proofs** without a rewrite:

- `retry`: `no reachable running state has no enabled loop step` — vacuous query (R-01).
- `retry`: the two historical/gate rows at `formal/retry.py:700-727` — arithmetic literals.
- `checkpoint`: `every accepted field range is inside the blob`,
  `a length prefix must equal the real payload size`, `a truncated tensor record cannot
  decode`, `present checksums must match`, `manifest line count`, and the empty-payload
  witness — raw contradictions or definitions (C-01/C-02).
- `checkpoint`: the three historical rows (`35abd24`, `35555f0`, `91a4c76`) — literal examples,
  not old-code models.
- `fft/plan`: all four type-mapping proof, 1D rejects zero, rank/batch consistency, historical
  `38f1a67`, and historical `3e57b32` rows — tautologies or partial arithmetic (F-01/F-02).
- `quantize/activation`: empty-launch proof, historical empty-grid, and leaky-alpha proof —
  definitions/raw contradictions (F-03).
- `streaming_cache`: the queue accounting/sync rows are model-ghost identities, not source
  counters (S-02); use them only for the abstract queue.
- `comm_recovery`: the historical clamp-before-jitter row is an arithmetic example, not an old
  code replay (CR-01).
- `int8_quant`: the historical asymmetric row is a hand example; the other rows are
  formula-level, not compiled-kernel proofs (I-01/I-02).

Rows not listed above are credible within the limitations stated in the corresponding
section and in README limits.

## Trust ranking

| Rank | Area                                                                               | Trust                       | Why                                                                                                                            |
| ---- | ---------------------------------------------------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| 1    | `timeout_ctx` single-operation and capacity systems                                | high within one op          | `remaining`, expiry, notification, id/count accounting match `timeout.cpp:24-209`; negative/cancelled cases are omitted        |
| 2    | `ownership` fixed Buffer/unique_ptr lifecycle                                      | high within 3 blocks        | ordering and ownership transitions match `buffer-inl.h:56-134`, `unique_ptr.h:24-92`; empty release/count0/reset cases omitted |
| 3    | `comm_recovery` circuit and classifier                                             | high within fixed constants | threshold/window/reset match `comm_error_recovery.h:80-104`, `.cpp:167-227`; classification matches `.cpp:236-313`             |
| 4    | `retry` attempt-bound and delay formulas                                           | medium-high                 | bound/delay actions match `retry.hpp:244-321`; liveness row is invalid and historical rows are arithmetic                      |
| 5    | `streaming_cache` queue/threshold/fixed eviction                                   | medium                      | count abstraction; source values match `streaming_cache_manager.cpp:55-200`; old weighted branch and ghost counters limit it   |
| 6    | `int8_quant` arithmetic properties                                                 | medium                      | formulas are correct for exact Real rounding; no kernel execution and no float ties                                            |
| 7    | `checkpoint` load-system action                                                    | low                         | action-level transaction is model-defined; decoder/checksum proof rows are tautological                                        |
| 8    | `checkpoint` proof/history rows, `fft_activation` proofs/history, `retry` liveness | **not usable as proofs**    | raw contradictions/definitions or vacuous queries                                                                              |

## Priority fixes

1. **P0 — retry liveness:** replace `_no_stuck_running_state` with a query over the actual
   action guards (`Or(guard of each action)`) or delete the row; add a mutant that removes the
   loop actions and requires SAT.
2. **P0 — checkpoint:** rewrite the bounds/decoder rows as a symbolic decoder path (read each
   length, check `in_bounds`, consume bytes) and model the checksum branch; otherwise relabel
   them as arithmetic checks and remove the "Proven" claims.
3. **P0 — FFT/activation:** implement the actual enum-to-`cufftType` mapping and a launch-count
   transition; model the `empty_launch` branch and alpha pass-through as actions; otherwise
   relabel the current rows as model-level arithmetic and remove them from the proof count.
4. **P1 — streaming cache:** make the old weighted branch free only the weighted sequences
   (or label it a no-weight-only replay); mark queue `requests/completed` as ghost counters.
5. **P1 — comm/int8 history:** replace hand arithmetic histories with old-body models or
   relabel them as arithmetic observations.
6. **P2 — timeout/ownership:** state the negative-timeout guard, cancellation omission, empty
   release, count-0 constructor, and arbitrary-pointer reset as explicit limitations; consider
   adding transitions for the legal no-op cases.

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
rumdl check tools/formal/AUDIT_2.md
```

Observed: `ruff` all checks passed; `38 files already formatted`; `ty` all checks passed;
`rumdl` no issues.

Retry liveness probe:

```bash
cd /workspace/nova/tools/formal
PYTHONPATH=. .venv/bin/python - <<'PY'
from formal import retry
from formal.bmc import symbolic_path, reachable

def status(system):
    path = symbolic_path(system, retry.PROOF_DEPTH, require_enabled=False)
    return retry.run_check(path, component="audit", name="stuck",
                           kind="reachability", expected="unsat",
                           query=reachable(path, retry._no_stuck_running_state)).verdict.status

print("original:", status(retry.build_bound_system("fixed")))
s = retry.build_bound_system("fixed")
s._actions = [a for a in s.actions if not a.name.startswith("attempt") and a.name != "circuit_reject"]
print("loop actions removed:", status(s))
PY
```

Observed: both print `unsat`, proving the liveness query does not depend on the loop actions.

## Appendix A: check counts

| Component             | Total | Proofs | Counterexamples | Witnesses | Sanity |
| --------------------- | ----- | ------ | --------------- | --------- | ------ |
| `error/retry`         | 18    | 11     | 2               | 3         | 1      |
| `error/timeout`       | 26    | 16     | 2               | 5         | 2      |
| `memory/buffer`       | 15    | 8      | 1               | 3         | 3      |
| `memory/unique`       | 12    | 7      | 0               | 3         | 2      |
| `checkpoint`          | 12    | 6      | 3               | 3         | 0      |
| `memory/stream`       | 11    | 6      | 1               | 3         | 1      |
| `comm/recovery`       | 12    | 9      | 1               | 2         | 0      |
| `quantize/int8`       | 9     | 7      | 1               | 1         | 0      |
| `fft/plan`            | 8     | 5      | 3               | 0         | 0      |
| `quantize/activation` | 4     | 3      | 1               | 0         | 0      |

Counts were parsed from the `verify.py` table by component and kind; `error/retry` includes
the separate reachability row (grouped with witnesses in the table above).

## Appendix B: limits of this audit

- The C++ tree was not built or run, and no GPU/ctest was run. Source evidence is static
  reading; the models' arithmetic is checked by Z3 only.
- The audit covers the eight requested models; other modules are outside this batch.
- The row classifications above are about whether the model supports the named property, not
  about whether the underlying C++ has a defect. Historical rows are treated as historical
  only when the model actually includes the old transition/body.
- Line numbers are those at `9335c06`; future source/model moves require re-checking them.
