# Nova implicit-invariant bounded model checking

This directory is a self-contained Z3 project that extracts implicit state-machine
invariants from three real Nova runtime components, models each component as a
bounded transition system, and asks Z3 whether any execution up to a fixed depth
violates the property.

`unsat` means "no violation in any execution of at most N steps **of the
abstraction described below**". It is a bounded proof, not a proof about the
compiled binary or about unbounded executions. `sat` returns a concrete abstract
execution; known historical defects are replayed against the fixed model to show
that the guard actually changes the outcome. Every number in this README was
produced by the commands recorded here.

## Toolchain and commands

Requirements: `uv` (tested with 0.13.14). The Python interpreter is managed by
`uv` (`requires-python = ">=3.12"`, environment created with CPython 3.15.2);
`z3-solver 5.5.0`, `ruff 0.17.7` and `ty 1.4.0` are locked in `uv.lock`.

```bash
cd tools/formal
uv sync
uv run ruff format
uv run ruff check
uv run ty check
uv run python verify.py
```

`verify.py` prints the result table, counterexample traces, witness evidence and
a summary. It exits 0 only when every intended bounded proof is UNSAT, every
known counterexample/witness is SAT, and every deliberately broken sanity model
is reported SAT. The last recorded run (2026-12-12, Linux x86_64):

```text
36/36 bounded proofs passed
7/7  known counterexamples reproduced
12/12 reachability/witness checks passed
5/5  sanity mutants reported SAT
60/60 total checks, Result: PASS, exit 0
```

## Models and source mapping

All three components are real, in-tree code. Line numbers refer to the checkout
used for this prototype; re-check them if the sources move.

### 1. `nova::preemption::ShutdownCoordinator::extend_timeout`

| Source                                                 | What it says                                                                                                           |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/preemption/preemption_handler.h:104-112` | Contract: a non-positive extension is refused (returns false, changes nothing).                                        |
| `src/cuda/preemption/preemption_handler.cpp:531-552`   | Fixed body: `count() <= 0` returns false; otherwise `timeout_remaining += count()`, return true.                       |
| `src/cuda/preemption/preemption_handler.cpp:518-529`   | `get_remaining_timeout()`: configured budget while idle, `max(stored_budget - whole_seconds_elapsed, 0)` while active. |
| `src/cuda/preemption/preemption_handler.cpp:372-395`   | `request_shutdown()` early-returns while a round is in progress, otherwise resets the budget/start time.               |
| `src/cuda/preemption/preemption_handler.cpp:346-370`   | `shutdown()` refuses to reset while a round is mid-flight.                                                             |
| commit `2032309`                                       | Pre-fix body: unconditional sum, unconditional `return true`; message records 14 s remaining being cut to 1 s.         |

Abstract state: configured budget, stored `timeout_remaining`, elapsed whole
seconds, `shutdown_in_progress`, `ShutdownPhase`, and ghost fields recording the
previous state and the last action. The shutdown worker (begin -> checkpoint ->
finalize) is one atomic `worker_step` action that advances the phase; time
advances in whole seconds, matching the `duration_cast<std::chrono::seconds>`
truncation in `get_remaining_timeout()`.

Proven within 8 steps (see the table for the exact query names):

- a non-positive `extend_timeout` returns false and leaves budget, elapsed time
  and observable remaining time unchanged;
- a positive extension while a round is active adds exactly `dt` to the stored
  budget and changes remaining time by `max(previous_raw + dt, 0)`;
- no state change other than initialize/effective request/extend touches the
  stored budget; `tick`, `worker_step`, ignored `request_shutdown` and both
  `shutdown()` outcomes leave it alone;
- budget, config and observable remaining time are non-negative;
- elapsed time can only decrease remaining time;
- an effective `request_shutdown` resets budget to config and elapsed to zero;
- a `request_shutdown` or `shutdown()` issued during a live round is a no-op;
- the phase stays within the declared `ShutdownPhase` range, and no reachable
  active round before `Complete` has the worker step disabled (reachability
  query, UNSAT); a requested round reaches `Complete` (witness, SAT).

Known pre-fix counterexample reproduced by a concrete 5-step run:

| step | action                | stored budget | elapsed | remaining | return   |
| ---- | --------------------- | ------------- | ------- | --------- | -------- |
| 1    | `initialize(cfg=5)`   | 5 s           | 0 s     | 5 s       | -        |
| 2    | `request_shutdown`    | 5 s           | 0 s     | 5 s       | -        |
| 3    | `extend_timeout(+10)` | 15 s          | 0 s     | 15 s      | true     |
| 4    | `tick(1)`             | 15 s          | 1 s     | 14 s      | -        |
| 5    | `extend_timeout(-13)` | **2 s**       | 1 s     | **1 s**   | **true** |

That is the commit-2032309 scenario: `extend_timeout(1s - 14s)` was applied and
`get_remaining_timeout()` dropped 14 -> 1. Note that the *stored* budget went
15 -> 2; the "14 s -> 1 s" figure is the observable remaining time. The fixed
replay of the same five actions returns `false`, keeps the stored budget at 15 s
and remaining at 14 s. The pre-fix model is also fed the same negative-extension
proof query and returns SAT, which is the harness sanity check.

### 2. `nova::error::retry_executor` backoff and attempt bounds

| Source                                 | What it says                                                                                                                                                |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/error/retry.hpp:281-321` | `while (attempts_ < max_attempts)`; breaker check before `++attempts_`; sleep only when `attempts_ < max_attempts`; loop exit throws.                       |
| `include/cuda/error/retry.hpp:244-263` | `calculate_backoff`: 1-indexed attempts (throws below 1), `min(base * multiplier^(attempt-1), max_delay)`, `int` truncation, rejects `max_delay > INT_MAX`. |
| `include/cuda/error/retry.hpp:274-279` | `full_jitter`: uniform value in `[0, delay]`.                                                                                                               |
| `include/cuda/error/retry.hpp:53-68`   | Defaults: base 100 ms, multiplier 2.0, cap 30 000 ms, max attempts 5, jitter enabled.                                                                       |
| `src/cuda/error/retry.cpp:88-103`      | Executor wiring; `calculate_delay` forwards to `calculate_backoff`.                                                                                         |

Two systems are used, because a symbolic `max_attempts` and a symbolic backoff
exponent cannot both stay in quantifier-free arithmetic:

- **attempt-bound model** keeps `max_attempts` symbolic (`>= 0`) and checks:
  `attempts <= max_attempts` at every reachable state; a running loop always has
  `attempts < max_attempts` (so it cannot be observed running at the cap); each
  attempt increments the count by exactly one; an open circuit does not count an
  attempt; `execute()` resets the count and `max_attempts == 0` exits
  immediately; the ranking measure `max_attempts - attempts` strictly decreases
  on every retry; no running state has zero enabled loop steps (reachability,
  UNSAT). A five-failure run ends with `attempts == 5`, phase `EXHAUSTED`
  (witness: 6 steps, no sixth attempt).
- **delay model** fixes `max_attempts = 5` (the default) and keeps `base >= 0`,
  `multiplier >= 1`, `0 <= max_delay <= INT_MAX` symbolic. It proves the
  computed backoff is non-decreasing between failures, is at most `max_delay`,
  and that the actual sleep stays in `[0, delay]` when jitter is enabled and
  equals `delay` when it is disabled, hence never exceeds `max_delay`.

Observed default delay sequence for an all-failure execution (witness, SAT):

```text
attempt 1 fails -> computed delay 100 ms, sleep 100 ms
attempt 2 fails -> computed delay 200 ms, sleep 200 ms
attempt 3 fails -> computed delay 400 ms, sleep 400 ms
attempt 4 fails -> computed delay 800 ms, sleep 800 ms
attempt 5 fails -> attempts == 5, phase EXHAUSTED, throws
```

Two non-monotonicity results are recorded, neither is a product defect:

- **jitter (intended):** with `jitter_enabled = true`, the actual sleeps are not
  monotone. Reproduced counterexample: two consecutive failures with computed
  delays 2 ms each, sleeps 1 ms then 0 ms (SAT). `full_jitter` is documented as
  a uniform draw from `[0, delay]`; the monotone property is only claimed for
  the pre-jitter computed delay.
- **historical `calculate_backoff(0)`:** the pre-fix formula with default
  base=100 ms and multiplier=2 returns 50 ms for attempt 0, less than the base
  delay; reproduced SAT. The fixed function rejects `attempt < 1` with
  `std::invalid_argument`; its guard query is UNSAT.

### 3. `nova::error::timeout_context` / `timeout_manager`

| Source                                               | What it says                                                                                                                   |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `src/cuda/error/timeout_context.cpp:5-24`            | Child allowance is parent remaining time when timeout is zero or longer; pre-fix consulted the parent only for a zero timeout. |
| `src/cuda/error/timeout_context.cpp:26-40`           | Destructor ends the operation; queries forward to the manager.                                                                 |
| `include/cuda/error/timeout_context.hpp:35-37,76-83` | Effective deadline is `min(parent_deadline, start+timeout)`; remaining is clamped at zero.                                     |
| `src/cuda/error/timeout.cpp:24-45`                   | `start_operation`: refuse at `max_concurrent_`, return 0 without insert; ids from `next_id_++` starting at 1.                  |
| `src/cuda/error/timeout.cpp:79-104`                  | `end_operation` erases; `get_remaining` clamps on `now >= deadline`; `is_expired` is strict (`now > deadline`).                |
| `src/cuda/error/timeout.cpp:152-155`                 | `active_count` is the operation map size.                                                                                      |
| `src/cuda/error/timeout.cpp:181-209`                 | Watchdog collects expired, un-notified, un-cancelled operations, marks `notified`, then calls back.                            |

The timeout module contains three small systems:

- **one operation** (millisecond clock, fixed deadline, notified flag):
  remaining time never increases as the clock advances; expiry is monotone while
  tracked; expired implies remaining == 0; start sets the deadline and reports
  exactly the requested timeout; the watchdog only reports expired operations;
  the report counter is at most one. A witness reproduces the documented
  boundary: at `now == deadline`, `remaining() == 0` but `is_expired() == false`
  (`>=` versus `>`).
- **capacity accounting** (symbolic `max_concurrent >= 0`): `active_count` is
  non-negative and never exceeds the cap; `count == accepted_starts - tracked_ends`;
  id stays positive and an accepted start returns the previous id; a refused
  start changes neither count nor id (and only happens at the cap); ending an
  unknown id is a no-op; balanced start/end pairs leave count zero (reachability
  query UNSAT). Witnesses: three start/end pairs -> count 0; with a cap of 1,
  the second start returns 0 and the count returns to 0 after the matched ends.
- **parent/child propagation**: after the fix, child remaining time never
  exceeds parent remaining time while both are tracked; a zero-timeout child
  inherits exactly the parent's remaining time; both remaining times only
  decrease; an expired parent forces the child to zero. The pre-fix model
  produces the documented counterexample:

```text
parent_start(50ms), child_start(5000ms), tick(1ms):
  parent remaining 49 ms, child remaining 4999 ms   (SAT, pre-fix)
after another tick(50ms), now = 51ms:
  parent remaining 0 ms, child remaining 4949 ms
fixed replay:
  child deadline 50 ms; at t=1ms both remain 49 ms; at t=51ms both are 0 ms
```

## How the queries work

`formal/bmc.py` is a small bounded-model-checking core. A `TransitionSystem` is
a fixed set of typed variables plus actions with guards and effects.
`symbolic_path(system, depth)` creates states `s0..sN` with a fresh action
selector and fresh action parameters per step, constrains each step to an
enabled action (unless `require_enabled=False`, used only for deadlock search so
a stuck state can be padded to the end), and builds the transition relation.

- A **proof** query asserts `preconditions AND steps AND NOT(invariant)` where the
  invariant is checked at every step. `unsat` = no reachable violation within
  the bound. This is how all "proof" rows are produced.
- A **reachability** query asserts `preconditions AND steps AND predicate` at
  some step. `unsat` proves the predicate unreachable (deadlock/stuck checks,
  balanced-count checks); `sat` yields a trace.
- A **concrete run** fixes the action and parameters of every step, asserts every
  guard, and pins the final state. It produces the counterexample and witness
  traces above.
- A **sanity** check runs the *same proof query* against a deliberately broken
  model and requires SAT. There are five: pre-fix preemption, off-by-one
  preemption, off-by-one retry bound, refusal-incrementing accounting, pre-fix
  parent propagation. If any of these came back UNSAT, `verify.py` would report a
  harness failure rather than a proof.

Bounds: preemption 8 steps, retry bound and delay 10 steps, timeout 10 steps.
The integer domains themselves are unbounded; only the number of steps is
bounded.

## Results

Summary from `uv run python verify.py`:

| category                               | passed | result            |
| -------------------------------------- | ------ | ----------------- |
| bounded safety proofs (UNSAT expected) | 36/36  | all unsat         |
| known counterexamples (SAT expected)   | 7/7    | all sat           |
| reachability / witness checks          | 12/12  | expected verdicts |
| sanity mutants (SAT expected)          | 5/5    | all sat           |
| total                                  | 60/60  | exit 0            |

Known counterexamples and their actual numbers:

| component  | counterexample                    | actual output                                                                  |
| ---------- | --------------------------------- | ------------------------------------------------------------------------------ |
| preemption | pre-fix negative extension        | stored budget 15 s -> 2 s, remaining 14 s -> 1 s, `extend(-13s)` returned true |
| preemption | pre-fix direct stored-budget case | stored budget 14 s -> 1 s, remaining 14 s -> 1 s, `extend(-13s)` returned true |
| preemption | fixed replay of the same call     | stored budget 15 s -> 15 s, remaining 14 s -> 14 s, returned false             |
| retry      | jittered sleeps are not monotone  | consecutive computed delays 2 ms, sleeps 1 ms then 0 ms (intended full jitter) |
| retry      | historical `calculate_backoff(0)` | attempt 0, base 100 ms, multiplier 2 -> 50 ms, below the base delay            |
| timeout    | pre-fix parent/child propagation  | t=1 ms: child 4999 ms vs parent 49 ms; t=51 ms: child 4949 ms vs parent 0 ms   |
| timeout    | fixed replay                      | child deadline capped at 50 ms; t=1 ms both 49 ms; t=51 ms both 0 ms           |

Full result table (the same rows printed by `verify.py`):

| component  | check                                                       | kind           | expected | actual | result |
| ---------- | ----------------------------------------------------------- | -------------- | -------- | ------ | ------ |
| preemption | non-positive extension is refused and changes nothing       | proof          | unsat    | unsat  | PASS   |
| preemption | positive extension while active adds exactly dt             | proof          | unsat    | unsat  | PASS   |
| preemption | only a reset or extend_timeout changes the budget           | proof          | unsat    | unsat  | PASS   |
| preemption | budget and remaining time are non-negative                  | proof          | unsat    | unsat  | PASS   |
| preemption | elapsed time only decreases remaining time                  | proof          | unsat    | unsat  | PASS   |
| preemption | effective request_shutdown resets budget to config          | proof          | unsat    | unsat  | PASS   |
| preemption | request_shutdown during a round is ignored                  | proof          | unsat    | unsat  | PASS   |
| preemption | shutdown() during a live round does not reset state         | proof          | unsat    | unsat  | PASS   |
| preemption | phase stays in the declared ShutdownPhase range             | proof          | unsat    | unsat  | PASS   |
| preemption | no active round is stuck before Complete                    | reachability   | unsat    | unsat  | PASS   |
| preemption | a requested shutdown reaches Complete                       | witness        | sat      | sat    | PASS   |
| preemption | pre-fix: extend_timeout(1s - 14s) shrinks 14s to 1s         | counterexample | sat      | sat    | PASS   |
| preemption | fixed replay: the same call is refused and leaves 14s       | counterexample | sat      | sat    | PASS   |
| preemption | pre-fix: stored budget 14s shrinks to 1s                    | counterexample | sat      | sat    | PASS   |
| preemption | sanity: pre-fix model violates the refusal property         | sanity         | sat      | sat    | PASS   |
| preemption | sanity: off-by-one model violates exact extension           | sanity         | sat      | sat    | PASS   |
| retry      | attempts never exceed max_attempts                          | proof          | unsat    | unsat  | PASS   |
| retry      | the loop cannot still be running at the cap                 | proof          | unsat    | unsat  | PASS   |
| retry      | each executed attempt increments the count by one           | proof          | unsat    | unsat  | PASS   |
| retry      | an open circuit does not count as an attempt                | proof          | unsat    | unsat  | PASS   |
| retry      | execute() resets the attempt count (zero cap exits at once) | proof          | unsat    | unsat  | PASS   |
| retry      | a retry loop positive distance to the cap shrinks           | proof          | unsat    | unsat  | PASS   |
| retry      | no reachable running state has no enabled loop step         | reachability   | unsat    | unsat  | PASS   |
| retry      | all-failure run stops after max_attempts                    | witness        | sat      | sat    | PASS   |
| retry      | max_attempts == 0 throws without an attempt                 | witness        | sat      | sat    | PASS   |
| retry      | computed backoff is non-decreasing between failures         | proof          | unsat    | unsat  | PASS   |
| retry      | computed backoff respects max_delay                         | proof          | unsat    | unsat  | PASS   |
| retry      | sleep stays within the jittered delay                       | proof          | unsat    | unsat  | PASS   |
| retry      | sleep never exceeds max_delay                               | proof          | unsat    | unsat  | PASS   |
| retry      | default config sleeps 100/200/400/800 ms                    | witness        | sat      | sat    | PASS   |
| retry      | known limitation: jittered sleeps are not monotone          | counterexample | sat      | sat    | PASS   |
| retry      | known historical bug: calculate_backoff(0) returned 50 ms   | counterexample | sat      | sat    | PASS   |
| retry      | fixed calculate_backoff rejects attempt < 1                 | proof          | unsat    | unsat  | PASS   |
| retry      | sanity: off-by-one loop exceeds max_attempts                | sanity         | sat      | sat    | PASS   |
| timeout    | remaining time never increases as the clock advances        | proof          | unsat    | unsat  | PASS   |
| timeout    | expired is monotone while the operation stays tracked       | proof          | unsat    | unsat  | PASS   |
| timeout    | an expired operation reports zero remaining                 | proof          | unsat    | unsat  | PASS   |
| timeout    | start sets deadline and reports the requested timeout       | proof          | unsat    | unsat  | PASS   |
| timeout    | the watchdog reports an operation at most once              | proof          | unsat    | unsat  | PASS   |
| timeout    | the watchdog reports only expired operations                | proof          | unsat    | unsat  | PASS   |
| timeout    | documented boundary: remaining 0 but not expired            | witness        | sat      | sat    | PASS   |
| timeout    | a watchdog pass reports the expired operation once          | witness        | sat      | sat    | PASS   |
| timeout    | active count is non-negative and at most max_concurrent     | proof          | unsat    | unsat  | PASS   |
| timeout    | count equals accepted starts minus tracked ends             | proof          | unsat    | unsat  | PASS   |
| timeout    | next_id stays positive and is returned on acceptance        | proof          | unsat    | unsat  | PASS   |
| timeout    | a refused start leaves count and id untouched               | proof          | unsat    | unsat  | PASS   |
| timeout    | an accepted start increments count and returns the old id   | proof          | unsat    | unsat  | PASS   |
| timeout    | ending an unknown id is a no-op                             | proof          | unsat    | unsat  | PASS   |
| timeout    | balanced start/end pairs return the count to zero           | reachability   | unsat    | unsat  | PASS   |
| timeout    | three start/end pairs leave active_count() == 0             | witness        | sat      | sat    | PASS   |
| timeout    | refusal at the cap does not grow the active count           | witness        | sat      | sat    | PASS   |
| timeout    | child remaining time never exceeds parent remaining time    | proof          | unsat    | unsat  | PASS   |
| timeout    | a zero child timeout inherits the parent's remaining time   | proof          | unsat    | unsat  | PASS   |
| timeout    | parent and child remaining times only decrease              | proof          | unsat    | unsat  | PASS   |
| timeout    | an expired parent forces the child to expire too            | proof          | unsat    | unsat  | PASS   |
| timeout    | pre-fix: child(5000ms) outlives parent(50ms)                | counterexample | sat      | sat    | PASS   |
| timeout    | fixed replay: child is capped at the parent's 50ms          | counterexample | sat      | sat    | PASS   |
| timeout    | fixed: zero-timeout child inherits 49ms from a 50ms parent  | witness        | sat      | sat    | PASS   |
| timeout    | sanity: refusal-incrementing model breaks the count bound   | sanity         | sat      | sat    | PASS   |
| timeout    | sanity: pre-fix model breaks parent propagation             | sanity         | sat      | sat    | PASS   |

## Limitations

These are bounded, hand-written models of specific code paths, not a proof of
the runtime. Read every proof as "within the bound and the abstraction below".

- **Bounded, not inductive.** No induction or ranking certificate is checked by
  a proof assistant; `depth` bounds the number of transitions, not integer
  values. Most properties here are one-step ghost invariants that are preserved
  independently of history, but they are still only checked along paths of
  length 8-10.
- **Model/source drift.** The models were transcribed by hand from the cited
  lines. A future C++ change can invalidate them silently; this harness does not
  read or compile the C++.
- **Concurrency is abstracted away.** Mutexes, atomics, condition variables,
  callback registration and thread scheduling are treated as atomic or omitted.
  In particular the preemption worker is assumed to get scheduled (the
  reachability check proves the abstract worker step is always enabled, not that
  a real thread runs), the retry delay is not a real sleep, and no data race is
  modelled.
- **Time is discrete.** Preemption time advances in whole seconds
  (`duration_cast<std::chrono::seconds>` semantics); timeout time advances in
  whole milliseconds. Sub-unit clock behavior and real `steady_clock` readings
  are not modelled.
- **Preemption scope.** Checkpoint callback success/failure, the stage
  callbacks, signal delivery and singleton construction are out of scope. The
  model covers budget/phase/flag bookkeeping only. `initialize()` is modelled
  with a non-negative configured shutdown budget; the C++ type permits a
  negative `ShutdownConfig::shutdown_timeout`, which the model treats as
  invalid input rather than exploring.
- **Retry scope.** The circuit breaker is only a nondeterministic "reject"
  action; its `closed/open/half_open` state machine and failure counting are not
  modelled. Success/failure outcomes are nondeterministic. Jitter is an
  arbitrary integer in `[0, delay]`, not the `std::uniform_int_distribution`
  distribution. `multiplier >= 1`, `base >= 0`, `0 <= max_delay <= INT_MAX` and
  `max_attempts >= 0` are assumptions; the component does not validate all of
  them (a multiplier below 1 would make the computed delay decrease, and is
  outside the model). The delay monotonicity proof fixes `max_attempts = 5`;
  the formula itself has no dependence on the cap, but larger caps were not
  machine-checked.
- **Timeout scope.** The operation map is reduced to a count; individual ids and
  multi-operation interleavings are not modelled. Cancellation is not modelled,
  so the watchdog check assumes an un-cancelled operation. A refused parent
  (`start_operation` returned 0, so `get_remaining(0) == 0`) is not modelled;
  the parent/child model requires a tracked parent and enforces the C++ lifetime
  contract by only allowing a new parent slot after the child is gone.
  `update_timeout` / `timeout_guard::extend` can legitimately increase remaining
  time and are out of scope.
- **Deadlock checks are structural.** The timeout and accounting models contain
  no blocking transitions, so no liveness/deadlock query is claimed for them.
  The preemption stuck check proves guard coverage of the abstract worker; the
  retry loop checks prove the loop always has an enabled step and that the
  ranking measure decreases. None of this models lock acquisition, thread
  starvation or callback re-entrancy.
- **No GPU/ctest claims.** This prototype does not run the C++ tests, ctest or
  GPU benchmarks. The line numbers and semantics were verified by reading the
  sources and, for the historical counterexamples, by checking the commit
  message and the existing C++ regression tests
  (`tests/preemption/preemption_handler_test.cpp:456-477` documents the same
  5 s + 10 s mid-shutdown scenario).

## Files

| File                    | Purpose                                                                                                                                |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `pyproject.toml`        | uv project: `z3-solver` dependency, `ruff`/`ty` dev group, `target-version = "py312"`, `[tool.ty.environment] python-version = "3.12"` |
| `uv.lock`               | locked interpreter-facing dependency set                                                                                               |
| `verify.py`             | single entry point; result table, traces, summary, exit status                                                                         |
| `formal/bmc.py`         | bounded-model-checking core, query helpers, trace rendering                                                                            |
| `formal/preemption.py`  | `ShutdownCoordinator::extend_timeout` model and checks                                                                                 |
| `formal/retry.py`       | `retry_executor` attempt-bound and delay models                                                                                        |
| `formal/timeout_ctx.py` | `timeout_context` / `timeout_manager` models                                                                                           |
| `README.md`             | this document                                                                                                                          |

To re-generate the result table after changing a model, run
`uv run python verify.py`; the table above was copied from its output. The
recorded run took about 3.8 s on the machine used for this prototype.
