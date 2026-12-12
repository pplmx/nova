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
64/64 bounded proofs passed
12/12 known counterexamples reproduced
17/17 reachability/witness checks passed
10/10 sanity mutants reported SAT
103/103 total checks, Result: PASS, exit 0
```

## Models and source mapping

All five components are real, in-tree code. Line numbers refer to the checkout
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

### 4. `cuda::memory::MemoryPool` bump/accounting invariants

| Source                                      | What it says                                                                                                                                                                   |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `include/cuda/memory/memory_pool.h:139-157` | `AllocationInfo` records the bytes handed out; `total_allocated_` / `total_available_` are the pool-wide counters.                                                             |
| `src/memory/memory_pool.cpp:95-120`         | `allocate_block` fails at `max_blocks`; a new block adds `block_size` to `total_available_`.                                                                                   |
| `src/memory/memory_pool.cpp:132-139`        | first-fit: `block.size - block.offset >= bytes`.                                                                                                                               |
| `src/memory/memory_pool.cpp:141-182`        | `allocate`: rejects 0 bytes and oversized requests, records `(block, stream, bytes)`, bumps `offset`, moves bytes from available to allocated.                                 |
| `src/memory/memory_pool.cpp:184-252`        | `deallocate`: null/unknown pointers return; releases `it->second.bytes`; clamps `total_allocated_`; rewinds `offset` to zero only when the block has no live allocations left. |
| commits `1c82384`, `095b7a4`                | old unconditional offset rewind made two live allocations share memory; old caller-size subtraction underflowed the counters.                                                  |
| `src/memory/memory_pool.cpp:254-300`        | `clear` / `release_noexcept` zero both counters and drop every block.                                                                                                          |

Abstract size: 2 blocks of 64 bytes, at most 3 live allocation slots, one shared
symbolic clock-free state machine. A pointer is represented by the slot that
owns it; a stale or unknown deallocation is the `miss` action. The model may
place a request in any block with room while C++ uses first-fit; that is a
superset of placements, so the safety proofs still apply, and the concrete
traces use a valid first-fit placement.

Proven within 5 steps: live bytes equal the sum of active allocations;
`total_allocated + total_available == blocks * block_size`; every active
allocation is inside an allocated block with a valid size/offset; block offsets
cover their live allocations; two live allocations never overlap; when the last
allocation is released the counters and every offset return to zero/full
capacity; `total_available` equals capacity minus live bytes plus holes, and is
at least the bump-tail free space; allocate/deallocate update exactly the
recorded byte count; deallocate ignores the caller-reported size; a stale or
unknown pointer changes nothing.

Actual results:

- all released: allocated 0, available 64, block count 1, offsets 0 (witness);
- double release of the same pointer: allocated 0, available 64 (witness);
- historical rewind bug: slots at offsets 32 and 32 are both live after
  `alloc(16) x3; free(first); alloc(16)` (counterexample, commit `1c82384`);
- historical caller-size bug: recorded 32 bytes, reported 40 -> `total_allocated`
  becomes **-8** (counterexample, commit `095b7a4`; C++ `size_t` wraps, the
  model uses an Int so the wrap appears as a negative value).

### 5. `cuda::memory::KVCacheAllocator` block counts and fragmentation

| Source                                             | What it says                                                                                                                                |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory/kv_cache_allocator.h:55-85`   | `KVCacheStats`; `total_blocks`, `allocated_blocks`, `free_blocks` are maintained, four other fields have no writer.                         |
| `include/cuda/memory/kv_cache_allocator.h:284-298` | construction: every block free, `free_blocks = total_blocks = num_blocks`.                                                                  |
| `include/cuda/memory/kv_cache_allocator.h:303-343` | `allocate`: ceiling division, `evict` if short, failure counter and `{}` if still short, else pop blocks and update counters/`used_memory`. |
| `include/cuda/memory/kv_cache_allocator.h:418-448` | `free`: `merge_prefix_blocks` only when prefix caching is enabled; otherwise decrement/increment and push the sequence's blocks.            |
| `include/cuda/memory/kv_cache_allocator.h:450-482` | `evict` frees the oldest sequence's blocks and updates counters.                                                                            |
| `include/cuda/memory/kv_cache_allocator.h:575-582` | `get_stats` computes `fragmentation_percent = 100 * free / total`.                                                                          |
| `include/cuda/memory/kv_cache_allocator.h:646-698` | `fork_prefix_blocks` increments `ref_count`; `merge_prefix_blocks` decrements it and erases the sequence entry.                             |
| `include/cuda/memory/kv_cache_allocator.h:770-814` | `analyze_fragmentation`: free count from `free_list_`, largest run of `!in_use` blocks in tokens, ratio/average fields.                     |
| commit `60b0e20`                                   | old `largest_free_block_size` was the constant block size, not the largest free run.                                                        |

Three abstract systems:

- **block-count allocator** (two sequence ids, 4 blocks, bound 6): proves
  `allocated + free == total_blocks`, counters stay in `[0, total]`, allocated
  blocks equal the sequences' held blocks, `used_memory == allocated *
  block_memory_size`, successful allocation/eviction/free move exactly the
  expected counts, a missing id is a no-op, and a refused oversized request
  changes no counts. Witnesses: a second free with prefix caching on is a
  no-op (allocated 0, free 4); an oversized request after evicting everything is
  refused (failures 1, allocated 0, free 4, conservation holds).
- **prefix reference counting** (source with one shared prefix block B and one
  private block C, one fork, bound 5): the corrected ref-count variant proves
  conservation, allocated == physically in-use blocks, every sequence reference
  points to an in-use block, and B is pushed to the free list at most once. The
  current code variant violates the last two.
- **fragmentation scan** (symbolic 4-block layout, exactly 4 scan steps): proves
  the largest free run equals an independent longest-run specification, the free
  block count matches the layout, and ratio/average/zero-free fields agree.
  Witness layout `used/free/free/used` reports 32 tokens and 50% free; the old
  constant implementation reports 16 tokens (historical counterexample).

New counterexamples found while modelling (model-level; the C++ was not
executed because the GPUs are busy):

- **prefix-caching-off double free.** `enable_prefix_caching = false` makes
  `free()` skip `merge_prefix_blocks()` (`kv_cache_allocator.h:428-430`), so the
  `sequence_blocks_` entry survives. `allocate(seq0, 2); free(seq0);
  free(seq0)` yields `allocated_blocks = -2`, `free_blocks = 6 > total_blocks = 4`
  and a still-held `held = 2`; the bounds proof rejects the second free. No
  in-tree test frees the same sequence twice in this configuration.
- **free of a forked sequence frees the source's shared block.** With prefix
  caching on, `free(fork)` calls `merge_prefix_blocks()` first, which decrements
  `ref_count` from 2 to 1 and erases the fork entry; the subsequent loop tests
  the post-decrement value `ref_count > 1`, which is now false, and frees block B
  while the source sequence still holds it (`kv_cache_allocator.h:432-445`).
  Final trace: after `free_fork`, `in_use_b = false` while `src_b = true`; after
  `free_source`, `allocated_blocks = -1` and B has been pushed to the free list
  twice. Current tests call `merge_prefix_blocks()` directly but never
  `free()` a forked sequence.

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
  model and requires SAT. There are ten: pre-fix preemption, off-by-one
  preemption, off-by-one retry bound, refusal-incrementing accounting, pre-fix
  parent propagation, prefix-off double free, prefix reference-count ordering,
  old constant-value fragmentation, MemoryPool rewind and MemoryPool
  caller-size. If any of these came back UNSAT, `verify.py` would report a
  harness failure rather than a proof.

Bounds: preemption 8 steps; retry bound/delay and timeout 10 steps; MemoryPool
5 steps; KVCache block counts 6 steps, prefix refcounting 5 steps, fragmentation
scan exactly 4 steps for a 4-block layout. The integer domains themselves are
unbounded; only the number of steps is bounded.

## Results

Summary from `uv run python verify.py`:

| category                               | passed  | result            |
| -------------------------------------- | ------- | ----------------- |
| bounded safety proofs (UNSAT expected) | 64/64   | all unsat         |
| known counterexamples (SAT expected)   | 12/12   | all sat           |
| reachability / witness checks          | 17/17   | expected verdicts |
| sanity mutants (SAT expected)          | 10/10   | all sat           |
| total                                  | 103/103 | exit 0            |

Known counterexamples and their actual numbers:

| component      | counterexample                    | actual output                                                                                            |
| -------------- | --------------------------------- | -------------------------------------------------------------------------------------------------------- |
| preemption     | pre-fix negative extension        | stored budget 15 s -> 2 s, remaining 14 s -> 1 s, `extend(-13s)` returned true                           |
| preemption     | pre-fix direct stored-budget case | stored budget 14 s -> 1 s, remaining 14 s -> 1 s, `extend(-13s)` returned true                           |
| preemption     | fixed replay of the same call     | stored budget 15 s -> 15 s, remaining 14 s -> 14 s, returned false                                       |
| retry          | jittered sleeps are not monotone  | consecutive computed delays 2 ms, sleeps 1 ms then 0 ms (intended full jitter)                           |
| retry          | historical `calculate_backoff(0)` | attempt 0, base 100 ms, multiplier 2 -> 50 ms, below the base delay                                      |
| timeout        | pre-fix parent/child propagation  | t=1 ms: child 4999 ms vs parent 49 ms; t=51 ms: child 4949 ms vs parent 0 ms                             |
| timeout        | fixed replay                      | child deadline capped at 50 ms; t=1 ms both 49 ms; t=51 ms both 0 ms                                     |
| memory/pool    | historical rewind bug             | after alloc(16)x3, free(first), alloc(16): two live slots both have offset 32 (commit `1c82384`)         |
| memory/pool    | historical caller-size bug        | recorded 32 bytes, reported 40 -> `total_allocated = -8` (commit `095b7a4`)                              |
| memory/kvcache | prefix-off double free            | `allocated_blocks = -2`, `free_blocks = 6 > total_blocks = 4`, held = 2                                  |
| memory/kvcache | free of a forked sequence         | after `free_fork`: `in_use_b = false` while source still holds B; final `allocated = -1`, B pushed twice |
| memory/kvcache | old fragmentation scan            | layout used/free/free/used: correct largest free run 32 tokens, old reported 16 tokens                   |

Full result table (the same rows printed by `verify.py`):

| component      | check                                                                | kind           | expected | actual | result |
| -------------- | -------------------------------------------------------------------- | -------------- | -------- | ------ | ------ |
| preemption     | non-positive extension is refused and changes nothing                | proof          | unsat    | unsat  | PASS   |
| preemption     | positive extension while active adds exactly dt                      | proof          | unsat    | unsat  | PASS   |
| preemption     | only a reset or extend_timeout changes the budget                    | proof          | unsat    | unsat  | PASS   |
| preemption     | budget and remaining time are non-negative                           | proof          | unsat    | unsat  | PASS   |
| preemption     | elapsed time only decreases remaining time                           | proof          | unsat    | unsat  | PASS   |
| preemption     | effective request_shutdown resets budget to config                   | proof          | unsat    | unsat  | PASS   |
| preemption     | request_shutdown during a round is ignored                           | proof          | unsat    | unsat  | PASS   |
| preemption     | shutdown() during a live round does not reset state                  | proof          | unsat    | unsat  | PASS   |
| preemption     | phase stays in the declared ShutdownPhase range                      | proof          | unsat    | unsat  | PASS   |
| preemption     | no active round is stuck before Complete                             | reachability   | unsat    | unsat  | PASS   |
| preemption     | a requested shutdown reaches Complete                                | witness        | sat      | sat    | PASS   |
| preemption     | pre-fix: extend_timeout(1s - 14s) shrinks 14s to 1s                  | counterexample | sat      | sat    | PASS   |
| preemption     | fixed replay: the same call is refused and leaves 14s                | counterexample | sat      | sat    | PASS   |
| preemption     | pre-fix: stored budget 14s shrinks to 1s                             | counterexample | sat      | sat    | PASS   |
| preemption     | sanity: pre-fix model violates the refusal property                  | sanity         | sat      | sat    | PASS   |
| preemption     | sanity: off-by-one model violates exact extension                    | sanity         | sat      | sat    | PASS   |
| retry          | attempts never exceed max_attempts                                   | proof          | unsat    | unsat  | PASS   |
| retry          | the loop cannot still be running at the cap                          | proof          | unsat    | unsat  | PASS   |
| retry          | each executed attempt increments the count by one                    | proof          | unsat    | unsat  | PASS   |
| retry          | an open circuit does not count as an attempt                         | proof          | unsat    | unsat  | PASS   |
| retry          | execute() resets the attempt count (zero cap exits at once)          | proof          | unsat    | unsat  | PASS   |
| retry          | a retry loop positive distance to the cap shrinks                    | proof          | unsat    | unsat  | PASS   |
| retry          | no reachable running state has no enabled loop step                  | reachability   | unsat    | unsat  | PASS   |
| retry          | all-failure run stops after max_attempts                             | witness        | sat      | sat    | PASS   |
| retry          | max_attempts == 0 throws without an attempt                          | witness        | sat      | sat    | PASS   |
| retry          | computed backoff is non-decreasing between failures                  | proof          | unsat    | unsat  | PASS   |
| retry          | computed backoff respects max_delay                                  | proof          | unsat    | unsat  | PASS   |
| retry          | sleep stays within the jittered delay                                | proof          | unsat    | unsat  | PASS   |
| retry          | sleep never exceeds max_delay                                        | proof          | unsat    | unsat  | PASS   |
| retry          | default config sleeps 100/200/400/800 ms                             | witness        | sat      | sat    | PASS   |
| retry          | known limitation: jittered sleeps are not monotone                   | counterexample | sat      | sat    | PASS   |
| retry          | known historical bug: calculate_backoff(0) returned 50 ms            | counterexample | sat      | sat    | PASS   |
| retry          | fixed calculate_backoff rejects attempt < 1                          | proof          | unsat    | unsat  | PASS   |
| retry          | sanity: off-by-one loop exceeds max_attempts                         | sanity         | sat      | sat    | PASS   |
| timeout        | remaining time never increases as the clock advances                 | proof          | unsat    | unsat  | PASS   |
| timeout        | expired is monotone while the operation stays tracked                | proof          | unsat    | unsat  | PASS   |
| timeout        | an expired operation reports zero remaining                          | proof          | unsat    | unsat  | PASS   |
| timeout        | start sets deadline and reports the requested timeout                | proof          | unsat    | unsat  | PASS   |
| timeout        | the watchdog reports an operation at most once                       | proof          | unsat    | unsat  | PASS   |
| timeout        | the watchdog reports only expired operations                         | proof          | unsat    | unsat  | PASS   |
| timeout        | documented boundary: remaining 0 but not expired                     | witness        | sat      | sat    | PASS   |
| timeout        | a watchdog pass reports the expired operation once                   | witness        | sat      | sat    | PASS   |
| timeout        | active count is non-negative and at most max_concurrent              | proof          | unsat    | unsat  | PASS   |
| timeout        | count equals accepted starts minus tracked ends                      | proof          | unsat    | unsat  | PASS   |
| timeout        | next_id stays positive and is returned on acceptance                 | proof          | unsat    | unsat  | PASS   |
| timeout        | a refused start leaves count and id untouched                        | proof          | unsat    | unsat  | PASS   |
| timeout        | an accepted start increments count and returns the old id            | proof          | unsat    | unsat  | PASS   |
| timeout        | ending an unknown id is a no-op                                      | proof          | unsat    | unsat  | PASS   |
| timeout        | balanced start/end pairs return the count to zero                    | reachability   | unsat    | unsat  | PASS   |
| timeout        | three start/end pairs leave active_count() == 0                      | witness        | sat      | sat    | PASS   |
| timeout        | refusal at the cap does not grow the active count                    | witness        | sat      | sat    | PASS   |
| timeout        | child remaining time never exceeds parent remaining time             | proof          | unsat    | unsat  | PASS   |
| timeout        | a zero child timeout inherits the parent's remaining time            | proof          | unsat    | unsat  | PASS   |
| timeout        | parent and child remaining times only decrease                       | proof          | unsat    | unsat  | PASS   |
| timeout        | an expired parent forces the child to expire too                     | proof          | unsat    | unsat  | PASS   |
| timeout        | pre-fix: child(5000ms) outlives parent(50ms)                         | counterexample | sat      | sat    | PASS   |
| timeout        | fixed replay: child is capped at the parent's 50ms                   | counterexample | sat      | sat    | PASS   |
| timeout        | fixed: zero-timeout child inherits 49ms from a 50ms parent           | witness        | sat      | sat    | PASS   |
| timeout        | sanity: refusal-incrementing model breaks the count bound            | sanity         | sat      | sat    | PASS   |
| timeout        | sanity: pre-fix model breaks parent propagation                      | sanity         | sat      | sat    | PASS   |
| memory/pool    | allocated bytes equal the sum of live allocations                    | proof          | unsat    | unsat  | PASS   |
| memory/pool    | allocated + available equals the block capacity                      | proof          | unsat    | unsat  | PASS   |
| memory/pool    | allocation sizes, offsets and counters stay in range                 | proof          | unsat    | unsat  | PASS   |
| memory/pool    | every live allocation lies inside an allocated block                 | proof          | unsat    | unsat  | PASS   |
| memory/pool    | block offsets cover their live allocations                           | proof          | unsat    | unsat  | PASS   |
| memory/pool    | live allocations never overlap                                       | proof          | unsat    | unsat  | PASS   |
| memory/pool    | releasing everything returns the whole capacity                      | proof          | unsat    | unsat  | PASS   |
| memory/pool    | available space is capacity minus live bytes plus holes              | proof          | unsat    | unsat  | PASS   |
| memory/pool    | allocate moves exactly the requested bytes                           | proof          | unsat    | unsat  | PASS   |
| memory/pool    | deallocate releases the recorded size, not the reported one          | proof          | unsat    | unsat  | PASS   |
| memory/pool    | a stale or unknown pointer is a no-op                                | proof          | unsat    | unsat  | PASS   |
| memory/pool    | all released: allocated 0, full capacity available                   | witness        | sat      | sat    | PASS   |
| memory/pool    | double release of an unknown pointer is a no-op                      | witness        | sat      | sat    | PASS   |
| memory/pool    | historical rewind bug: two live allocations share a range            | counterexample | sat      | sat    | PASS   |
| memory/pool    | sanity: rewind model violates non-overlap                            | sanity         | sat      | sat    | PASS   |
| memory/pool    | historical caller-size bug: overstated release underflows accounting | counterexample | sat      | sat    | PASS   |
| memory/pool    | sanity: caller-size model breaks the allocation sum                  | sanity         | sat      | sat    | PASS   |
| memory/kvcache | allocated + free blocks equals total_blocks                          | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | block counters never leave [0, total_blocks]                         | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | allocated blocks equal the sequences' held blocks                    | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | used_memory is allocated_blocks * block_memory_size                  | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | request and failure counters stay non-negative                       | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | a successful allocate moves exactly k blocks                         | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | eviction moves exactly one block                                     | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | free releases exactly the sequence's blocks (prefix caching on)      | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | free of a missing id is a no-op                                      | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | a refused oversized request changes no counts                        | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | prefix on: second free of a freed sequence is a no-op                | witness        | sat      | sat    | PASS   |
| memory/kvcache | exhaustion: oversized request is refused, counters conserved         | witness        | sat      | sat    | PASS   |
| memory/kvcache | new counterexample: prefix-off double free exceeds total_blocks      | counterexample | sat      | sat    | PASS   |
| memory/kvcache | sanity: prefix-off double free breaks the counter bounds             | sanity         | sat      | sat    | PASS   |
| memory/kvcache | refcount: allocated + free equals total_blocks                       | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | refcount: allocated equals physically in-use blocks                  | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | refcount: every sequence reference points to an in-use block         | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | refcount: free count and free-list pushes are consistent             | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | new counterexample: freeing a fork frees the source's shared block   | counterexample | sat      | sat    | PASS   |
| memory/kvcache | sanity: code refcount model breaks holder validity                   | sanity         | sat      | sat    | PASS   |
| memory/kvcache | fragmentation: largest free run matches the block layout             | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | fragmentation: num_free_blocks matches the free blocks               | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | fragmentation: ratio, average and zero-free case agree               | proof          | unsat    | unsat  | PASS   |
| memory/kvcache | historical fragmentation bug: two free blocks reported as one        | counterexample | sat      | sat    | PASS   |
| memory/kvcache | fixed fragmentation: used/free/free/used reports 32 tokens           | witness        | sat      | sat    | PASS   |
| memory/kvcache | sanity: old fragmentation scan breaks the largest-run invariant      | sanity         | sat      | sat    | PASS   |

## Limitations

These are bounded, hand-written models of specific code paths, not a proof of
the runtime. Read every proof as "within the bound and the abstraction below".

- **Bounded, not inductive.** No induction or ranking certificate is checked by
  a proof assistant; `depth` bounds the number of transitions, not integer
  values. Most properties here are one-step ghost invariants that are preserved
  independently of history, but they are still only checked along paths of
  length 4-10 (per-model bounds are listed under "How the queries work").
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
- **MemoryPool scope.** The model has 2 blocks of 64 bytes and 3 live allocation
  slots. A pointer is represented by the owning slot, so a stale pointer that
  happens to alias a later allocation (address reuse) is not modelled, and
  first-fit placement is over-approximated by "any block with room". `clear()`,
  `release_noexcept()`, `defragment()`, moves, streams and preallocation are out
  of scope. The historical `size_t` underflow appears as a negative Int, not as
  `2^64 - n`.
- **KVCache scope.** The block-count model has two sequence ids and four blocks;
  `allocate` requires the blocks to be free, while the real allocator evicts
  automatically first, so the model reaches the same counter states through
  explicit `evict_one` steps. Dynamic block sizes, compaction, LRU ordering,
  prefix-cache hashing/lookup, sink separation, GPU memory, concurrency and
  ref-counts beyond the two-sequence case are not modelled. The prefix
  ref-count model has exactly one shared prefix block and one private block; its
  "corrected" variant is an intended ref-count semantics, not the current code.
  The fragmentation scan is fixed to four blocks and integer percentages
  (the C++ ratio is a float; for four blocks the values are exact multiples of
  25%).
- **New findings are model-level.** The two KVCache counterexamples and the two
  MemoryPool historical replays come from reading and modelling the cited code;
  they were not executed on a GPU (GPUs busy) and no product code was changed.
  The KVCache `free()` ordering issues are not covered by the current tests
  (the prefix-sharing tests call `merge_prefix_blocks()` directly), so they
  should be reproduced with the real allocator before being treated as live
  production defects.
- **Deadlock checks are structural.** The timeout, accounting and memory models
  contain no blocking transitions, so no liveness/deadlock query is claimed for
  them.
  The preemption stuck check proves guard coverage of the abstract worker; the
  retry loop checks prove the loop always has an enabled step and that the
  ranking measure decreases. None of this models lock acquisition, thread
  starvation or callback re-entrancy.
- **No GPU/ctest claims.** This prototype does not run the C++ tests, ctest or
  GPU benchmarks. The line numbers and semantics were verified by reading the
  sources and, for the historical counterexamples, by checking the commit
  message and the existing C++ regression tests
  (`tests/preemption/preemption_handler_test.cpp:456-477` documents the same
  5 s + 10 s mid-shutdown scenario, and `tests/memory_pool_test.cpp:337-405`
  covers the two historical MemoryPool bugs replayed here).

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
| `formal/memory_pool.py` | `MemoryPool` bump allocation and accounting models                                                                                     |
| `formal/kv_cache.py`    | `KVCacheAllocator` block counts, ref counts and fragmentation scan                                                                     |
| `README.md`             | this document                                                                                                                          |

To re-generate the result table after changing a model, run
`uv run python verify.py`; the table above was copied from its output. The
recorded run took about 12.5 s on the machine used for this prototype.
