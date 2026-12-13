# Nova implicit-invariant bounded model checking

This directory is a self-contained Z3 project that extracts implicit state-machine
invariants from 47 real Nova runtime components, models each component as a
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
uv sync --locked
uv run ruff format
uv run ruff check
uv run ty check
uv run python verify.py
```

`verify.py` prints the result table, counterexample traces, witness evidence and
a summary. It exits 0 only when every intended bounded proof is UNSAT, every
known counterexample/witness is SAT, and every deliberately broken sanity model
is reported SAT. The last recorded run (2026-12-13, Linux x86_64):

```text
273/273 bounded proofs passed
83/83 known counterexamples reproduced
76/76 reachability/witness checks passed
33/33 sanity mutants reported SAT
465/465 total checks, Result: PASS, exit 0
```

## Models and source mapping

All 47 component families are real, in-tree code. Line numbers refer to the checkout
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
- budget, config and observable remaining time are non-negative (given the initial `cfg >= 0` assumption disclosed in limitations);
- elapsed time can only decrease remaining time;
- an effective `request_shutdown` resets budget to config and elapsed to zero;
- a `request_shutdown` or `shutdown()` issued during a live round is a no-op;
- the phase stays within the declared `ShutdownPhase` range; a requested round
  reaches `Complete` through four explicit `worker_step` actions (bounded
  progress witness, SAT). No deadlock/liveness claim is made for the abstract
  worker: an enabledness query cannot distinguish a removed worker action from
  a genuine deadlock (audit F-04), so that row was removed.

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

| Source                                             | What it says                                                                                                                                             |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory/kv_cache_allocator.h:55-85`   | `KVCacheStats`; `total_blocks`, `allocated_blocks`, `free_blocks` are maintained, four other fields have no writer.                                      |
| `include/cuda/memory/kv_cache_allocator.h:284-298` | construction: every block free, `free_blocks = total_blocks = num_blocks`.                                                                               |
| `include/cuda/memory/kv_cache_allocator.h:303-343` | `allocate`: ceiling division, `evict` if short, failure counter and `{}` if still short, else pop blocks and update counters/`used_memory`.              |
| `include/cuda/memory/kv_cache_allocator.h:454-497` | current `free()`: erase `sequence_blocks_` unconditionally, remove the holder from `shared_by`, decrement one reference, free only when it was the last. |
| `include/cuda/memory/kv_cache_allocator.h:450-482` | `evict` frees the oldest sequence's blocks and updates counters.                                                                                         |
| `include/cuda/memory/kv_cache_allocator.h:575-582` | `get_stats` computes `fragmentation_percent = 100 * free / total`.                                                                                       |
| `include/cuda/memory/kv_cache_allocator.h:646-698` | `fork_prefix_blocks` increments `ref_count`; `merge_prefix_blocks` decrements it and erases the sequence entry.                                          |
| `include/cuda/memory/kv_cache_allocator.h:770-814` | `analyze_fragmentation`: free count from `free_list_`, largest run of `!in_use` blocks in tokens, ratio/average fields.                                  |
| commit `60b0e20`                                   | old `largest_free_block_size` was the constant block size, not the largest free run.                                                                     |

Three abstract systems:

- **block-count allocator** (two sequence ids, 4 blocks, bound 6): proves
  `allocated + free == total_blocks`, counters stay in `[0, total]`, allocated
  blocks equal the sequences' held blocks, `used_memory == allocated *
  block_memory_size`, successful allocation/eviction/free move exactly the
  expected counts, a missing id is a no-op, and a refused oversized request
  changes no counts. Witnesses: a second free with prefix caching on is a
  no-op (allocated 0, free 4); a current prefix-off double free is a miss and
  leaves allocated 0/free 4; an oversized request after evicting everything is
  refused (failures 1, allocated 0, free 4, conservation holds).
- **prefix reference counting** (source with one shared prefix block B and one
  private block C, one fork, bound 5): the `correct` variant models the current
  `free()` and proves conservation, allocated == physically in-use blocks,
  every sequence reference points to an in-use block, and B is pushed to the
  free list at most once. The pre-`8704f06` `code` variant is retained only as
  a historical replay.
- **fragmentation scan** (symbolic 4-block layout, exactly 4 scan steps): proves
  the largest free run equals an independent longest-run specification, the free
  block count matches the layout, and ratio/average/zero-free fields agree.
  Witness layout `used/free/free/used` reports 32 tokens and 50% free; the old
  constant implementation reports 16 tokens (historical counterexample).

Historical counterexamples, explicitly pre-`8704f06` (not current behaviour):

- **prefix-caching-off double free (historical).** The old `free()` skipped
  `merge_prefix_blocks()` when prefix caching was off and left the
  `sequence_blocks_` entry behind. `allocate(seq0, 2); free(seq0); free(seq0)`
  yielded `allocated_blocks = -2`, `free_blocks = 6 > total_blocks = 4`.
  Current `free()` erases the entry at `kv_cache_allocator.h:467-468`; the
  current prefix-off path reports the second call as a miss and keeps counters
  valid (witness).
- **free of a forked sequence freed the source's shared block (historical).**
  The old body called `merge_prefix_blocks()` first, then tested the
  post-decrement `ref_count > 1`, freeing block B while the source still held
  it. Current `free()` removes the holder from `shared_by`, decrements one
  reference (`:485-490`) and frees only on the last reference (`:493`). The
  model's `correct` variant encodes that body and its counterexample trace is
  relabelled historical.

### 6. `cuda::inference::Scheduler` sequence/batch state machine

| Source                                       | What it says                                                                                                                                                                       |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/inference/scheduler.h:15`      | `SequenceState {Waiting, Running, Finished, Evicted}`.                                                                                                                             |
| `include/cuda/inference/scheduler.h:50-79`   | `SequenceManager`: `states_`, `sequence_lengths_`, `num_active_`, `num_finished_`.                                                                                                 |
| `include/cuda/inference/scheduler.h:122-169` | add (Running, active++), update length, complete only Running -> Finished, remove decrements the matching counter and erases.                                                      |
| `include/cuda/inference/scheduler.h:246-261` | `add_request` creates the BlockManager entry and queues the id in `pending_requests_`.                                                                                             |
| `include/cuda/inference/scheduler.h:262-300` | `on_token_generated` appends one token, syncs the reported length from the BlockManager count, and completes at `max_tokens`; commit `30dac2e` documents the old stale-count body. |
| `include/cuda/inference/scheduler.h:302-313` | completion marks Finished, removes the id from `active_batch_`, and recomposes (continuous mode).                                                                                  |
| `include/cuda/inference/scheduler.h:331-386` | prune and compose: continuous fills every free slot; static only composes when the batch is empty; commit `7f300e6` documents the old static no-op.                                |
| `include/cuda/inference/scheduler.h:388-390` | `should_preempt` is `active_batch_.size() >= max_batch_size`.                                                                                                                      |

Abstraction: 3 sequence ids, max batch 2; `Waiting` is never stored by
`states_`, and `Evicted` is only the answer for an unseen id, so the model keeps
`None/Running/Finished`. The pending queue is a set (not FIFO), and compose may
take any admissible Running ids as long as it fills the available slots unless
the pending set is exhausted. Proven for both continuous and static modes:
sequence counters equal the state sets and stay non-negative; no state skips
(Running can only go to Finished, a freed id has no batch/pending references);
batch/pending are disjoint, only contain Running ids, and the batch never
exceeds `max_batch_size`; completion removes the id; free removes every
reference; static compose never grows a non-empty cohort. Witnesses: static
batching admits its first cohort (batch 2, pending 0); continuous refilling
reaches active 2, finished 1, batch 2. Historical counterexamples: the old
static branch leaves `batch=0, pending=2` (commit `7f300e6`); the old token path
after three calls on a 3-token sequence has `actual=0, reported=1, status=Running`
(commit `30dac2e`), while the fixed path reaches `actual=3, reported=3,
Finished`.

### 7. `cuda::inference::BlockManager` block-table slots and blocks

| Source                                         | What it says                                                                                                                                                   |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/inference/block_manager.h:16-28` | `Sequence` carries `num_tokens`, `max_tokens`, `block_table`.                                                                                                  |
| `include/cuda/inference/block_manager.h:60-74` | GPU table is `num_cpu_blocks` slots of `ceil(max_model_len / block_size)` ints; a longer table overwrites the next row when published.                         |
| `src/cuda/inference/block_manager.cpp:60-97`   | `create_sequence`: table and KV blocks sized from `max_tokens`; allocate before publishing; reuse `free_indices_` first, otherwise `num_allocated_sequences_`. |
| `src/cuda/inference/block_manager.cpp:99-124`  | `append_tokens`: rejects past `max_tokens`; growing the table is the only allocation path.                                                                     |
| `src/cuda/inference/block_manager.cpp:144-163` | `free_sequence`: return the slot to `free_indices_`, free the KV blocks, erase both maps; commit `db6f447` documents the old double-booking counter.           |
| `src/cuda/inference/block_manager.cpp:246-285` | `update_block_table_gpu` rejects a table longer than its slot; commit `bdacdeb` documents the silent overwrite.                                                |

Abstraction: 2 slots, 3 sequence ids, 4 KV blocks, 16 tokens/block (a slot holds
2 blocks). Create allocates `ceil(max_tokens/16)` table/KV blocks; append only
increases `num_tokens` because the table was already sized from `max_tokens`.
Proven: live sequences have unique slots and no free slot has an owner; KV blocks
are conserved (`kv_free + sum live == 4`); table length is between the blocks
needed for `num_tokens` and for `max_tokens`; a published table fits its slot;
create/free/append step effects are exact; freeing every sequence restores
`kv_free = 4` and the slot pool. Historical counterexamples: the old slot
counter reuses a live slot (`create 0@slot0, create 1@slot1, free 0,
create 2@slot1` -> seq1 and seq2 both slot 1, commit `db6f447`); the old
publication copies a 3-block table into a 2-block slot (`create(max_tokens=48)`,
then `forward`, commit `bdacdeb`). Fixed witnesses: the freed index is reused
(seq2 slot 0), a 2-block table is published, and freeing all sequences yields
`kv_free=4`, live 0, both slots free.

### 8. `cuda::memory::StreamingCacheManager` prefetch/eviction counters

| Source                                                      | What it says                                                                                                                                                                                                                                                 |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `include/cuda/memory/streaming_cache_manager.h:14-20,48-78` | streaming config, prefetch queue, importance map and eviction entry points.                                                                                                                                                                                  |
| `src/cuda/memory/streaming_cache_manager.cpp:55-71`         | `prefetch_async`: disabled -> no-op; otherwise one queued request with a capped block count.                                                                                                                                                                 |
| `src/cuda/memory/streaming_cache_manager.cpp:76-140`        | `evict_importance_weighted`: validates the count, ranks sequences that hold blocks, frees whole sequences until the request is met, then allocator LRU evicts the rest; commit `c37dbdd` documents the old path that only saw explicitly weighted sequences. |
| `src/cuda/memory/streaming_cache_manager.cpp:145-156`       | `should_evict_async` is `enable_async_eviction && free/total < 0.1`.                                                                                                                                                                                         |
| `src/cuda/memory/streaming_cache_manager.cpp:180-200`       | `sync_prefetch` runs each queued request once and clears the queue.                                                                                                                                                                                          |

Abstraction: the queue is a count (pending/completed/requests); the eviction
model tracks free/allocated blocks, not sequence identities (whole-sequence
eviction lets a request overshoot, represented by any increase between the
requested count and the total). Proven: `requests == pending + completed`;
`sync_prefetch` drains the queue and moves its size into completed; disabled
prefetch is a no-op; the fixed eviction frees at least the requested blocks and
keeps `free` in `[0,total]`; `should_evict_async` matches
`enabled && 10*free < total`, the intended 10% policy expressed in integer
block counts; the exact `float` rounding at the boundary is not modelled.

All inference/streaming counterexamples in this batch correspond to the cited
historical commits; no new model-level defect was found in these three state
machines. The streaming eviction model is a count abstraction: it does not claim
a sequence-level ordering guarantee. Historical counterexample: with `free=0, total=4` and no
sequence weighted, the old path's `evict(1)` frees 0 (commit `c37dbdd`).
Witnesses: two prefetches then sync gives `completed=2, pending=0`; whole-sequence
eviction frees 3 for a 1-block request; `free=0, total=8` reports async eviction.

### 9. `cuda::memory::MemoryPool` lifecycle: defragment, clear, release_noexcept and moves

| Source                                      | What it says                                                                                                                                                                                                            |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory/memory_pool.h:77-89`   | `defragment()` frees and reallocates each used block. The contract says it does nothing while any allocation is live and cannot be made safe: the API returns raw pointers and has no way to report that they moved.    |
| `include/cuda/memory/memory_pool.h:119-129` | `release_noexcept()` exists for the destructor and move assignment: a throwing `cudaFree` in an implicitly `noexcept` destructor calls `std::terminate`; teardown drops the error instead.                              |
| `src/memory/memory_pool.cpp:254-280`        | `clear()` walks the whole block list, records the first failing `cudaFree`, clears `blocks_`, `allocation_map_`, both totals and both hit counters, then rethrows.                                                      |
| `src/memory/memory_pool.cpp:282-300`        | `release_noexcept()` discards the `cudaFree` result and clears the same state without throwing.                                                                                                                         |
| `src/memory/memory_pool.cpp:45-47`          | the destructor calls `release_noexcept()`.                                                                                                                                                                              |
| `src/memory/memory_pool.cpp:49-93`          | move construction/assignment transfer `blocks_`, `allocation_map_`, totals, peak, hits, misses and `throw_on_failure_`; the source is emptied; assignment calls `release_noexcept()` first and guards `this != &other`. |
| commits `eb4937c`, `9cb64ae`, `637c020`     | pre-fix `defragment()` moved live blocks and left `Block::size` stale; pre-fix destructor called `clear()` and `clear()` leaked on the first failing free; pre-fix moves dropped the counters and the failure policy.   |

Two abstract systems. The **lifecycle** system is one pool with two 4096-byte
blocks and two allocation slots; a `cudaFree` failure is a symbolic parameter of
`clear`, `release_noexcept` and the destructor, and `created`/`freed` count
physical blocks over the pool's whole life. The **move** system is two pools A
and B, one block and two slots each, with `set_throw_on_failure`, move
construction, move assignment, self move assignment and both destructors.

Proven within 5 steps: with any allocation live, `defragment()` changes nothing
(all counters, offsets, sizes, generations and map entries are unchanged);
`clear()` reaches the zero state even on the failure path and reports the
exception; `release_noexcept()` and the destructor reach the same zero state and
never report an error or terminate; every block and every allocation has exactly
one owner; move construction transfers every field and empties the source
without releasing a block; move assignment releases the destination's blocks
exactly once and then takes the source; self move assignment is a no-op; the
destructor releases only the blocks the pool still owns.

Actual results:

- historical defragment bug: one 1000-byte allocation in a 4096-byte block;
  after `defragment()` `available` jumps 3096 -> 4096 while the replacement
  buffer is 1000 bytes, the recorded pointer's generation is stale, and
  `allocate(3000)` is accepted with `offset=3000 > real capacity=1000`
  (counterexample, commit `eb4937c`);
- historical clear bug: two blocks with 3000 + 2000 live bytes and the first
  `cudaFree` failing; the old body leaves `blocks=2`, `allocated=5000`,
  `available=3192`, `freed=0` and throws (counterexample, commit `9cb64ae`);
- historical destructor bug: one 1000-byte block and a failing `cudaFree` in
  `~MemoryPool()` -> model error state `2` (terminate); the fixed destructor
  releases the block and exits cleanly (counterexample, commit `9cb64ae`);
- historical move bug: a moved pool with `hits=1 misses=1 peak=3000` and
  `throw_on_failure=false` arrives with `hits=0 misses=0 peak=0` and the policy
  back to `true`, while the moved-from pool keeps `hits/misses/peak`
  (counterexample, commit `637c020`, matching the measured numbers in the
  commit message);
- witnesses: `clear`/`release_noexcept`/destructor release every block and zero
  the counters even with a failing free; `defragment` does not reallocate the
  empty block; a move transfers 3000 live bytes and the destination can
  deallocate and release them; move assignment over a non-empty destination
  releases the old block exactly once; the moved-from destructor frees nothing.

Model-level observation (not reproduced against the real pool): under the
current guard and the deallocate rule that rewinds an offset only when a block
becomes empty, the shrink loop in `defragment()` is unreachable -- no live
allocation implies every offset is already zero, so the operation is a no-op.
The documented "reclaim the unused tail" path only exists if a block can have
`offset > 0` without live allocations, which the model proves cannot happen.
The literal body also never updates `Block::size`; if that path were reached it
would advertise capacity the replacement buffer does not have, so the guard is
what keeps the stale-size defect unreachable.

### 10. `cuda::memory::Buffer<T>` resize, move and release ownership

| Source                                     | What it says                                                                                                                                                                                                                        |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory/buffer-inl.h:56-89`   | construction allocates `count * sizeof(T)`; move construction/assignment transfer `data_`/`size_`, clear the source, and the assignment guards `this != &other`.                                                                    |
| `include/cuda/memory/buffer-inl.h:63-67`   | the destructor frees `data_` if non-null.                                                                                                                                                                                           |
| `include/cuda/memory/buffer-inl.h:101-107` | `release()` clears `data_`/`size_` and returns the pointer; nothing else owns it, so an ignored return leaks.                                                                                                                       |
| `include/cuda/memory/buffer-inl.h:116-134` | `resize()` early-returns when the size is unchanged, allocates the replacement **before** freeing the original, and publishes `data_`/`size_` only after success.                                                                   |
| commit `1482b8a`                           | pre-fix order: free first, publish `size_ = new_size`, then `cudaMalloc`; a failed allocation left `data_` dangling, reported a size the object did not own, and the `new_size == size_` early return made the object unrepairable. |
| `tests/memory_pool_test.cpp:161-178`       | the in-tree regression test `AFailedResizeKeepsTheExistingBuffer` asserts the pointer, size and contents survive a failed resize.                                                                                                   |

Abstraction: one or two `Buffer` objects over a three-block table; a pointer is
a fresh monotone block id in one of the states *owned by A*, *owned by B*,
*released to the caller* or *freed*. A `faults` counter increments whenever an
object frees a block it does not own, which is how the old resize's double free
is exposed. `resize` failure is a symbolic action, not an injected CUDA fault.

Proven within 5 steps: a non-empty buffer owns exactly one live block and an
empty one owns none (`data_` and `size_` are published together); a failed
resize leaves the pointer, size and block table exactly as they were; a
successful resize publishes one new live block, releases the previous block
exactly once and clears both fields when resizing to zero; move construction
transfers ownership without freeing; move assignment releases the destination's
block once and takes the source; self move assignment changes nothing;
`release()` hands the block over without freeing it; the destructor frees
exactly the block the buffer owns. The block census proves no block is freed
twice and none is owned by both buffers.

Actual results: historical replay -- allocate 16 elements, fail `resize(4096)`:
after the exception the object reports `size=4096` and its block is already
freed; the destructor frees it again (`faults=1`, `freed=1`), which is the
double free `1482b8a` describes (counterexample). The fixed model's failed
resize keeps `data=1, size=16` with block 1 still owned (witness); a move
construction followed by destruction frees the block once (witness); an ignored
`release()` leaves the block in the caller's state after the destructor, i.e. a
leak unless the caller frees it (witness).

### 11. `cuda::memory::unique_ptr<T>` move, release and reset ownership

| Source                                   | What it says                                                                                                                                                      |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory/unique_ptr.h:24-42` | default construction is null; construction with a count allocates `count * sizeof(T)` (zero leaves the pointer null); the destructor frees a non-null pointer.    |
| `include/cuda/memory/unique_ptr.h:47-61` | move construction and assignment transfer `ptr_`, null the source, free the assignment target first and guard `this != &other`.                                   |
| `include/cuda/memory/unique_ptr.h:66-73` | `release()` hands ownership to the caller; an ignored return value leaks, which is why commit `70df2f2` added the documentation after a test leaked 4 MB per run. |
| `include/cuda/memory/unique_ptr.h:76-82` | `reset(ptr)` frees the current pointer if any and then owns `ptr` (which may be null).                                                                            |

This is the same block-table abstraction as the Buffer model: two pointer
objects, three block ids, states owned A / owned B / released / freed, and a
`faults` counter for freeing something not owned. `swap` is out of scope.

Proven within 5 steps: each non-null pointer owns exactly one live block and a
null one owns none; move construction transfers ownership without freeing; move
assignment releases the destination once and takes the source; self move
assignment changes nothing; `release()` transfers the block to the caller
without freeing it; `reset()` frees the old block once and owns the new one; the
destructor frees exactly the block the pointer owns. Witnesses: a move chain
frees the single allocation exactly once; a released block can be completed by a
caller-side `cudaFree` (`caller_free` action, `faults=0`); ignoring `release()`'s
return value leaves the block in the released state after destruction, which is
the 4 MB-per-run leak documented in `70df2f2`. No historical code defect was
found in this header; the only historical replay is that documented ownership
hazard.

### 12. `nova::quantize::FP8E4M3` / `FP8E5M2` encode-decode

| Source                                        | What it says                                                                                               |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `include/cuda/quantize/fp8_types.hpp:61-89`   | E4M3 is the file's own layout: `0x7C` infinity, `0x7D` NaN, max finite 240, 256..448 saturate to infinity. |
| `include/cuda/quantize/fp8_types.hpp:92-154`  | E4M3 `float_to_fp8`, including subnormal and rounding-carry handling.                                      |
| `include/cuda/quantize/fp8_types.hpp:156-190` | E4M3 `fp8_to_float` with the `exp_bits == 0` subnormal branch.                                             |
| `include/cuda/quantize/fp8_types.hpp:224-274` | E5M2 `float_to_fp8`; `a9999f2` added the `exp <= 0` subnormal branch (`lround(f/step)`).                   |
| `include/cuda/quantize/fp8_types.hpp:307-314` | E5M2 `fp8_to_float` has the current `exp_bits == 0` subnormal branch.                                      |
| commits `c7dc74f`, `786b978`, `a9999f2`       | fixed E4M3 subnormals/carry; `a9999f2` fixed E5M2 subnormals after this model found them.                  |

The decoder expressions reproduce the field extraction and arithmetic exactly
for all 256 bit patterns (`bits` is a symbolic 0..255 integer; values are exact
dyadic `Real`s). The proofs are bounded over that finite bit domain: E4M3
subnormal decoding uses the `2^-9` step (E4M3) / `2^-16` step (E5M2);
special codes are checked as FP `+inf`, `-inf`, `NaN` (and signed zero) rather
than by comparing a lookup table with itself; decoded finite magnitudes stay
below 480 (E4M3) and 114688 (E5M2); E4M3 exp-field-15 codes are finite values
above `MAX_NORMAL`; the historical pre-`c7dc74f` E4M3 decoder and pre-`a9999f2`
E5M2 decoder are rejected by the same subnormal queries. Only the E5M2
historical encoder (`2^-16` -> bits 0x10) is modelled; the E4M3 carry/subnormal
encoder history is not modelled and is not counted as a check.

Historical findings, explicitly pre-`a9999f2` (not current behaviour):

- E5M2 decoding of subnormal codes was wrong before `a9999f2`:
  `from_bits(0x01)` decoded to **3.81469727e-05** instead of the subnormal
  **1.52587891e-05**. Current source has the `exp_bits == 0` branch
  (`fp8_types.hpp:307-314`) and the model proves the current value is `2^-16`.
- E5M2 encoding of subnormal inputs set exponent bits before `a9999f2`:
  `FP8E5M2(2^-16)` produced bits **0x10** (decoding to 0.00048828125). Current
  source uses `lround(f/step)` and emits `0x01`. The old encoder is retained as
  a historical replay.
- The earlier host-probe numbers in this section were recorded against the
  pre-fix headers. They are **not** regenerated here: the task forbids builds
  while the Release build is running, so no current host claim is made.

The host probe is `probes/fp8_probe.cpp`; build and run from `tools/formal`:

```bash
g++ -std=c++17 -I ../../include probes/fp8_probe.cpp -o /tmp/fp8_probe && /tmp/fp8_probe
```

Its recorded output is the historical pre-`a9999f2` E5M2 line
`bits 0x10 -> 0.00048828125`; it was not regenerated against current headers,
so it is not presented as a current-source measurement.

### 13. `nova::quantize` INT8 encode-decode

| Source                                         | What it says                                                                                                |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `include/cuda/quantize/int8_kernels.hpp:28-48` | Contract: `q = round((v - zero_point)/scale)`, `v = q*scale + zero_point`, zero_point in data units.        |
| `src/cuda/quantize/int8_kernels.cu:22-45`      | Symmetric/asymmetric quantize: `__float2int_rn`, then clamp to `[-127,127]`.                                |
| `src/cuda/quantize/int8_kernels.cu:47-68`      | Dequantize; the old `(q + zero_point) * scale` is documented as the inverse of a different scheme.          |
| `src/cuda/quantize/int8_kernels.cu:172-201`    | Calibrated kernel: `scale = range/254`, implicit `zero_point = (min+max)/2`, zero for a range below `1e-6`. |

The model works on the rounding ratio `r = (v - zero_point)/scale` with Z3
`Real`/`Int`; `__float2int_rn` is round-to-nearest with ties to even. These are quantifier-free
arithmetic checks (no step unrolling, but still a model rather than a proof
about the compiled float kernel): the code is always in `[-127,127]`; in-range ratios are
within half a unit of their rounded code; out-of-range ratios saturate at
`+/-127`; ratio 0 maps to code 0; ties go to even codes; the fixed dequantize is
within `scale/2` of the input in the in-range region; and the zero point
dequantizes back to itself. Historical counterexample: with `scale = 1/254`,
`zero_point = 1/2`, input `0`, `q = -127`; fixed dequant is `0`, old
`(q+zero_point)*scale` is **-0.498031** (error far above `scale/2`). A witness
with `v=0.25` gives `q=-64` and dequant `0.248031`, error `0.001969 = scale/2`.

The model assumes `scale > 0` (the calibrators produce a positive scale) and
exact arithmetic; float last-bit rounding at ties and integer-overflow behavior
of `__float2int_rn` are not modelled.

### 14. `cuda::pipeline::PipelineScheduler` / `ActivationBuffer` / `StageBalanceValidator`

| Source                                                     | What it says                                                                                                                                                           |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/pipeline/pipeline_scheduler.h:58-77,131-161` | positive counts contract; bubble = `(K-1)/(M+K-1)*100` for K>1; `recommend_microbatches = max(4K,16)`.                                                                 |
| `src/cuda/pipeline/pipeline_scheduler.cpp:56-122`          | 1F1B and interleaved loop bodies; commit `8638fcc` documents the old 1F1B that dropped pairs.                                                                          |
| `src/cuda/pipeline/activation_buffer.cpp:13-86`            | ping/pong allocation, swap and destructor; commit `cef01b8` documents the failed-second-allocation leak.                                                               |
| `src/cuda/pipeline/stage_balance.cpp:14-166`               | profile/replace, statistics over profiled stages only, slowest/fastest skipping gaps; commit `8ae64c7` documents the negative index, gap averaging and NaN acceptance. |

Proven: valid positive counts give a bubble in `[0,100)` (0 for one stage) and
more microbatches never increase it; `recommend_microbatches` is at least 16 and
at least `4K`; the 1F1B contract for K=2,M=2 covers every `(stage,microbatch)`
forward and backward pair exactly once; the ping/pong buffers are either both
live or both released, a double swap restores ping, and the destructor releases
both. StageBalance reproduces the historical gap/validation defects:
K=2,M=0 reports **100%**, K=-2 reports **0%**; old 1F1B covers **2/4 forward
and 1/4 backward** pairs (fixed 4/4 and 4/4); a failed second allocation left
**1 live buffer** (fixed 0); profiling stages 1 and 2 at 10 ms with stage 0
unprofiled gives current mean **10 ms** vs old **6.667 ms** (20/3 for the
three-slot scenario; the six-slot citation is a different layout and is not
modelled here). The literal negative-stage arithmetic assertion was
removed; the old out-of-bounds write is documented history, not a modelled
transition.

Limitations: the 1F1B/interleaved loop bodies are represented as a K=2,M=2
transcript rather than a symbolic `K,M` loop; the interleaved order is not
modelled. ActivationBuffer models allocation success and pong-allocation failure
as transitions, but not device restore or pointer identity; the fixed cleanup and
the old leaked-ping transition are both represented.
StageBalance uses integer/real values, not float NaN/Inf or the exact variance
formula. The negative-index memory-safety effect is documented history, not a
modelled transition or counterexample; the 6.667 ms figure is the three-slot
scenario.

### 15. `cuda::topology` collective selection and `cuda::nccl::NcclGroupHandle`

| Source                                       | What it says                                                                                                                       |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `src/cuda/topology/topology_map.cpp:90-143`  | `select_best_nic` preference rank: RDMA+known bandwidth, RDMA with no speed, non-RDMA bandwidth, first NIC.                        |
| `src/cuda/topology/topology_map.cpp:264-311` | communicator colours and intra/inter/node counts from the node list (they used to stay 1).                                         |
| `src/cuda/topology/topology_map.cpp:314-370` | allreduce 32/64 MiB thresholds; broadcast/allgather strict `>32 MiB` and `ranks>8`; allgather used to return Ring unconditionally. |
| `include/cuda/nccl/nccl_group.h:44-72`       | `execute` owns both group start and end; the old constructor opened the group.                                                     |
| `src/cuda/nccl/nccl_group.cpp:15-33,130-192` | queue/execute/destructor, second-execute error, destructor drains pending operations.                                              |

Proven: allreduce selects CollNet exactly for IB/RDMA and >=64 MiB, Tree exactly
for >=32 MiB below that, Ring otherwise; broadcast/allgather select Tree exactly
for `ranks>8 && size>32 MiB`; `select_best_nic` returns a NIC of minimal
preference rank; the communicator split partitions the rank set; the fixed group
has depth 0 on every path, queued operations never run twice, and execute either
runs the queue once or reports a failure. Historical counterexamples: allgather
returns Ring for 33 MiB/9 workers (fixed Tree); an RDMA NIC with no speed loses
to a 10 Gb/s Ethernet NIC (old nic0, fixed nic1); old communicator counts
`(1,1,1)` vs fixed `(2,1,2)` for 3 ranks/2 local hosts; a failed no-NCCL
execute leaves old depth **1** (fixed 0). Destructor witness: queued=2,
ran=2.

Limitations: string-based `from_env()`/`set_nccl_env()` parsing and exact
`NCCL_ALGO` list handling are not modelled; NIC selection abstracts names and
uses integer bandwidth; group operations are counters, and the real NCCL
`ncclGroupStart/End` nesting is modelled as a depth variable, not actual
collectives or device errors.

### 16. `cuda::observability::TimelineExporter` begin/end/export

| Source                                         | What it says                                                                                                                                      |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/observability/timeline.h:80-140` | exporter state (`events_`, `event_stack_`, pid), `clear()` restoring the process id.                                                              |
| `src/observability/timeline.cpp:27-63`         | `begin_event` appends B and pushes; `end_event` pops the top, sets duration and converts it to X; commit `185ce21` documents the old E overwrite. |
| `src/observability/timeline.cpp:65-77`         | `record_event` appends a complete X event.                                                                                                        |
| `src/observability/timeline.cpp:79-121`        | export writes records in insertion order and always writes `dur`; commit `4b75ac7` documents the old `dur > 0` guard.                             |
| `include/cuda/observability/timeline.h:93-101` | `clear()` resets the overridden pid to `getpid()`; commit `4ee4dd6` documents the leak.                                                           |

Proven: record kinds satisfy `events == B + X + E` and `B == open`; the fixed
exporter never emits E records; end closes exactly the top record and an end on
an empty stack is a no-op; export is a complete snapshot and keeps zero
durations; clear resets the stack and the process id. Witnesses: two nested
pairs become two X records; repeated end is a no-op; clear restores the real
pid. Historical counterexamples: two nested pairs leave old `B=0, E=2, X=0`
(fixed `X=2`); `record_event(dur=0)` then export omits `dur` in the old writer
(fixed writes it); the old clear keeps the overridden pid.

Limitations: the model tracks counts of B/X/E records, not event names,
timestamps, thread ids or the actual JSON; export ordering is represented by a
snapshot count, not a sequence of records; time is abstract and same-nanosecond
begin/end is not modelled beyond the zero-duration field.

### 17. `nova::quantize` calibrators (MinMax / Histogram / MSE / PerChannel)

| Source                                     | What it says                                                                                                                                                                            |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/cuda/quantize/calibrator.cpp:19-38`   | `stabilized_scale`: degenerate range uses the magnitude; ordinary scales floor at `1e-6`.                                                                                               |
| `src/cuda/quantize/calibrator.cpp:50-143`  | MinMax: null/empty rejection, symmetric scale `absmax/127`, asymmetric scale `range/254`, zero point centre clamped to `[-127,127]`; commit `f64b8bc` changed zero point to data units. |
| `src/cuda/quantize/calibrator.cpp:145-269` | Histogram constructor: `num_bins > 0`, percentile in `(0,100]`; commit `6ef1285`.                                                                                                       |
| `src/cuda/quantize/calibrator.cpp:271-337` | MSE search bound `max(range, magnitude)`; commit `88416d2`.                                                                                                                             |
| `src/cuda/quantize/calibrator.cpp:339-438` | PerChannel shape/channel/extent validation and the inner-product overflow guard; commits `2f07ae6`, `afb9c34`; empty input rejected since `9b78f6d`.                                    |

Proven with exact `Real` arithmetic plus the INT8 nearest-even model: the
calibrated scale is positive and at least `1e-6`; the asymmetric zero point is
finite and inside `[-127,127]`; a constant symmetric sample round-trips within
half a step; in-range asymmetric data round-trips within `scale/2`; accepted
percentiles are exactly in `(0,100]`; the inner extent product is checked
against `INT_MAX`. Historical counterexamples: zero-range MSE had **no
candidate** and left the `1.0f` initialiser (fixed bound max(0,magnitude)=3);
percentiles **-10 and 150** were accepted (fixed rejects); `channel_dim=2` for a
rank-2 shape read past the shape (fixed rejects); `{2,100000,100000}` multiplied
to **20,000,000,000 > INT_MAX**; zero samples returned a plausible **0.00787**
scale (fixed throws).

Limitations: data is assumed finite (Z3 `Real` has no NaN/Inf); the histogram
GPU kernel, `save_cache`/`load_cache` bytes and the actual float `std::round`/
overflow behaviour are not modelled; empty-input and percentile/per-channel
counterexamples are arithmetic reproductions of the cited commits, not executed
C++.

### 18. `cuda::performance::Autotuner` search and cache

| Source                                        | What it says                                                                                                                      |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/performance/autotuner.h:44-116` | candidate loops, guards for empty candidates/non-positive measurements, `FLT_MAX` sentinel, strict `avg_time < best_time` update. |
| `src/cuda/performance/autotuner.cpp:100-135`  | cache loading via `parse_result_fields`; malformed/infinite fields keep defaults; commit `d8740c4`.                               |
| `src/cuda/performance/autotuner.cpp:137-220`  | save/load keyed by kernel + device; overwrite; missing key returns `nullopt`.                                                     |
| `src/cuda/performance/autotuner.cpp:222-273`  | `AutotuneRegistry` register/get/clear with the same key shape.                                                                    |

The search model is a four-candidate transcript with symbolic measured times:
after four measurements `best_time` equals the minimum measured time, never the
`FLT_MAX` sentinel, and never increases. The cache model has two keys and proves
load-hit consistency, missing-key miss, overwrite without duplicate entries and
clear. Witnesses: save key0=7 then load gives hit/value 7; load of an unsaved key
is a miss; save 7 then save 9 loads 9; save+clear loads a miss. Historical
counterexample: zero `measure_iterations` (or an empty candidate list) left old
`best_time` at the **3.40282e+38** sentinel, while the fixed guard throws.
Model-level observation, not a correctness defect: `block_sizes=[128,128]` and
`grid_sizes=[64]` are measured **twice** for one distinct `(128,64)` pair; the
code does not deduplicate candidate lists, but the best result is unaffected.
Malformed cache field reproduction: old `std::stoi("abc")`/`("nan")` threw out of
the constructor or kept a NaN timing; fixed parsing skips the field and keeps the
256/64 defaults.

Limitations: four candidates and two keys, exact `Real`/`Int` arithmetic (no
float timing or CUDA events), no actual GPU measurement, no cache-file string
parsing beyond the abstracted malformed-field counterexample, and no timing
synchronisation/threading model.

### 19. checkpoint manifest / tensor-payload encode-decode

| Source                                               | What it says                                                                                                                       |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `src/cuda/checkpoint/checkpoint_manager.cpp:230-367` | save: five manifest header lines, `key hex` checksum lines, 8-byte payload prefix + per-tensor length-prefixed fields.             |
| `src/cuda/checkpoint/checkpoint_manager.cpp:369-408` | checksum-line parser and `in_bounds`.                                                                                              |
| `src/cuda/checkpoint/checkpoint_manager.cpp:410-521` | bounded tensor-stream decoder; commit `35abd24` documents the old trusted length prefix and `35555f0` the empty-manifest `memcpy`. |
| `src/cuda/checkpoint/checkpoint_manager.cpp:524-610` | read_blob prefix/actual-size match, decode into temporaries, checksum verification; commit `91a4c76` stored the checksums.         |
| `src/cuda/checkpoint/checkpoint_manager.cpp:612-653` | step-counter rollback reset; commit `6c80662`.                                                                                     |

Proven: an accepted field range is inside the blob; `in_bounds` cannot overflow the
offset; the declared payload prefix must equal the actual payload length; a
truncated tensor record cannot decode; present checksums must match before a
load is accepted; a legacy manifest without checksums is accepted; manifest line
count is five headers plus checksums; and a failed decode leaves the caller's
model/optimizer maps untouched (all-or-nothing temporary maps). Historical
counterexamples: actual blob 9 bytes/declared prefix **2^63** was trusted for
allocation (fixed rejects); an empty payload hit `memcpy(nullptr, 0)`
(`35555f0`); a rotted payload with mismatched checksums loaded before
`91a4c76`. Witness: an empty 8-byte payload decodes to zero tensors.

Limitations: checksums are abstract booleans (SHA-256 bytes and hash collision
not modelled); field sizes are integer arithmetic, not actual serialized bytes;
the storage backend and file I/O are not modelled; the step-counter and
emergency-checkpoint scheduling are not re-simulated.

### 20. graph BFS frontier and PageRank option/iteration contract

| Source                                | What it says                                                                                                                                                                  |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/cuda/graph/bfs.cu:180-247`       | accumulated distances/visited plus a freshly discovered frontier, merge kernel, `changed` flag, `current_level < n` bound; commit `2befaba` fixed the old one-level loop.     |
| `src/cuda/graph/bfs.cu:249-260`       | `visited_count`/`max_distance` scan distances >= 0.                                                                                                                           |
| `src/cuda/graph/pagerank.cu:245-317`  | options validation, zero-vertex early return, `iters_run < max_iterations` loop; commits `410385f` (validation), `fd8c583` (zero vertices), `2befaba` (delta against itself). |
| `include/cuda/graph/pagerank.h:43-56` | `rank_at` bounds; commit `7cb28e6`.                                                                                                                                           |

The BFS model is a bounded four-vertex path `0->1->2->3`: every frontier expansion
discovers only unvisited neighbours at `level+1`, a level step folds the frontier
in, and the loop stops when nothing new appears. Proven: distances stay in
`[-1,n-1]` and visited count in `[0,n]`; a halted run on the path has distances
`0,1,2,3` and max distance 3. Historical counterexample: old BFS stopped after
level 1 -> `level=1`, `visited=2`, `dist2/dist3=-1` (fixed reaches level 3,
visited 4). PageRank checks prove accepted options are exactly damping in
`[0,1)`, tolerance > 0 and max_iterations > 0; at most `max_iterations`
updates run; `top_k` clamps the request to the result size; a zero-vertex graph
returns an empty result without iterating; `rank_at` stays inside
`[0,num_vertices)`. Historical counterexamples: damping=1/zero
tolerance/iterations accepted before `410385f` (fixed throws); delta against
itself converged in one iteration regardless of graph (`2befaba`); `rank_at(4)`
on four vertices read past the array (`7cb28e6`).

Limitations: BFS is a fixed four-vertex path, not arbitrary graphs or the GPU
frontier/merge kernels; PageRank checks are option/iteration arithmetic, not a
rank simulation (dangling-sink semantics and convergence values are not
modelled); distances/top_k are integer arithmetic.

### 21. `nova::comm` circuit breaker, retry delay and error classification

| Source                                            | What it says                                                                                                      |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `include/cuda/comm/comm_error_recovery.h:24-36`   | severity/category enums and `is_recoverable`.                                                                     |
| `include/cuda/comm/comm_error_recovery.h:80-131`  | retry config and state: failure threshold 5, success reset, 60s circuit window, grow/clamp/subtract-jitter delay. |
| `include/cuda/comm/comm_error_recovery.h:137-186` | circuit-open precheck, bounded attempts, success resets failures, failure recorded only on exhaustion.            |
| `src/cuda/comm/comm_error_recovery.cpp:167-190`   | reset and window-expiry handling.                                                                                 |
| `src/cuda/comm/comm_error_recovery.cpp:240-405`   | ErrorClassifier mapping and `should_retry`.                                                                       |

Proved: failure count stays non-negative and an open circuit has a valid open
time; reset clears failures and closes; window expiry clears both; five
consecutive failures open the circuit; a 61s advance over the 60s window
closes it; the current retry delay never exceeds `max_delay` and is
non-negative; permanent categories (InvalidArgument/InternalError) are never
retried; network errors are transient; timeout severity is Transient exactly
for the "intermittent" detail. Historical counterexample: the old
clamp-before-jitter order can return up to **1.5x max_delay** (500ms max,
400ms base, attempt 6 -> up to 750ms); the current grow-clamp-subtract order
returns <=500ms.

Limitations: a bounded state machine over failures/open/clock, not the real
atomics, mutexes or NCCL calls; delay uses exact `Real` arithmetic (no integer
truncation or RNG distribution); the health monitor's stream-query loop,
thread races and callback lifecycle are not modelled.

### 22. `cuda::production::GraphExecutor` lifecycle and parameter slots

| Source                                            | What it says                                                                                                                                         |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/production/graph_executor.h:60-111` | `MAX_PARAMS = 64`, capture/instantiate/launch/update_param/reset flags.                                                                              |
| `src/cuda/production/graph_executor.cu:75-120`    | begin/end capture, instantiate, launch; `f37d3cc` makes `cleanup_exec()` clear `instantiated_`; `43e730d`/`bc63bda` are historical leak/bound fixes. |
| `src/cuda/production/graph_executor.cu:166-204`   | reset/recreate and cleanup.                                                                                                                          |
| `src/cuda/production/graph_executor.cu:207-227`   | ScopedCapture.                                                                                                                                       |

Proved for the fixed source: `end_capture` clears `instantiated` together with
the executable; `instantiated -> graph_live && exec_live` holds because the
cleanup action clears the flag; `launch` is refused after a recapture without a
new instantiate (the C++ guard checks only `instantiated_`, so the model uses
the same guard and the end-capture action is what makes it safe); parameter
slots stay within `MAX_PARAMS`; `update_param` grows exactly to
`max(prev,index+1)`; reset clears flags/params; the full lifecycle leaves no
live handle. The handle-count proof is explicitly an abstraction of the model's
own counters, not a destructor proof. Historical counterexamples: old
`end_capture` left `instantiated_` true with a null exec, so
`instantiate -> begin -> end -> launch` reached a launch with `exec_live=false`
(pre-`f37d3cc`); old `end_capture` leaked the previous graph (`43e730d`); old
`update_param(64)` grew to **65** (`bc63bda`).

Limitations: CUDA handles are counted resources; device capture,
node callbacks, GraphNode/ParameterNode and move assignment are not modelled;
failure cleanup for CUDA exceptions is represented by the reset/destructor
success paths only.

### 23. memory_error handler telemetry, callbacks and health gates

| Source                                                   | What it says                                                                                                            |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/memory_error/memory_error_handler.h:28-62` | MemoryError fields and severity recoverability.                                                                         |
| `src/cuda/memory_error/memory_error_handler.cpp:139-214` | unmeasured devices `is_healthy=false`/“Unknown”; check-interval and threshold validation; commits `4bae3e2`, `f41524d`. |
| `src/cuda/memory_error/memory_error_handler.cpp:222-320` | telemetry counters, callback copy-out, single callback replace/unregister, `handle_error` accounting.                   |
| `src/cuda/memory_error/memory_error_handler.cpp:339-377` | reduction/fallback predicates and recommended TP degree.                                                                |

Proven: telemetry conserves `total = critical + recoverable`, reductions never
exceed total, callback slot is at most one, reset clears counters, TP degree is
positive; health thresholds accept exactly `0 <= warning < critical <= 1`;
check interval is positive; an unmeasured device returns not-healthy.
Historical counterexamples: inverted thresholds warning=0.9/critical=0.2 and
zero interval accepted before `f41524d`; unmeasured ids reported healthy before
`4bae3e2`. Witness: critical+warning -> total2/critical1/recoverable1/
reductions1; register then empty callback -> 1 then 0.

Limitations: counts are integer arithmetic, not atomics; mutex/reentrancy,
monitor-thread scheduling and real CUDA health queries are not modelled;
threshold checks are domain predicates rather than the full setter code.

### 24. AdamW step/bias correction and moment checkpointing

| Source                                                           | What it says                                                                                                                 |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `include/cuda/neural/optimizers/optimizers.h:19-84`              | step is 1-based; fresh moment capacity is 0.                                                                                 |
| `src/cuda/neural/optimizers/optimizers.cpp:32-91`                | step 0/negative rejection, fresh/grow moment allocation, bias correction in the device kernel; commits `d8a6e29`, `a56a31d`. |
| `src/cuda/neural/optimizers/optimizers.cpp:101-147`              | zero_momentum, exact-capacity `copy_moments_to`, `copy_moments_from` zero-reset/grow/stale-tail rejection.                   |
| `include/cuda/neural/training.h:120-150`, `training.cpp:185-270` | checkpoint stores weights+moments but not the step counter; two-phase load validates before applying.                        |

Proven: moment capacity never shrinks, `copy_moments_to` uses the exact
capacity, `step` rejects 0/negative and grows capacity to n, a non-zero
restore below capacity is rejected, and resume requires step `K+1`. AdamW
bias factor `1-beta1^step` is in `(0,1]` for bounded steps 1..5 and
`beta1 in [0,1)`. Historical counterexamples: step 0 produced a zero
denominator/NaN before `d8a6e29`; double bias correction squared the factor
(0.1 -> 0.01 at beta1=0.9, step 1) before `a56a31d`; a 4-of-8 moment restore
would leave a stale tail (fixed throws); resuming at K instead of K+1 repeats
the last bias exponent (documented contract). Witness: capacity 0->8,
copy_to(8), zero-size reset, grow to 16.

Limitations: bias correction is checked for steps 1..5 (symbolic real exponent
is not decidable in the fragment used); moments are capacity/zero flags, not
float arrays or device kernels; training-loop loss/accuracy and checkpoint byte
IO are not modelled.

### 25. observability bandwidth / kernel statistics

Sources: [bandwidth_tracker.cpp](/workspace/nova/src/observability/bandwidth_tracker.cpp#L52-L199),
[kernel_stats.cpp](/workspace/nova/src/observability/kernel_stats.cpp#L11-L82).

KernelStats is a small state machine over invocations/total/min/max/avg:
proved `min <= avg <= max`, `total = avg*invocations`, non-negative
counters/blocks, launch-only/unknown-name records have min=0, and zero-duration
samples are included (avg 5 for samples 0 and 10 us). Bandwidth checks prove
non-negative GB/s for positive elapsed and the DDR factor-2 peak formula.
Historical: unknown/untimed stats leaked **DBL_MAX 1.797e308** as min (fixed 0,
commits `729129b`/`1ca9c00`); missing DDR factor halved peak bandwidth (commit
`cb4b7d1`). Model-level finding: a zero elapsed time divides by zero in the
bandwidth formula and is unguarded. Limits: counters are Real/Int arithmetic,
not CUDA events; occupancy API and actual transfers are not modelled.

### 26. distributed ring attention shard/step arithmetic

Sources: [ring_attention.cu](/workspace/nova/src/cuda/distributed/ring_attention.cu#L92-L151),
[sequence_parallel.h](/workspace/nova/include/cuda/distributed/sequence_parallel.h#L460-L517).

Proved empty shard -> 0 blocks and no launch, non-empty -> >=1 block and the
grid covers every local row, exact query/key/value divisibility, three ring
steps produce 3 attended blocks/2 sends/1 finalize, and finalize never divides
by a zero normalizer. Historical: empty-shard init launched a zero-sized grid
and zero running_l produced NaN before `9f3506e`; fixed skips both. Limits:
shard sizes and step counts are arithmetic, not device kernels; online-softmax
numerics are not re-simulated.

### 27. production error injection / health / memory pressure

Sources: [error_injection.cu](/workspace/nova/src/cuda/production/error_injection.cu#L10-L190),
[health_metrics.cu](/workspace/nova/src/cuda/production/health_metrics.cu#L9-L109).

Proved disabled injector never fires, reset clears/re-enables, health
used = total-free, error count increment/reset, and the pressure CAS never
exceeds its limit. Model-level findings: `inject_once` sets probability 1.0
with no one-shot flag, so every subsequent call fires; `inject_random` accepts
probabilities outside [0,1] (2.0 behaves as always). Historical:
`memory_used_mb` reported free memory (78680 vs used 2472 MiB) before
`1a01e81`. Limits: flags/arithmetic, not atomics/RNG/CUDA snapshots.

### 28. async pinned-memory lifecycle

[pinned_memory.h](/workspace/nova/include/cuda/async/pinned_memory.h#L28-L150). Proved a live object has size>0 and an empty one size 0; failed reset leaves it empty (no stale handle); release empties the wrapper; destructor frees only a live buffer. Witnesses: reset failure and reset(8)+release both end empty. Limits: allocation success/failure is a transition choice, not cudaMallocHost; move assignment/copy deletion modeled only through the live/size invariant.

### 29. FFT plan type/size mapping

[fft.cu](/workspace/nova/src/cuda/fft/fft.cu#L20-L139), [fft.h](/workspace/nova/include/cuda/fft/fft.h#L95-L103). Proved all four transform types map to R2C/D2Z/C2R/C2C at 1D/2D/3D, 1D rejects zero after the INT_MAX check, and rank/batch/element counts are consistent. Historical: `make_fft_plan<T>` returned a float plan for double (`38f1a67`) and 2D/3D rejected complex types (`3e57b32`). Model-level finding: 3D `size_=nx*ny*nz` can overflow `size_t` while each dim passes INT_MAX. Limits: arithmetic, not cuFFT plans/execution.

### 30. FP8 activation launch/shape

[fp8_activation.cu](/workspace/nova/src/cuda/quantize/fp8_activation.cu#L60-L110). Proved n=0 makes no launch, n>0 launches once, the 256-thread grid covers every element, and leaky-ReLU alpha is forwarded unchanged. Historical: empty tensors launched a zero-sized grid before the `empty_launch` guard. Limits: launch arithmetic, not kernel numerics/round-trip error.

### 31. DeviceMesh peer matrix

[device_mesh.h](/workspace/nova/include/cuda/mesh/device_mesh.h), [device_mesh.cu](/workspace/nova/src/cuda/mesh/device_mesh.cu). Proved peer matrix is n x n, valid self-access is true, out-of-range queries are false, single-device is 1x1, and empty mesh has no entries. Limits: matrix arithmetic, not CUDA device enumeration/P2P queries.

### 32. TimelineVisualizer event pairing

[timeline_visualizer.h](/workspace/nova/include/cuda/tools/timeline_visualizer.h). Proved active/event counts never negative, end cannot underflow, clear resets both, and nested begin/begin/end/end yields active=0, events=2. Limits: flags/counts, not NVTX/CUDA events or export ordering.

### 33. streaming-cache importance eviction ordering

[streaming_cache_manager.cpp](/workspace/nova/src/cuda/memory/streaming_cache_manager.cpp). Proved lowest importance then lowest sequence id is selected first, equal weights use deterministic id order, an unweighted candidate defaults to 1.0, and eviction stops only after freeing the requested blocks (or allocator fallback). Limits: ordering arithmetic, not allocator free/eviction side effects.

### 34. NcclContext lifecycle

[nccl_context.h](/workspace/nova/include/cuda/nccl/nccl_context.h), [nccl_context.cpp](/workspace/nova/src/cuda/nccl/nccl_context.cpp). Proved successful initialize sets initialized, failed initialize stays uninitialized, shutdown clears initialized/rank, and rank is -1 or in [0,8). Limits: flags/rank arithmetic, not NCCL communicator creation or failure cleanup.

### 35. MemoryPool defragmentation

[memory_pool.cpp](/workspace/nova/src/memory/memory_pool.cpp#L349-L400). Proved defrag is a no-op while allocations are live, shrunken block size equals high_water, and total_available is recomputed from block sizes. Historical: the old `offset>0` loop never reclaimed despite high_water (`eb4937c`/`19f0481`); fixed uses high_water. Limits: block-size arithmetic, not cudaMalloc/memcpy or pointer stability across live allocations.

### 36. DeviceMesh init lifecycle

[device_mesh.cu](/workspace/nova/src/cuda/mesh/device_mesh.cu#L78-L112). Proved initialize is idempotent (CAS), initialized count is at least one, and repeated initialize does not rebuild counts. No stream/event creation API exists in `device_mesh.h/.cu`; this covers init/lifecycle only, not stream/event pairing. Limits: flags/count arithmetic, not CUDA enumeration/atomic scheduling.

### 37. CublasContext handle ownership

[cublas_context.h](/workspace/nova/include/cuda/device/cublas_context.h#L17-L53). Proved a live handle is destroyed at most once, failed construction leaves no live handle, and normal construct/destroy frees exactly once. No workspace API exists here; workspace/lifetime is the handle only. Limits: ownership flags, not cuBLAS calls.

### 38. PriorityStreamPool lifecycle

[priority_stream.cu](/workspace/nova/src/cuda/production/priority_stream.cu#L61-L126). Proved stored streams never exceed 2*pool_size, cleanup empties all pools, and cleanup is idempotent when empty. Historical: duplicate release stored a handle twice and cleanup destroyed it twice; fixed deduplicates. Limits: count flags, not CUDA stream priorities or synchronization; High maps to MAX_PRIORITY=0 (not enum +1).

### 39. memory metrics snapshots

[memory_metrics.h](/workspace/nova/include/cuda/performance/memory_metrics.h). A transition system: a successful sample sets `used=total-available` and utilization from `used/total`; a failed `cudaMemGetInfo` sets an error state and returns no snapshot (the source throws via `CUDA_CHECK`; there is no previous-snapshot return). Zero total is **not** counted as a proof: the C++ has no zero guard, but Z3 real division by zero is not a C++ NaN model, so it is listed only as an arithmetic limitation. Limits: integer/real snapshots, not cudaMemGetInfo.

### 40. DeviceHealthMonitor threshold states

[memory_error_handler.cpp](/workspace/nova/src/cuda/memory_error/memory_error_handler.cpp#L91-L107). A transition system with source defaults 0.9/0.95: a valid configure stores 0<=warning<critical<=1, an invalid pair follows the setter throw branch (error state, previous defaults kept; witness, not a guard UNSAT), an observed utilization sets Healthy/Warning/Critical and `healthy = u<critical`; a warning witness covers 0.8 with 0.7/0.9, and a historical inverted-threshold trace covers pre-`f41524d`. Limits: threshold state, not monitor threads or health-cache timing.

### 41. MultiNodeContext config/failure cleanup

[multi_node_context.cpp](/workspace/nova/src/cuda/multinode/multi_node_context.cpp#L87-L150). Proved accepted configs have positive node count and in-range ranks, failed init releases streams and stays uninitialized, and success leaves two streams. Historical: zero local_size aborted on integer division; fixed validates. Witness: failure then retry initializes. Limits: flags/counts, not NCCL/stream creation.

### 42. StreamingCacheManager prefetch queue

[streaming_cache_manager.cpp](/workspace/nova/src/cuda/memory/streaming_cache_manager.cpp#L23-L70). Proved prefetch clamps to 1..prefetch_ahead_blocks, sync drains queued requests, and async eviction triggers below a 10% free ratio. Model-level finding: duplicate sequence-id prefetches are not coalesced, and the pending queue is unbounded. Limits: queue counts, not allocation timing or allocator side effects.

### 43. MemoryOptimizer gradient accumulation

[memory_optimizer.cpp](/workspace/nova/src/cuda/memory_opt/memory_optimizer.cpp#L134-L207). A real transition system: `max_steps=0` is a modelled throw/error transition with no constructed object (witness, not a guard tautology); every add increments count/sum; changing step does not reset; reset clears and restores step 0; `check_ready` runs the source readiness predicate at max_steps=2. Historical old-reset variant is a concrete 4-add trace (sum 4, fixed 10). Limits: scalar integer sum, not float buffers or CUDA kernels.

### 44. CheckpointCompressor copy/ratio

[memory_optimizer.cpp](/workspace/nova/src/cuda/memory_opt/memory_optimizer.cpp#L39-L131). A transition system over original/compressed totals: copy writes exactly input, codec writes its reported compressed size (no `compressed <= input` assumption), refusal writes 0 and counts original bytes but leaves the previous ratio unchanged because `record()` is not called; witnesses cover both success ratio 8/6 = 4/3 and refusal keeping ratio 1. Limits: counts only, not zstd codec error fallback, checkpoint IO or float buffers; a build without a backend has ratio 1.0.

### 45. BeamSearch config/stopping

[beam_search.cpp](/workspace/nova/src/cuda/inference/beam_search.cpp#L359-L446), [beam_search.h](/workspace/nova/include/cuda/inference/beam_search.h#L20-L48). Proved live hypotheses never exceed max_beams, decode iterations are max_length-prompt_length, and finished beams/KV forks stay within budget. Historical: max_beams=0 returned an empty result as if search ran; fixed validates >=1. Limits: counts/arithmetic, not logits or block-manager fork side effects.

### 46. TopK/TopP sampling bounds

[beam_search.cpp](/workspace/nova/src/cuda/inference/beam_search.cpp#L15-L160). Proved effective top-k is 1..vocab, top_p accepts exactly (0,1], and top_p=1 keeps all k while p<1 keeps a prefix. Historical: temperature=0 divided logits by zero/NaN; fixed requires positive. Limits: truncation arithmetic, not RNG/softmax numerics or tie handling.

## How the queries work

`formal/bmc.py` is a small bounded-model-checking core. A `TransitionSystem` is
a fixed set of typed variables plus actions with guards and effects.
`symbolic_path(system, depth)` creates states `s0..sN` with a fresh action
selector and fresh action parameters per step, constrains each step to an
enabled action, and builds the transition relation.

- A **proof** query asserts `preconditions AND steps AND NOT(invariant)` where the
  invariant is checked at every step. `unsat` = no reachable violation within
  the bound. This is how all "proof" rows are produced.
- A **reachability** query asserts `preconditions AND steps AND predicate` at
  some step. `unsat` proves the predicate unreachable (balanced-count checks);
  `sat` yields a trace.
- A **concrete run** fixes the action and parameters of every step, asserts every
  guard, and pins the final state. It produces the counterexample and witness
  traces above.
- A **sanity** check runs the *same proof query* against a deliberately broken
  model and requires SAT. There are thirty: pre-fix preemption, off-by-one
  preemption, off-by-one retry bound, refusal-incrementing accounting, pre-fix
  parent propagation, prefix-off double free, prefix reference-count ordering,
  old constant-value fragmentation, MemoryPool rewind and MemoryPool
  caller-size, Scheduler static batching, Scheduler token progression,
  BlockManager slot bookkeeping, BlockManager block-table publication, the old
  StreamingCache eviction path, pre-fix defragment (capacity invariant),
  pre-fix clear (post-clear zero state), pre-fix destructor (termination),
  unguarded pool self move (live allocation freed), pre-fix pool move (transfer
  invariant), unguarded pool self move (no-op invariant), pre-fix
  `Buffer::resize` (failed-resize invariant), unguarded Buffer self move
  (buffer freed), unguarded Buffer self move (no-op invariant), unguarded
  `unique_ptr` self move (block freed), unguarded `unique_ptr` self move
  (no-op invariant), the pre-`c7dc74f` E4M3 subnormal decoder, the old NCCL
  constructor-opened group, the old Timeline clear pid reset and the old
  Timeline clear reset invariant. If any of these came back UNSAT, `verify.py`
  would report a harness failure rather than a proof.

Bounds: preemption 8 steps; retry bound/delay and timeout 10 steps; MemoryPool
5 steps; KVCache block counts 6 steps, prefix refcounting 5 steps, fragmentation
scan exactly 4 steps for a 4-block layout; Scheduler batch/token and
BlockManager 6/4 steps; StreamingCache 5 steps; MemoryPool lifecycle and moves,
Buffer and unique_ptr 5 steps; Timeline 6 steps; NCCL group 5 steps; the 1F1B
coverage transcript is exactly 8 steps for K=2,M=2 and the ActivationBuffer
model 5 steps. The FP8 model ranges over all 256 bit patterns; the INT8 and
selection/bubble models are quantifier-free arithmetic over `Real`/`Int` rather
than a step relation. The integer domains of the state machines are otherwise
unbounded; only the number of steps is bounded.

Each lifecycle action also carries its C++ precondition as a guard and its
postcondition as a one-step invariant over `prev_*` ghosts: for example a failed
`Buffer::resize` must leave every field unchanged, and a move must transfer the
source fields while zeroing the source. Proof rows assert those invariants at
every reachable step, so the UNSAT result covers both the safety property and
the stated postcondition.

## Results

Summary from `uv run python verify.py`:

| category                               | passed  | result            |
| -------------------------------------- | ------- | ----------------- |
| bounded safety proofs (UNSAT expected) | 273/273 | all unsat         |
| known counterexamples (SAT expected)   | 83/83   | all sat           |
| reachability / witness checks          | 76/76   | expected verdicts |
| sanity mutants (SAT expected)          | 33/33   | all sat           |
| total                                  | 465/465 | exit 0            |

Known counterexamples and their actual numbers:

| component              | counterexample                    | actual output                                                                                                                                   |
| ---------------------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| preemption             | pre-fix negative extension        | stored budget 15 s -> 2 s, remaining 14 s -> 1 s, `extend(-13s)` returned true                                                                  |
| preemption             | pre-fix direct stored-budget case | stored budget 14 s -> 1 s, remaining 14 s -> 1 s, `extend(-13s)` returned true                                                                  |
| preemption             | fixed replay of the same call     | stored budget 15 s -> 15 s, remaining 14 s -> 14 s, returned false                                                                              |
| retry                  | jittered sleeps are not monotone  | consecutive computed delays 2 ms, sleeps 1 ms then 0 ms (intended full jitter)                                                                  |
| retry                  | historical `calculate_backoff(0)` | attempt 0, base 100 ms, multiplier 2 -> 50 ms, below the base delay                                                                             |
| timeout                | pre-fix parent/child propagation  | t=1 ms: child 4999 ms vs parent 49 ms; t=51 ms: child 4949 ms vs parent 0 ms                                                                    |
| timeout                | fixed replay                      | child deadline capped at 50 ms; t=1 ms both 49 ms; t=51 ms both 0 ms                                                                            |
| memory/pool            | historical rewind bug             | after alloc(16)x3, free(first), alloc(16): two live slots both have offset 32 (commit `1c82384`)                                                |
| memory/pool            | historical caller-size bug        | recorded 32, reported 40 -> model Int **-8**; C++ `size_t` wraps to 2^64-8 (commit `095b7a4`)                                                   |
| memory/kvcache         | historical prefix-off double free | `allocated_blocks = -2`, `free_blocks = 6 > total_blocks = 4`, held = 2                                                                         |
| memory/kvcache         | historical fork-free              | after `free_fork`: `in_use_b = false` while source still holds B; final `allocated = -1`, B pushed twice                                        |
| memory/kvcache         | old fragmentation scan            | layout used/free/free/used: correct largest free run 32 tokens, old reported 16 tokens                                                          |
| inference/sched        | old static batching               | add two requests then compose: batch = 0, pending = 2 (commit `7f300e6`)                                                                        |
| inference/sched        | old token progression             | 3-token sequence after three calls: actual = 0, reported = 1, status Running (commit `30dac2e`)                                                 |
| inference/block        | old slot double-booking           | create slots 0/1, free slot 0, create again -> seq1 and seq2 both slot 1 (commit `db6f447`)                                                     |
| inference/block        | old block-table overrun           | 3-block table published into a 2-block slot (commit `bdacdeb`)                                                                                  |
| memory/stream          | old importance eviction           | free = 0, total = 4, no weights, `evict(1)` frees 0 (commit `c37dbdd`)                                                                          |
| memory/lifecycle       | historical defragment bug         | allocate(1000); defragment() -> available 3096 -> 4096 with real capacity 1000; allocate(3000) accepted with offset 3000 (commit `eb4937c`)     |
| memory/lifecycle       | historical clear bug              | two blocks (3000 + 2000 live), first free fails -> blocks = 2, allocated = 5000, available = 3192, freed = 0 (commit `9cb64ae`)                 |
| memory/lifecycle       | historical destructor bug         | one block, failing `cudaFree` in `~MemoryPool()` -> model error 2 = terminate (commit `9cb64ae`)                                                |
| memory/move            | historical move bug               | moved pool: hits 1 -> 0, misses 1 -> 0, peak 3000 -> 0, throw flag false -> true; source keeps hits/misses/peak (commit `637c020`)              |
| memory/buffer          | historical resize bug             | allocate(16), failed resize(4096): size reports 4096 while block 1 is already freed; destructor frees it again -> faults = 1 (commit `1482b8a`) |
| quantize/fp8           | historical E5M2 subnormal decode  | pre-`a9999f2`: `0x01` -> 3.81469727e-05; current 1.52587891e-05 (2^-16)                                                                         |
| quantize/fp8           | historical E5M2 subnormal encode  | pre-`a9999f2`: `2^-16` -> bits 0x10; current source emits 0x01                                                                                  |
| quantize/int8          | historical asymmetric dequantize  | v=0, scale=1/254, zp=1/2: q=-127, fixed=0, old `(q+zp)*scale` = -0.498031                                                                       |
| pipeline               | historical bubble M=0             | K=2, M=0 -> old `bubble_overhead_percent` = 100% (commit `8ae64c7`)                                                                             |
| pipeline               | historical bubble K=-2            | K=-2, M=8 -> old bubble = 0% while run() does no work and marks completed (commit `8ae64c7`)                                                    |
| pipeline               | historical 1F1B dropped work      | K=2, M=2: old coverage 2/4 forward and 1/4 backward pairs vs 4/4 and 4/4 fixed (commit `8638fcc`)                                               |
| pipeline               | historical activation leak        | failed second cudaMalloc: old leaves ping allocated (1 live) vs 0 after cleanup (commit `cef01b8`)                                              |
| pipeline               | historical gap averaging          | three-slot scenario: profiles 10/10 ms with one gap -> old mean 6.667 ms (20/3), current 10 ms (commit `8ae64c7`)                               |
| nccl/topology          | historical allgather Ring         | 32 MiB+1 with 9 workers: old allgather Ring, current heuristic Tree (topology_map.cpp:351-368)                                                  |
| nccl/topology          | historical NIC preference         | nic0 Ethernet 10 Gb/s, nic1 RDMA with no speed: old selected nic0; fixed selects nic1 (topology_map.cpp:96-143)                                 |
| nccl/topology          | historical communicator counts    | 3 ranks / 2 local / 2 hosts: old (intra,inter,nodes)=(1,1,1), fixed (2,1,2)                                                                     |
| nccl/topology          | historical open NCCL group        | no-NCCL execute: old depth 1 and executed=true after the early return; fixed depth 0 (nccl_group.cpp:15-33)                                     |
| observability/timeline | historical E records              | two nested pairs: old events=2, B=0, E=2, X=0; fixed X=2 (commit `185ce21`)                                                                     |
| observability/timeline | historical zero-duration          | record_event(dur=0) then export: old omits `dur`; fixed writes dur=0 (commit `4b75ac7`)                                                         |
| quantize/calib         | historical MSE zero-range         | range 0, constant 3: old search had no candidate and kept best_scale 1.0f; fixed bound max(0,3)=3 (commit `88416d2`)                            |
| quantize/calib         | historical percentile bounds      | percentiles -10 and 150 were accepted; fixed rejects both at construction (commit `6ef1285`)                                                    |
| quantize/calib         | historical channel_dim OOB        | rank 2 with channel_dim 2 read past shape; fixed checks 0 <= channel_dim < rank (commit `2f07ae6`)                                              |
| quantize/calib         | historical inner overflow         | {2,100000,100000}: inner product 20,000,000,000 > INT_MAX, narrowed int stride; fixed throws (commit `afb9c34`)                                 |
| quantize/calib         | historical empty input            | 0 samples: old returned a plausible scale 0.00787; fixed throws (commit `9b78f6d`)                                                              |
| autotuner              | historical FLT_MAX sentinel       | measure_iterations=0 / empty candidates: old best_time stayed 3.40282e+38; fixed guard throws                                                   |
| autotuner              | model-level duplicate candidate   | block_sizes [128,128], grid_sizes [64]: two visits for one distinct pair; not deduplicated, best result unaffected                              |
| autotuner              | historical damaged cache          | block_size=abc / time_ms=nan: old constructor threw / kept NaN; fixed skips fields and keeps 256/64 (commit `d8740c4`)                          |
| checkpoint             | historical huge prefix            | actual blob 9 bytes (1 payload), declared prefix 2^63 trusted for allocation; fixed requires declared == actual-8 (commit `35abd24`)            |
| checkpoint             | historical empty manifest         | zero tensors -> old memcpy(nonnull, null, 0) UB; fixed skips the copy when the vector is empty (commit `35555f0`)                               |
| checkpoint             | historical missing checksums      | checksums present but payload hash differs: old load accepted; fixed rejects (commit `91a4c76`)                                                 |
| graph/bfs+pr           | historical one-level BFS          | K=path 0->1->2->3: old level=1, visited=2, dist2/dist3=-1; fixed level=3, visited=4 (commit `2befaba`)                                          |
| graph/bfs+pr           | historical PageRank validation    | damping=1, tolerance=0, max_iterations=0 accepted; fixed throws (commit `410385f`)                                                              |
| graph/bfs+pr           | historical delta-vs-itself        | old `compute_pagerank_delta(ranks,ranks)` returned 0 and converged in 1 iteration regardless of graph (commit `2befaba`)                        |
| graph/bfs+pr           | historical rank_at OOB            | num_vertices=4, rank_at(4) read past the array; fixed throws (commit `7cb28e6`)                                                                 |
| comm/recovery          | historical delay order            | old clamp-before-jitter: 500ms max, 400ms base, attempt6 -> up to 750ms; fixed grow-clamp-subtract -> <=500ms                                   |
| production/graph-exec  | historical recapture launch       | pre-`f37d3cc`: end_capture left instantiated true with exec null; launch reached with exec_live=false                                           |
| production/graph-exec  | historical graph leak             | old second `end_capture` leaked the previous graph: leaked_graphs=1, graphs_freed=0; fixed frees it (commit `43e730d`)                          |
| production/graph-exec  | historical parameter bound        | old `update_param(64)` grew params_count to 65 > MAX_PARAMS=64; fixed throws (commit `bc63bda`)                                                 |
| memory_error           | historical threshold order        | warning=0.9 >= critical=0.2 accepted; warning band unreachable; fixed throws (commit `f41524d`)                                                 |
| memory_error           | historical zero interval          | check_interval=0 accepted -> monitor busy-polls; fixed rejects <=0 (commit `f41524d`)                                                           |
| memory_error           | historical unmeasured health      | ids -1/8/99 never measured: old is_device_healthy -> true, get_health -> Unknown; fixed false (commit `4bae3e2`)                                |
| optimizer              | historical step 0 NaN             | step=0 -> 1-beta1^0 = 0 and NaN parameters; fixed rejects step<1 (commit `d8a6e29`)                                                             |
| optimizer              | historical double bias correction | beta1=0.9 step1: correct factor 0.1, old squared 0.01; old first step 0.968377 vs textbook 0.9 (commit `a56a31d`)                               |
| optimizer              | historical stale moment tail      | capacity=8, restore n=4 overwrote half and left a stale tail; fixed throws (optimizers.cpp:133-137)                                             |
| optimizer              | historical resume step            | checkpoint after step 10 resumed at 10 instead of 11; step counter is not stored and the last bias exponent repeats                             |
| observability/stats    | historical DBL_MAX sentinel       | unknown/untimed kernel min_time_us=1.797e308 beside zero samples; fixed min 0 (`729129b`/`1ca9c00`)                                             |
| observability/stats    | model-level zero duration         | positive bytes with elapsed_ms=0 divides by zero in the bandwidth formula; unguarded                                                            |
| observability/stats    | historical DDR factor             | peak omitted the x2 DDR factor, reporting 968.5 instead of 2039 GB/s on A100; fixed doubles peak (`cb4b7d1`)                                    |
| distributed/ring       | historical empty shard/NaN        | local_seq=0 launched a zero grid and running_l=0 finalized by 1/0 -> NaN; fixed skips both (`9f3506e`)                                          |
| fft/plan               | historical double->float          | make_fft_plan<double> returned a single-precision R2C plan; fixed selects D2Z (`38f1a67`)                                                       |
| fft/plan               | historical 2D/3D complex          | ComplexToReal/ComplexToComplex rejected at rank 2/3; fixed accepts all types (`3e57b32`)                                                        |
| fft/plan               | model-level size overflow         | nx=ny=nz=INT_MAX pass per-dim checks but size_=INT_MAX^3 overflows size_t                                                                       |
| quantize/activation    | historical empty grid             | n=0 launched a zero-sized grid (invalid configuration); fixed returns before launch                                                             |
Full result table (the same rows printed by `verify.py`):

| component                  | check                                                                                            | kind           | expected | actual | result |
| -------------------------- | ------------------------------------------------------------------------------------------------ | -------------- | -------- | ------ | ------ |
| preemption                 | non-positive extension is refused and changes nothing                                            | proof          | unsat    | unsat  | PASS   |
| preemption                 | positive extension while active adds exactly dt                                                  | proof          | unsat    | unsat  | PASS   |
| preemption                 | only a reset or extend_timeout changes the budget                                                | proof          | unsat    | unsat  | PASS   |
| preemption                 | budget and remaining time are non-negative (given cfg >= 0)                                      | proof          | unsat    | unsat  | PASS   |
| preemption                 | elapsed time only decreases remaining time                                                       | proof          | unsat    | unsat  | PASS   |
| preemption                 | effective request_shutdown resets budget to config                                               | proof          | unsat    | unsat  | PASS   |
| preemption                 | request_shutdown during a round is ignored                                                       | proof          | unsat    | unsat  | PASS   |
| preemption                 | shutdown() during a live round does not reset state                                              | proof          | unsat    | unsat  | PASS   |
| preemption                 | phase stays in the declared ShutdownPhase range                                                  | proof          | unsat    | unsat  | PASS   |
| preemption                 | a requested shutdown reaches Complete                                                            | witness        | sat      | sat    | PASS   |
| preemption                 | pre-fix: extend_timeout(1s - 14s) shrinks 14s to 1s                                              | counterexample | sat      | sat    | PASS   |
| preemption                 | fixed replay: the same call is refused and leaves 14s                                            | counterexample | sat      | sat    | PASS   |
| preemption                 | pre-fix: stored budget 14s shrinks to 1s                                                         | counterexample | sat      | sat    | PASS   |
| preemption                 | sanity: pre-fix model violates the refusal property                                              | sanity         | sat      | sat    | PASS   |
| preemption                 | sanity: off-by-one model violates exact extension                                                | sanity         | sat      | sat    | PASS   |
| error/retry                | attempts never exceed max_attempts                                                               | proof          | unsat    | unsat  | PASS   |
| error/retry                | the loop cannot still be running at the cap                                                      | proof          | unsat    | unsat  | PASS   |
| error/retry                | each executed attempt increments the count by one                                                | proof          | unsat    | unsat  | PASS   |
| error/retry                | an open circuit does not count as an attempt                                                     | proof          | unsat    | unsat  | PASS   |
| error/retry                | execute() resets the attempt count (zero cap exits at once)                                      | proof          | unsat    | unsat  | PASS   |
| error/retry                | a retry loop positive distance to the cap shrinks                                                | proof          | unsat    | unsat  | PASS   |
| error/retry                | no reachable running state has no enabled loop step                                              | reachability   | unsat    | unsat  | PASS   |
| error/retry                | all-failure run stops after max_attempts                                                         | witness        | sat      | sat    | PASS   |
| error/retry                | max_attempts == 0 throws without an attempt                                                      | witness        | sat      | sat    | PASS   |
| error/retry                | computed backoff is non-decreasing between failures                                              | proof          | unsat    | unsat  | PASS   |
| error/retry                | computed backoff respects max_delay                                                              | proof          | unsat    | unsat  | PASS   |
| error/retry                | sleep stays within the jittered delay                                                            | proof          | unsat    | unsat  | PASS   |
| error/retry                | sleep never exceeds max_delay                                                                    | proof          | unsat    | unsat  | PASS   |
| error/retry                | default config sleeps 100/200/400/800 ms                                                         | witness        | sat      | sat    | PASS   |
| error/retry                | known limitation: jittered sleeps are not monotone                                               | counterexample | sat      | sat    | PASS   |
| error/retry                | known historical bug: calculate_backoff(0) returned 50 ms                                        | counterexample | sat      | sat    | PASS   |
| error/retry                | fixed calculate_backoff rejects attempt < 1                                                      | proof          | unsat    | unsat  | PASS   |
| error/retry                | sanity: off-by-one loop exceeds max_attempts                                                     | sanity         | sat      | sat    | PASS   |
| error/timeout              | remaining time never increases as the clock advances                                             | proof          | unsat    | unsat  | PASS   |
| error/timeout              | expired is monotone while the operation stays tracked                                            | proof          | unsat    | unsat  | PASS   |
| error/timeout              | an expired operation reports zero remaining                                                      | proof          | unsat    | unsat  | PASS   |
| error/timeout              | start sets deadline and reports the requested timeout                                            | proof          | unsat    | unsat  | PASS   |
| error/timeout              | the watchdog reports an operation at most once                                                   | proof          | unsat    | unsat  | PASS   |
| error/timeout              | the watchdog reports only expired operations                                                     | proof          | unsat    | unsat  | PASS   |
| error/timeout              | documented boundary: remaining 0 but not expired                                                 | witness        | sat      | sat    | PASS   |
| error/timeout              | a watchdog pass reports the expired operation once                                               | witness        | sat      | sat    | PASS   |
| error/timeout              | active count is non-negative and at most max_concurrent                                          | proof          | unsat    | unsat  | PASS   |
| error/timeout              | count equals accepted starts minus tracked ends                                                  | proof          | unsat    | unsat  | PASS   |
| error/timeout              | next_id stays positive and is returned on acceptance                                             | proof          | unsat    | unsat  | PASS   |
| error/timeout              | a refused start leaves count and id untouched                                                    | proof          | unsat    | unsat  | PASS   |
| error/timeout              | an accepted start increments count and returns the old id                                        | proof          | unsat    | unsat  | PASS   |
| error/timeout              | ending an unknown id is a no-op                                                                  | proof          | unsat    | unsat  | PASS   |
| error/timeout              | balanced start/end pairs return the count to zero                                                | reachability   | unsat    | unsat  | PASS   |
| error/timeout              | three start/end pairs leave active_count() == 0                                                  | witness        | sat      | sat    | PASS   |
| error/timeout              | refusal at the cap does not grow the active count                                                | witness        | sat      | sat    | PASS   |
| error/timeout              | child remaining time never exceeds parent remaining time                                         | proof          | unsat    | unsat  | PASS   |
| error/timeout              | a zero child timeout inherits the parent's remaining time                                        | proof          | unsat    | unsat  | PASS   |
| error/timeout              | parent and child remaining times only decrease                                                   | proof          | unsat    | unsat  | PASS   |
| error/timeout              | an expired parent forces the child to expire too                                                 | proof          | unsat    | unsat  | PASS   |
| error/timeout              | pre-fix: child(5000ms) outlives parent(50ms)                                                     | counterexample | sat      | sat    | PASS   |
| error/timeout              | fixed replay: child is capped at the parent's 50ms                                               | counterexample | sat      | sat    | PASS   |
| error/timeout              | fixed: zero-timeout child inherits 49ms from a 50ms parent                                       | witness        | sat      | sat    | PASS   |
| error/timeout              | sanity: refusal-incrementing model breaks the count bound                                        | sanity         | sat      | sat    | PASS   |
| error/timeout              | sanity: pre-fix model breaks parent propagation                                                  | sanity         | sat      | sat    | PASS   |
| memory/pool                | allocated bytes equal the sum of live allocations                                                | proof          | unsat    | unsat  | PASS   |
| memory/pool                | allocated + available equals the block capacity                                                  | proof          | unsat    | unsat  | PASS   |
| memory/pool                | allocation sizes, offsets and counters stay in range                                             | proof          | unsat    | unsat  | PASS   |
| memory/pool                | every live allocation lies inside an allocated block                                             | proof          | unsat    | unsat  | PASS   |
| memory/pool                | block offsets cover their live allocations                                                       | proof          | unsat    | unsat  | PASS   |
| memory/pool                | live allocations never overlap                                                                   | proof          | unsat    | unsat  | PASS   |
| memory/pool                | releasing everything returns the whole capacity                                                  | proof          | unsat    | unsat  | PASS   |
| memory/pool                | available space is capacity minus live bytes plus holes                                          | proof          | unsat    | unsat  | PASS   |
| memory/pool                | allocate moves exactly the requested bytes                                                       | proof          | unsat    | unsat  | PASS   |
| memory/pool                | deallocate releases the recorded size, not the reported one                                      | proof          | unsat    | unsat  | PASS   |
| memory/pool                | a stale or unknown pointer is a no-op                                                            | proof          | unsat    | unsat  | PASS   |
| memory/pool                | all released: allocated 0, full capacity available                                               | witness        | sat      | sat    | PASS   |
| memory/pool                | double release of an unknown pointer is a no-op                                                  | witness        | sat      | sat    | PASS   |
| memory/pool                | historical rewind bug: two live allocations share a range                                        | counterexample | sat      | sat    | PASS   |
| memory/pool                | sanity: rewind model violates non-overlap                                                        | sanity         | sat      | sat    | PASS   |
| memory/pool                | historical caller-size bug (Int model -8; C++ size_t wraps to 2^64-8)                            | counterexample | sat      | sat    | PASS   |
| memory/pool                | sanity: caller-size model breaks the allocation sum                                              | sanity         | sat      | sat    | PASS   |
| streaming/evict            | lowest importance, then lowest sequence id, is chosen first                                      | proof          | unsat    | unsat  | PASS   |
| streaming/evict            | eviction stops only after freeing the requested blocks                                           | proof          | unsat    | unsat  | PASS   |
| streaming/evict            | equal weights keep a deterministic sequence-id order                                             | proof          | unsat    | unsat  | PASS   |
| streaming/evict            | an unweighted candidate uses the default importance                                              | proof          | unsat    | unsat  | PASS   |
| nccl/context               | successful initialize leaves the context initialized                                             | proof          | unsat    | unsat  | PASS   |
| nccl/context               | failed initialize leaves it uninitialized                                                        | proof          | unsat    | unsat  | PASS   |
| nccl/context               | shutdown clears initialized and rank                                                             | proof          | unsat    | unsat  | PASS   |
| nccl/context               | rank is either -1 or in [0,8)                                                                    | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | allocated + free blocks equals total_blocks                                                      | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | block counters never leave [0, total_blocks]                                                     | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | allocated blocks equal the sequences' held blocks                                                | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | used_memory is allocated_blocks * block_memory_size                                              | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | request and failure counters stay non-negative                                                   | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | a successful allocate moves exactly k blocks                                                     | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | eviction moves exactly one block                                                                 | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | free releases exactly the sequence's blocks (prefix caching on)                                  | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | free of a missing id is a no-op                                                                  | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | a refused oversized request changes no counts                                                    | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | prefix on: second free of a freed sequence is a no-op                                            | witness        | sat      | sat    | PASS   |
| memory/kvcache             | exhaustion: oversized request is refused, counters conserved                                     | witness        | sat      | sat    | PASS   |
| memory/kvcache             | historical pre-8704f06: prefix-off double free exceeds total_blocks                              | counterexample | sat      | sat    | PASS   |
| memory/kvcache             | sanity: historical prefix-off double free breaks the counter bounds                              | sanity         | sat      | sat    | PASS   |
| memory/kvcache             | current prefix-off: second free is a miss and counters stay valid                                | witness        | sat      | sat    | PASS   |
| memory/kvcache             | refcount: allocated + free equals total_blocks                                                   | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | refcount: allocated equals physically in-use blocks                                              | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | refcount: every sequence reference points to an in-use block                                     | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | refcount: free count and free-list pushes are consistent                                         | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | historical pre-8704f06: freeing a fork freed the source's shared block                           | counterexample | sat      | sat    | PASS   |
| memory/kvcache             | sanity: historical refcount model breaks holder validity                                         | sanity         | sat      | sat    | PASS   |
| memory/kvcache             | fragmentation: largest free run matches the block layout                                         | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | fragmentation: num_free_blocks matches the free blocks                                           | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | fragmentation: ratio, average and zero-free case agree                                           | proof          | unsat    | unsat  | PASS   |
| memory/kvcache             | historical fragmentation bug: two free blocks reported as one                                    | counterexample | sat      | sat    | PASS   |
| memory/kvcache             | fixed fragmentation: used/free/free/used reports 32 tokens                                       | witness        | sat      | sat    | PASS   |
| memory/kvcache             | sanity: old fragmentation scan breaks the largest-run invariant                                  | sanity         | sat      | sat    | PASS   |
| inference/sched            | continuous: sequence counters equal the state sets                                               | proof          | unsat    | unsat  | PASS   |
| inference/sched            | continuous: no sequence state skips or is referenced after free                                  | proof          | unsat    | unsat  | PASS   |
| inference/sched            | continuous: batch and pending sets are disjoint and bounded                                      | proof          | unsat    | unsat  | PASS   |
| inference/sched            | continuous: active batch never exceeds max_batch_size                                            | proof          | unsat    | unsat  | PASS   |
| inference/sched            | continuous: completion moves the id out of the batch                                             | proof          | unsat    | unsat  | PASS   |
| inference/sched            | continuous: free removes every scheduler reference                                               | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: sequence counters equal the state sets                                                   | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: no sequence state skips or is referenced after free                                      | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: batch and pending sets are disjoint and bounded                                          | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: active batch never exceeds max_batch_size                                                | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: completion moves the id out of the batch                                                 | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: free removes every scheduler reference                                                   | proof          | unsat    | unsat  | PASS   |
| inference/sched            | static: compose does not grow a non-empty cohort                                                 | proof          | unsat    | unsat  | PASS   |
| inference/sched            | historical static bug: batch stays empty and pending grows                                       | counterexample | sat      | sat    | PASS   |
| inference/sched            | fixed static batching admits its first cohort                                                    | witness        | sat      | sat    | PASS   |
| inference/sched            | continuous batching refills a completed slot                                                     | witness        | sat      | sat    | PASS   |
| inference/sched            | sanity: old static path leaves requests pending                                                  | sanity         | sat      | sat    | PASS   |
| inference/sched            | decode: reported length equals the BlockManager token count                                      | proof          | unsat    | unsat  | PASS   |
| inference/sched            | decode: each token advances by exactly one and stops at max                                      | proof          | unsat    | unsat  | PASS   |
| inference/sched            | sanity: old token path never reaches completion                                                  | sanity         | sat      | sat    | PASS   |
| inference/sched            | historical token bug: 3 calls leave count 0, never finished                                      | counterexample | sat      | sat    | PASS   |
| inference/sched            | fixed decode: 3 tokens finish the sequence                                                       | witness        | sat      | sat    | PASS   |
| inference/block            | live sequences have unique block-table slots                                                     | proof          | unsat    | unsat  | PASS   |
| inference/block            | KV blocks are conserved and never negative                                                       | proof          | unsat    | unsat  | PASS   |
| inference/block            | table length is blocks(num_tokens)..blocks(max_tokens)                                           | proof          | unsat    | unsat  | PASS   |
| inference/block            | a published table fits its GPU slot                                                              | proof          | unsat    | unsat  | PASS   |
| inference/block            | create allocates exactly table blocks                                                            | proof          | unsat    | unsat  | PASS   |
| inference/block            | free returns exactly the sequence's blocks                                                       | proof          | unsat    | unsat  | PASS   |
| inference/block            | append stays within max_tokens                                                                   | proof          | unsat    | unsat  | PASS   |
| inference/block            | freeing everything recovers the slot and KV pools                                                | proof          | unsat    | unsat  | PASS   |
| inference/block            | historical slot bug: create reuses a live block-table slot                                       | counterexample | sat      | sat    | PASS   |
| inference/block            | sanity: old slot counter double-books an index                                                   | sanity         | sat      | sat    | PASS   |
| inference/block            | fixed slot pool reuses the freed index instead of a live one                                     | witness        | sat      | sat    | PASS   |
| inference/block            | historical block-table overrun: 3-block table published into 2-block slot                        | counterexample | sat      | sat    | PASS   |
| inference/block            | sanity: old forward publication breaks the slot bound                                            | sanity         | sat      | sat    | PASS   |
| inference/block            | fixed publication accepts a table that fits its slot                                             | witness        | sat      | sat    | PASS   |
| inference/block            | freeing all sequences restores the slot and KV pools                                             | witness        | sat      | sat    | PASS   |
| memory/stream              | prefetch queue: requests = pending + completed                                                   | proof          | unsat    | unsat  | PASS   |
| memory/stream              | prefetch queue: sync_prefetch drains every pending request                                       | proof          | unsat    | unsat  | PASS   |
| memory/stream              | prefetch queue: disabled prefetch is a no-op                                                     | proof          | unsat    | unsat  | PASS   |
| memory/stream              | queue witness: two prefetches then sync clears the queue                                         | witness        | sat      | sat    | PASS   |
| memory/stream              | eviction: fixed path frees at least the requested blocks                                         | proof          | unsat    | unsat  | PASS   |
| memory/stream              | eviction: fixed path keeps free in [0, total]                                                    | proof          | unsat    | unsat  | PASS   |
| memory/stream              | sanity: old eviction breaks the request guarantee                                                | sanity         | sat      | sat    | PASS   |
| memory/stream              | historical eviction bug: requesting 1 block with no weights frees 0                              | counterexample | sat      | sat    | PASS   |
| memory/stream              | fixed eviction witness: whole-sequence overshoot frees 3 for a 1-block request                   | witness        | sat      | sat    | PASS   |
| memory/stream              | should_evict_async matches free/total < 10%                                                      | proof          | unsat    | unsat  | PASS   |
| memory/stream              | threshold witness: 0/8 free requests eviction                                                    | witness        | sat      | sat    | PASS   |
| memory/lifecycle           | defragment while any allocation is live changes nothing                                          | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | clear zeroes the pool even when a cudaFree fails                                                 | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | release_noexcept zeroes the pool and never reports an error                                      | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | the destructor releases without throwing                                                         | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | the destructor never reaches std::terminate                                                      | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | one owner per block and one owner per allocation                                                 | proof          | unsat    | unsat  | PASS   |
| memory/lifecycle           | clear witness: one block, 3000 live bytes, all counters reset                                    | witness        | sat      | sat    | PASS   |
| memory/lifecycle           | release_noexcept witness: a failing cudaFree still releases every block                          | witness        | sat      | sat    | PASS   |
| memory/lifecycle           | defragment witness: with nothing live it does not reallocate the empty block                     | witness        | sat      | sat    | PASS   |
| memory/lifecycle           | destructor witness: a failing cudaFree in teardown does not terminate                            | witness        | sat      | sat    | PASS   |
| memory/lifecycle           | historical defragment bug: stale pointer and 4096 phantom free bytes in a 1000-byte block        | counterexample | sat      | sat    | PASS   |
| memory/lifecycle           | historical clear bug: the first failing cudaFree leaks the rest and keeps the counters           | counterexample | sat      | sat    | PASS   |
| memory/lifecycle           | historical destructor bug: a failing cudaFree calls std::terminate                               | counterexample | sat      | sat    | PASS   |
| memory/lifecycle           | sanity: pre-fix defragment violates the capacity invariant                                       | sanity         | sat      | sat    | PASS   |
| memory/lifecycle           | sanity: pre-fix clear violates the post-clear zero state                                         | sanity         | sat      | sat    | PASS   |
| memory/lifecycle           | sanity: pre-fix destructor reaches std::terminate                                                | sanity         | sat      | sat    | PASS   |
| memory/move                | move construction transfers the pool and empties the source                                      | proof          | unsat    | unsat  | PASS   |
| memory/move                | move construction releases no block                                                              | proof          | unsat    | unsat  | PASS   |
| memory/move                | move assignment releases the destination once and takes the source                               | proof          | unsat    | unsat  | PASS   |
| memory/move                | every block has one owner or has been released once                                              | proof          | unsat    | unsat  | PASS   |
| memory/move                | self move assignment changes nothing                                                             | proof          | unsat    | unsat  | PASS   |
| memory/move                | the destructor releases only the blocks the pool still owns                                      | proof          | unsat    | unsat  | PASS   |
| memory/move                | move witness: destination owns the 3000 live bytes, deallocates and releases once                | witness        | sat      | sat    | PASS   |
| memory/move                | move assignment witness: the old destination block is released exactly once                      | witness        | sat      | sat    | PASS   |
| memory/move                | moved-from destructor witness: it releases nothing the destination owns                          | witness        | sat      | sat    | PASS   |
| memory/move                | historical move bug: destination reports hits=0 misses=0 peak=0 and the default failure policy   | counterexample | sat      | sat    | PASS   |
| memory/move                | sanity: self move assignment without the guard frees the live allocation                         | sanity         | sat      | sat    | PASS   |
| memory/move                | sanity: pre-fix move violates the transfer invariant                                             | sanity         | sat      | sat    | PASS   |
| memory/move                | sanity: unguarded self move breaks the no-op invariant                                           | sanity         | sat      | sat    | PASS   |
| memory/buffer              | a non-empty buffer owns exactly one live block and an empty buffer owns none                     | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | a failed resize leaves the buffer exactly as it was                                              | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | a successful resize publishes one new live block and releases the old one once                   | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | move construction transfers ownership and releases nothing                                       | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | move assignment releases the destination block once and takes the source                         | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | self move assignment changes nothing                                                             | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | release transfers the block to the caller without freeing it                                     | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | the destructor frees exactly the block the buffer owns                                           | proof          | unsat    | unsat  | PASS   |
| memory/buffer              | failed resize witness: the 16-element buffer survives the exception                              | witness        | sat      | sat    | PASS   |
| memory/buffer              | move witness: construction transfers the block, destruction releases it once                     | witness        | sat      | sat    | PASS   |
| memory/buffer              | release witness: an ignored release leaves the block to the caller                               | witness        | sat      | sat    | PASS   |
| memory/buffer              | historical resize bug: the failed resize frees the old block, then the destructor frees it again | counterexample | sat      | sat    | PASS   |
| memory/buffer              | sanity: self move assignment without the guard frees the buffer                                  | sanity         | sat      | sat    | PASS   |
| memory/buffer              | sanity: pre-fix resize violates the failed-resize invariant                                      | sanity         | sat      | sat    | PASS   |
| memory/buffer              | sanity: unguarded self move breaks the no-op invariant                                           | sanity         | sat      | sat    | PASS   |
| memory/unique              | each non-null pointer owns exactly one live block and a null one owns none                       | proof          | unsat    | unsat  | PASS   |
| memory/unique              | move construction transfers ownership without freeing                                            | proof          | unsat    | unsat  | PASS   |
| memory/unique              | move assignment releases the destination once and takes the source                               | proof          | unsat    | unsat  | PASS   |
| memory/unique              | self move assignment changes nothing                                                             | proof          | unsat    | unsat  | PASS   |
| memory/unique              | release hands the block to the caller without freeing it                                         | proof          | unsat    | unsat  | PASS   |
| memory/unique              | reset frees the old pointer once and owns the new one                                            | proof          | unsat    | unsat  | PASS   |
| memory/unique              | the destructor frees exactly the block the pointer owns                                          | proof          | unsat    | unsat  | PASS   |
| memory/unique              | move witness: ownership survives a move chain and is freed exactly once                          | witness        | sat      | sat    | PASS   |
| memory/unique              | release witness: the caller can complete the hand-off with cudaFree                              | witness        | sat      | sat    | PASS   |
| memory/unique              | release witness: ignoring the returned pointer leaks the block (documented in 70df2f2)           | witness        | sat      | sat    | PASS   |
| memory/unique              | sanity: self move assignment without the guard frees the owned block                             | sanity         | sat      | sat    | PASS   |
| memory/unique              | sanity: unguarded self move breaks the no-op invariant                                           | sanity         | sat      | sat    | PASS   |
| fft/plan                   | all four transform types map to their cuFFT counterpart                                          | proof          | unsat    | unsat  | PASS   |
| fft/plan                   | 1D plan rejects zero and narrows only after the INT_MAX check                                    | proof          | unsat    | unsat  | PASS   |
| fft/plan                   | model-level: 3D size product can exceed size_t                                                   | counterexample | sat      | sat    | PASS   |
| fft/plan                   | 1D rank/batch and element count are consistent                                                   | proof          | unsat    | unsat  | PASS   |
| fft/plan                   | 2D rank/batch and element count are consistent                                                   | proof          | unsat    | unsat  | PASS   |
| fft/plan                   | 3D rank/batch and element count are consistent                                                   | proof          | unsat    | unsat  | PASS   |
| fft/plan                   | historical 38f1a67: double requests returned a float plan                                        | counterexample | sat      | sat    | PASS   |
| fft/plan                   | historical 3e57b32: 2D/3D rejected complex transform types                                       | counterexample | sat      | sat    | PASS   |
| quantize/activation        | empty activation makes no launch; non-empty launches once                                        | proof          | unsat    | unsat  | PASS   |
| quantize/activation        | activation grid covers every element                                                             | proof          | unsat    | unsat  | PASS   |
| quantize/activation        | historical empty tensor launched a zero grid                                                     | counterexample | sat      | sat    | PASS   |
| quantize/activation        | leaky ReLU alpha is passed through unchanged                                                     | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | E4M3 subnormal decode uses the 2^-9 step                                                         | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | E5M2 subnormal 0x01 decodes to 2^-16                                                             | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | historical pre-a9999f2: E5M2 0x01 decoded 2.5x too large                                         | counterexample | sat      | sat    | PASS   |
| quantize/fp8               | historical: pre-c7dc74f E4M3 decoded 0x01 as 0.0087890625                                        | counterexample | sat      | sat    | PASS   |
| quantize/fp8               | special bit patterns decode to +/-inf and NaN                                                    | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | zero and negative zero decode to signed FP zero                                                  | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | E4M3 finite codes stay below 480                                                                 | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | E5M2 finite codes stay below 114688                                                              | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | E4M3 exp_field=15 finite codes exceed MAX_NORMAL                                                 | proof          | unsat    | unsat  | PASS   |
| quantize/fp8               | historical pre-a9999f2: E5M2 subnormal encode sets exponent bits                                 | counterexample | sat      | sat    | PASS   |
| quantize/fp8               | sanity: pre-c7dc74f E4M3 decoder breaks the subnormal spec                                       | sanity         | sat      | sat    | PASS   |
| quantize/int8              | quantized code is clamped to [-127, 127]                                                         | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | in-range values round to within half a scale                                                     | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | out-of-range ratios saturate at the int8 limits                                                  | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | a ratio of zero maps to code zero                                                                | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | ties round to even (__float2int_rn convention)                                                   | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | fixed dequantize is within scale/2 of the input                                                  | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | zero point dequantizes back to the zero point                                                    | proof          | unsat    | unsat  | PASS   |
| quantize/int8              | historical asymmetric dequantize bug: (q+zp)*scale                                               | counterexample | sat      | sat    | PASS   |
| quantize/int8              | fixed asymmetric witness: v=0.25, scale=1/254, zp=0.5                                            | witness        | sat      | sat    | PASS   |
| pipeline                   | valid pipeline counts produce a bubble in [0,100)                                                | proof          | unsat    | unsat  | PASS   |
| pipeline                   | one stage has no bubble                                                                          | proof          | unsat    | unsat  | PASS   |
| pipeline                   | more microbatches never increase the bubble                                                      | proof          | unsat    | unsat  | PASS   |
| pipeline                   | historical 8ae64c7: M=0 reports a 100% bubble                                                    | counterexample | sat      | sat    | PASS   |
| pipeline                   | historical 8ae64c7: K=-2 reports 0% while running nothing                                        | counterexample | sat      | sat    | PASS   |
| pipeline                   | recommended microbatches is at least 4K and 16                                                   | proof          | unsat    | unsat  | PASS   |
| pipeline                   | 1F1B covers every (stage,microbatch) forward and backward                                        | proof          | unsat    | unsat  | PASS   |
| pipeline                   | historical 8638fcc: old 1F1B drops pairs                                                         | counterexample | sat      | sat    | PASS   |
| pipeline                   | fixed 1F1B witness: 4 forward and 4 backward pairs                                               | witness        | sat      | sat    | PASS   |
| pipeline                   | ping/pong buffers are both live or both released                                                 | proof          | unsat    | unsat  | PASS   |
| pipeline                   | double swap returns to ping and destructor frees both                                            | witness        | sat      | sat    | PASS   |
| pipeline                   | historical cef01b8: failed pong allocation leaks ping (transition)                               | counterexample | sat      | sat    | PASS   |
| pipeline                   | historical 8ae64c7: unprofiled gaps were averaged as zero                                        | counterexample | sat      | sat    | PASS   |
| nccl/topology              | allreduce selects CollNet exactly for IB/RDMA >= 64 MiB                                          | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | allreduce selects Tree exactly for >= 32 MiB below CollNet                                       | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | allreduce stays on Ring below 32 MiB                                                             | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | broadcast selects Tree only for >8 ranks and >32 MiB                                             | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | allgather selects Tree only for >8 ranks and >32 MiB                                             | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | historical allgather bug: Ring for 33 MiB with 9 workers                                         | counterexample | sat      | sat    | PASS   |
| nccl/topology              | select_best_nic returns a NIC of minimal preference rank                                         | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | historical NIC bug: RDMA port with no speed loses to 10GbE veth                                  | counterexample | sat      | sat    | PASS   |
| nccl/topology              | communicator split partitions the rank set                                                       | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | historical communicator counts stayed at one                                                     | counterexample | sat      | sat    | PASS   |
| nccl/topology              | group depth is zero on every path                                                                | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | queued operations never run more than once                                                       | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | execute runs the queue once or reports a failure                                                 | proof          | unsat    | unsat  | PASS   |
| nccl/topology              | historical group bug: failed execute leaves depth 1                                              | counterexample | sat      | sat    | PASS   |
| nccl/topology              | fixed group failure still closes the group                                                       | witness        | sat      | sat    | PASS   |
| nccl/topology              | sanity: old group model violates depth zero                                                      | sanity         | sat      | sat    | PASS   |
| nccl/topology              | destructor drains every queued operation once                                                    | witness        | sat      | sat    | PASS   |
| observability/timeline     | record kinds and the open stack agree                                                            | proof          | unsat    | unsat  | PASS   |
| observability/timeline     | fixed exporter emits no E records                                                                | proof          | unsat    | unsat  | PASS   |
| observability/timeline     | end_event closes exactly the top open record                                                     | proof          | unsat    | unsat  | PASS   |
| observability/timeline     | export is a complete snapshot and keeps zero durations                                           | proof          | unsat    | unsat  | PASS   |
| observability/timeline     | clear resets the stack and the process id                                                        | proof          | unsat    | unsat  | PASS   |
| observability/timeline     | nested begin/end pairs become complete records                                                   | witness        | sat      | sat    | PASS   |
| observability/timeline     | historical 185ce21: every record is an unpaired E                                                | counterexample | sat      | sat    | PASS   |
| observability/timeline     | historical 4b75ac7: zero-duration export omits dur                                               | counterexample | sat      | sat    | PASS   |
| observability/timeline     | repeated end with an empty stack is a no-op                                                      | witness        | sat      | sat    | PASS   |
| observability/timeline     | clear restores the real process id                                                               | witness        | sat      | sat    | PASS   |
| observability/timeline     | sanity: old clear keeps the overridden pid                                                       | sanity         | sat      | sat    | PASS   |
| observability/timeline     | sanity: old clear violates the reset invariant                                                   | sanity         | sat      | sat    | PASS   |
| quantize/calib             | calibration scale is positive and at least 1e-6                                                  | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | asymmetric zero point is finite and inside the int8 grid                                         | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | constant symmetric sample round-trips within half a step                                         | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | asymmetric calibration round-trips within half a scale                                           | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | historical 88416d2: zero-range MSE search runs no candidate                                      | counterexample | sat      | sat    | PASS   |
| quantize/calib             | histogram percentile is accepted exactly in (0,100]                                              | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | historical percentile validation bug: -10 and 150 accepted                                       | counterexample | sat      | sat    | PASS   |
| quantize/calib             | historical 2f07ae6: channel_dim 2 accepted for rank 2                                            | counterexample | sat      | sat    | PASS   |
| quantize/calib             | inner extent product is checked against INT_MAX                                                  | proof          | unsat    | unsat  | PASS   |
| quantize/calib             | historical afb9c34: 2x100000x100000 overflows the int stride                                     | counterexample | sat      | sat    | PASS   |
| quantize/calib             | historical 9b78f6d: empty input was accepted                                                     | counterexample | sat      | sat    | PASS   |
| autotuner                  | search best is the minimum measured time, never FLT_MAX                                          | proof          | unsat    | unsat  | PASS   |
| autotuner                  | best time never increases from a measurement                                                     | proof          | unsat    | unsat  | PASS   |
| autotuner                  | historical: zero measurements returned the FLT_MAX sentinel                                      | counterexample | sat      | sat    | PASS   |
| autotuner                  | model-level: duplicate candidate pairs are measured twice                                        | counterexample | sat      | sat    | PASS   |
| autotuner                  | cache load hits exactly when the key was saved                                                   | proof          | unsat    | unsat  | PASS   |
| autotuner                  | cache witness: saved value loads back                                                            | witness        | sat      | sat    | PASS   |
| autotuner                  | cache witness: missing key is a miss                                                             | witness        | sat      | sat    | PASS   |
| autotuner                  | cache witness: overwrite keeps one entry with the new value                                      | witness        | sat      | sat    | PASS   |
| autotuner                  | cache clear removes every entry                                                                  | witness        | sat      | sat    | PASS   |
| autotuner                  | historical d8740c4: malformed cache field threw from constructor                                 | counterexample | sat      | sat    | PASS   |
| inference/sampling         | effective top-k is at most vocab_size and at least 1                                             | proof          | unsat    | unsat  | PASS   |
| inference/sampling         | top_p accepts exactly (0,1]                                                                      | proof          | unsat    | unsat  | PASS   |
| inference/sampling         | historical temperature=0 made probabilities NaN                                                  | counterexample | sat      | sat    | PASS   |
| inference/sampling         | top_p=1 keeps all k candidates; p<1 keeps a prefix                                               | proof          | unsat    | unsat  | PASS   |
| inference/beam             | live hypothesis count never exceeds max_beams                                                    | proof          | unsat    | unsat  | PASS   |
| inference/beam             | decode iterations are max_length-prompt_length                                                   | proof          | unsat    | unsat  | PASS   |
| inference/beam             | historical max_beams=0 returned an empty successful search                                       | counterexample | sat      | sat    | PASS   |
| inference/beam             | finished beams and KV forks stay within beam budget                                              | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | every accepted field range is inside the blob                                                    | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | a length prefix must equal the real payload size                                                 | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | historical 35abd24: a huge declared prefix was trusted                                           | counterexample | sat      | sat    | PASS   |
| checkpoint                 | a truncated tensor record cannot decode                                                          | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | an empty model payload decodes to zero tensors                                                   | witness        | sat      | sat    | PASS   |
| checkpoint                 | historical 35555f0: empty manifest passed null to memcpy                                         | counterexample | sat      | sat    | PASS   |
| checkpoint                 | present checksums must match before a load is accepted                                           | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | historical 91a4c76: missing checksums accepted every payload                                     | counterexample | sat      | sat    | PASS   |
| checkpoint                 | a legacy manifest without checksums is accepted                                                  | witness        | sat      | sat    | PASS   |
| checkpoint                 | manifest line count is five header lines plus checksums                                          | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | a failed decode leaves the caller's maps untouched                                               | proof          | unsat    | unsat  | PASS   |
| checkpoint                 | failed load witness: caller maps keep their old values                                           | witness        | sat      | sat    | PASS   |
| device/cublas              | a live handle is destroyed at most once                                                          | proof          | unsat    | unsat  | PASS   |
| device/cublas              | failed construction leaves no live handle                                                        | proof          | unsat    | unsat  | PASS   |
| device/cublas              | normal construct/destroy frees exactly once                                                      | witness        | sat      | sat    | PASS   |
| production/priority-stream | stored streams never exceed 2*pool_size                                                          | proof          | unsat    | unsat  | PASS   |
| production/priority-stream | cleanup empties every pool and destroys stored streams                                           | proof          | unsat    | unsat  | PASS   |
| production/priority-stream | cleanup is idempotent when pools are empty                                                       | proof          | unsat    | unsat  | PASS   |
| production/priority-stream | historical double-release: duplicate entries cause double destroy                                | counterexample | sat      | sat    | PASS   |
| graph/bfs+pr               | BFS distances stay in [-1, n-1] and visited is bounded                                           | proof          | unsat    | unsat  | PASS   |
| graph/bfs+pr               | BFS completes the four-level path before halting                                                 | proof          | unsat    | unsat  | PASS   |
| graph/bfs+pr               | BFS witness: path 0-1-2-3 gives distances 0/1/2/3                                                | witness        | sat      | sat    | PASS   |
| graph/bfs+pr               | historical 2befaba: old BFS stops after level 1                                                  | counterexample | sat      | sat    | PASS   |
| graph/bfs+pr               | PageRank accepts exactly damping in [0,1), tol>0, max_iter>0                                     | proof          | unsat    | unsat  | PASS   |
| graph/bfs+pr               | historical 410385f: damping=1 accepted without validation                                        | counterexample | sat      | sat    | PASS   |
| graph/bfs+pr               | PageRank runs at most max_iterations updates                                                     | proof          | unsat    | unsat  | PASS   |
| graph/bfs+pr               | historical 2befaba: delta against itself converged in one iteration                              | counterexample | sat      | sat    | PASS   |
| graph/bfs+pr               | a zero-vertex PageRank returns an empty result without iterating                                 | witness        | sat      | sat    | PASS   |
| graph/bfs+pr               | historical 7cb28e6: rank_at accepted the out-of-range index                                      | counterexample | sat      | sat    | PASS   |
| graph/bfs+pr               | top_k clamps the request to the result size                                                      | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | circuit failure count stays non-negative and open time is valid                                  | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | reset closes the circuit and clears failures                                                     | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | window expiry closes the circuit and clears failures                                             | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | five consecutive failures open the circuit                                                       | witness        | sat      | sat    | PASS   |
| comm/recovery              | an open circuit expires after the 60s window                                                     | witness        | sat      | sat    | PASS   |
| comm/recovery              | current retry delay never exceeds max_delay                                                      | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | current retry delay is never negative                                                            | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | historical delay bug: clamp-before-jitter exceeds max_delay                                      | counterexample | sat      | sat    | PASS   |
| comm/recovery              | InvalidArgument and InternalError are permanent                                                  | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | permanent errors are never retried                                                               | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | network errors are transient and recoverable                                                     | proof          | unsat    | unsat  | PASS   |
| comm/recovery              | timeout severity depends on the intermittent detail                                              | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | graph/exec handle-count bookkeeping is consistent (abstraction)                                  | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | end_capture clears instantiated together with exec                                               | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | parameter slots stay within MAX_PARAMS                                                           | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | update_param grows the slot vector exactly to index+1                                            | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | reset clears flags/params and recreates the graph                                                | proof          | unsat    | unsat  | PASS   |
| production/graph-exec      | historical pre-f37d3cc: recapture leaves a launchable instantiated flag                          | counterexample | sat      | sat    | PASS   |
| production/graph-exec      | historical 43e730d: end_capture leaks the previous graph                                         | counterexample | sat      | sat    | PASS   |
| production/graph-exec      | historical bc63bda: update_param(64) grows past MAX_PARAMS                                       | counterexample | sat      | sat    | PASS   |
| production/graph-exec      | capture/instantiate/launch/reset/destruct lifecycle witness                                      | witness        | sat      | sat    | PASS   |
| production/graph-exec      | sanity: old capture end leaks a graph                                                            | sanity         | sat      | sat    | PASS   |
| production/graph-exec      | sanity: historical recapture state breaks the end-capture invariant                              | sanity         | sat      | sat    | PASS   |
| production/graph-exec      | sanity: old parameter path breaks MAX_PARAMS                                                     | sanity         | sat      | sat    | PASS   |
| memory/defrag              | defrag is a no-op while any allocation is live                                                   | proof          | unsat    | unsat  | PASS   |
| memory/defrag              | historical eb4937c: offset>0 loop never reclaimed                                                | counterexample | sat      | sat    | PASS   |
| memory/defrag              | shrunk block size equals high_water used bytes                                                   | proof          | unsat    | unsat  | PASS   |
| memory/defrag              | total_available is recomputed from shrunken block sizes                                          | proof          | unsat    | unsat  | PASS   |
| mesh/lifecycle             | first initialize sets initialized and count                                                      | witness        | sat      | sat    | PASS   |
| mesh/lifecycle             | initialize is idempotent (runs at most once)                                                     | proof          | unsat    | unsat  | PASS   |
| mesh/lifecycle             | initialized device count is at least one                                                         | proof          | unsat    | unsat  | PASS   |
| mesh/lifecycle             | repeated initialize does not rebuild counts                                                      | proof          | unsat    | unsat  | PASS   |
| memory_error               | telemetry counts conserve total = critical + recoverable                                         | proof          | unsat    | unsat  | PASS   |
| memory_error               | at most one error callback is registered                                                         | proof          | unsat    | unsat  | PASS   |
| memory_error               | reset_telemetry clears all error counters                                                        | proof          | unsat    | unsat  | PASS   |
| memory_error               | telemetry witness: critical+warning and callback replace/unregister                              | witness        | sat      | sat    | PASS   |
| memory_error               | health thresholds accept exactly 0 <= warning < critical <= 1                                    | proof          | unsat    | unsat  | PASS   |
| memory_error               | historical f41524d: inverted/zero thresholds were accepted                                       | counterexample | sat      | sat    | PASS   |
| memory_error               | health check interval must be positive                                                           | proof          | unsat    | unsat  | PASS   |
| memory_error               | historical f41524d: zero check interval was accepted                                             | counterexample | sat      | sat    | PASS   |
| memory_error               | unmeasured device is not healthy                                                                 | proof          | unsat    | unsat  | PASS   |
| memory_error               | historical 4bae3e2: unmeasured device reported healthy                                           | counterexample | sat      | sat    | PASS   |
| memory_opt/accum           | constructor throw path: max_steps=0 sets error and constructs no object                          | witness        | sat      | sat    | PASS   |
| memory_opt/accum           | every add increments count and adds its value to the sum                                         | proof          | unsat    | unsat  | PASS   |
| memory_opt/accum           | changing step does not reset the accumulated sum                                                 | proof          | unsat    | unsat  | PASS   |
| memory_opt/accum           | reset clears step/count/sum/has_gradients                                                        | proof          | unsat    | unsat  | PASS   |
| memory_opt/accum           | historical: step-change reset kept only the last gradient                                        | counterexample | sat      | sat    | PASS   |
| memory_opt/accum           | readiness witness: two adds at max_steps=2 are ready                                             | witness        | sat      | sat    | PASS   |
| memory_opt/compression     | copy writes exactly input bytes and updates cumulative original bytes                            | proof          | unsat    | unsat  | PASS   |
| memory_opt/compression     | codec writes its reported size and updates cumulative original bytes                             | proof          | unsat    | unsat  | PASS   |
| memory_opt/compression     | refused compression writes nothing and still counts original bytes                               | proof          | unsat    | unsat  | PASS   |
| memory_opt/compression     | ratio witness: cumulative 8 original / 6 compressed = 4/3                                        | witness        | sat      | sat    | PASS   |
| memory_opt/compression     | refusal keeps the previous ratio (source does not call record)                                   | witness        | sat      | sat    | PASS   |
| memory/metrics             | successful sample sets used=total-available                                                      | proof          | unsat    | unsat  | PASS   |
| memory/metrics             | successful sample computes utilization from used/total                                           | proof          | unsat    | unsat  | PASS   |
| memory/metrics             | failed get_metrics throws and returns no snapshot                                                | witness        | sat      | sat    | PASS   |
| memory/health-thresholds   | invalid threshold path sets error and keeps source defaults                                      | witness        | sat      | sat    | PASS   |
| memory/health-thresholds   | configured thresholds stay inside the warning band                                               | proof          | unsat    | unsat  | PASS   |
| memory/health-thresholds   | observed utilization maps to Healthy/Warning/Critical                                            | proof          | unsat    | unsat  | PASS   |
| memory/health-thresholds   | warning witness: 0.8 maps to Warning, still healthy                                              | witness        | sat      | sat    | PASS   |
| memory/health-thresholds   | historical pre-f41524d: inverted thresholds make Warning unreachable                             | counterexample | sat      | sat    | PASS   |
| multinode/config           | accepted NodeConfig has positive node count and in-range ranks                                   | proof          | unsat    | unsat  | PASS   |
| multinode/config           | historical zero local_size aborted on integer division                                           | counterexample | sat      | sat    | PASS   |
| multinode/config           | initialization is idempotent while initialized                                                   | proof          | unsat    | unsat  | PASS   |
| multinode/config           | failed init releases streams and stays uninitialized                                             | proof          | unsat    | unsat  | PASS   |
| multinode/config           | reset after failure can initialize again                                                         | witness        | sat      | sat    | PASS   |
| memory/prefetch            | prefetch clamp yields 1..prefetch_ahead_blocks                                                   | proof          | unsat    | unsat  | PASS   |
| memory/prefetch            | model-level: duplicate prefetch ids are not coalesced                                            | counterexample | sat      | sat    | PASS   |
| memory/prefetch            | sync removes every queued prefetch                                                               | proof          | unsat    | unsat  | PASS   |
| memory/prefetch            | async eviction triggers below a 10% free ratio                                                   | proof          | unsat    | unsat  | PASS   |
| mesh/device                | peer matrix has exactly n x n entries                                                            | proof          | unsat    | unsat  | PASS   |
| mesh/device                | valid devices can access themselves                                                              | proof          | unsat    | unsat  | PASS   |
| mesh/device                | out-of-range peer queries are false                                                              | proof          | unsat    | unsat  | PASS   |
| mesh/device                | single-device mesh is 1x1 with self access                                                       | proof          | unsat    | unsat  | PASS   |
| mesh/device                | empty mesh has no peer entries                                                                   | proof          | unsat    | unsat  | PASS   |
| tools/timeline             | active/event counts never go negative                                                            | proof          | unsat    | unsat  | PASS   |
| tools/timeline             | each paired begin/end records exactly one event                                                  | proof          | unsat    | unsat  | PASS   |
| tools/timeline             | clear resets active and event counts                                                             | proof          | unsat    | unsat  | PASS   |
| tools/timeline             | nested events pair down to one recorded event each                                               | witness        | sat      | sat    | PASS   |
| optimizer                  | moment capacity never shrinks; copy_to uses the exact capacity                                   | proof          | unsat    | unsat  | PASS   |
| optimizer                  | step rejects 0/negative and grows capacity to n                                                  | proof          | unsat    | unsat  | PASS   |
| optimizer                  | historical d8a6e29: step 0 was accepted and wrote NaN                                            | counterexample | sat      | sat    | PASS   |
| optimizer                  | AdamW bias factor 1-beta^step is in (0,1] for steps 1..5                                         | proof          | unsat    | unsat  | PASS   |
| optimizer                  | historical a56a31d: double bias correction shrinks the step twice                                | counterexample | sat      | sat    | PASS   |
| optimizer                  | a partial moment restore below capacity is rejected                                              | proof          | unsat    | unsat  | PASS   |
| optimizer                  | historical stale-tail restore: n < capacity would leave a stale tail                             | counterexample | sat      | sat    | PASS   |
| optimizer                  | resume must continue the optimizer step at K+1                                                   | proof          | unsat    | unsat  | PASS   |
| optimizer                  | historical wrong resume: continuing at K repeats the last step                                   | counterexample | sat      | sat    | PASS   |
| optimizer                  | moment witness: step grows, copy exact, zero-size reset, larger grow                             | witness        | sat      | sat    | PASS   |
| observability/stats        | kernel stats: min <= avg <= max and total = avg * invocations                                    | proof          | unsat    | unsat  | PASS   |
| observability/stats        | kernel stats witness: zero duration then 10us                                                    | witness        | sat      | sat    | PASS   |
| observability/stats        | historical 729129b/1ca9c00: unknown/untimed kernel leaked DBL_MAX                                | counterexample | sat      | sat    | PASS   |
| observability/stats        | an untimed launch-only entry has no duration                                                     | proof          | unsat    | unsat  | PASS   |
| observability/stats        | non-zero transfer duration gives a non-negative GB/s rate                                        | proof          | unsat    | unsat  | PASS   |
| observability/stats        | model-level: zero elapsed gives a non-finite bandwidth                                           | counterexample | sat      | sat    | PASS   |
| observability/stats        | DDR double-pumping factor doubles the theoretical peak                                           | proof          | unsat    | unsat  | PASS   |
| observability/stats        | historical cb4b7d1: omitting the DDR factor halved peak bandwidth                                | counterexample | sat      | sat    | PASS   |
| observability/stats        | directional peak estimates are non-negative and d2d >= h2d                                       | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | empty shard has zero blocks; non-empty shard at least one                                        | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | block grid covers every local query row                                                          | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | historical 9f3506e: empty-shard init launched a zero grid                                        | counterexample | sat      | sat    | PASS   |
| distributed/ring           | query/key/value sizes divide exactly into local rows                                             | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | three ring steps send twice and finalize once                                                    | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | ring witness: 3 blocks, 2 sends, 1 finalize                                                      | witness        | sat      | sat    | PASS   |
| distributed/ring           | finalize does not divide by a zero normalizer                                                    | proof          | unsat    | unsat  | PASS   |
| distributed/ring           | historical 9f3506e: zero normalizer produced NaN                                                 | counterexample | sat      | sat    | PASS   |
| production/health          | model-level: inject_once arms every subsequent call, not one                                     | counterexample | sat      | sat    | PASS   |
| production/health          | model-level: random probability outside [0,1] is unvalidated                                     | counterexample | sat      | sat    | PASS   |
| production/health          | disabled injector never fires                                                                    | proof          | unsat    | unsat  | PASS   |
| production/health          | reset clears counts and re-enables injection                                                     | proof          | unsat    | unsat  | PASS   |
| production/health          | health snapshot used = total - free                                                              | proof          | unsat    | unsat  | PASS   |
| production/health          | historical 1a01e81: used reported free memory                                                    | counterexample | sat      | sat    | PASS   |
| production/health          | error count increments and reset returns to zero                                                 | proof          | unsat    | unsat  | PASS   |
| production/health          | memory-pressure CAS never exceeds its limit                                                      | proof          | unsat    | unsat  | PASS   |
| async/pinned               | pinned object is either live with size>0 or empty with size 0                                    | proof          | unsat    | unsat  | PASS   |
| async/pinned               | failed reset leaves the object empty (no stale handle)                                           | witness        | sat      | sat    | PASS   |
| async/pinned               | release transfers ownership and empties the wrapper                                              | witness        | sat      | sat    | PASS   |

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
- **MemoryPool bump/accounting scope.** The model has 2 blocks of 64 bytes and 3
  live allocation slots. A pointer is represented by the owning slot, so a stale
  pointer that happens to alias a later allocation (address reuse) is not
  modelled, and first-fit placement is over-approximated by "any block with
  room". `clear()`, `release_noexcept()`, `defragment()`, moves, streams and
  preallocation are covered by the separate lifecycle/move models below; the
  bump model itself does not explore them. The historical `size_t` underflow
  appears as a negative Int, not as `2^64 - n`.
- **MemoryPool lifecycle scope.** The lifecycle model has one pool, two
  4096-byte blocks and two allocation slots. A `cudaFree` failure is a symbolic
  parameter of `clear`, `release_noexcept` and the destructor only; allocation
  failure, preallocation, `allocate_block`'s `push_back` rollback, streams and
  concurrency are not modelled. The move model has two pools with one block and
  two allocations each; moving a pool with more blocks is not explored. The
  pre-fix and fixed `defragment` bodies are transcribed literally, including
  the fact that the fixed body does not update `Block::size`. The self-move
  mutant encodes the libstdc++ behaviour of `std::vector` self-move-assignment
  (source becomes empty); that behaviour is implementation-defined, so the
  no-op proof is stated for the guarded body, which is deterministic.
- **Buffer scope.** The model has two `Buffer` objects and three block ids, and
  erases the element type (sizes are element counts, as in `Buffer<T>`). A
  pointer is a fresh block id, so address reuse and a stale pointer that aliases
  a later allocation are not modelled. Allocation failure is the explicit
  `resize_fail` action rather than an injected CUDA error; `Buffer<void>`,
  `copy_from`/`copy_to` bounds and the `fill` helper are out of scope. The
  historical `resize` replay reproduces the ordering defect and double free,
  not the specific `cudaErrorMemoryAllocation` value.
- **unique_ptr scope.** Same block-table abstraction as the Buffer model, with
  two pointer objects and no element counts. `swap`, `operator bool`,
  `get()` and `reset()` with a pointer obtained from somewhere other than the
  caller (`get()`, an alias) are not modelled; `release()` followed by a
  caller-side free is modelled by the `caller_free` action. The 4 MB-per-run
  leak in commit `70df2f2` is a documentation/usage witness, not a code defect
  found by the model.
- **KVCache scope.** The block-count model has two sequence ids and four blocks;
  `allocate` requires the blocks to be free, while the real allocator evicts
  automatically first, so the model reaches the same counter states through
  explicit `evict_one` steps. Dynamic block sizes, compaction, LRU ordering,
  prefix-cache hashing/lookup, sink separation, GPU memory, concurrency and
  ref-counts beyond the two-sequence case are not modelled. The prefix
  ref-count model has exactly one shared prefix block and one private block; its
  `correct` variant follows the current `free()` body, while `code` is the
  historical pre-`8704f06` ordering.
  The fragmentation scan is fixed to four blocks and integer percentages
  (the C++ ratio is a float; for four blocks the values are exact multiples of
  25%).
- **Historical replays and model-level findings.** The KVCache release traces
  are explicitly pre-`8704f06`; the FP8 E5M2 traces are pre-`a9999f2`; the
  GraphExecutor recapture trace is pre-`f37d3cc`. They come from reading and
  modelling the cited revisions, not from executing the current classes on a
  GPU (GPUs busy). Every replay corresponds to a commit message or an in-tree
  regression test: `8704f06` (KV free), `a9999f2` (E5M2), `f37d3cc`
  (GraphExecutor), `eb4937c` (defragment), `9cb64ae` (destructor/clear),
  `637c020` (move counters), `1482b8a` (Buffer::resize) and `70df2f2`
  (release documentation). The "defragment is a no-op in reachable states"
  observation and the unguarded self-move counterexamples remain model-level;
  they were not reproduced by executing the real classes. The KVCache `free()`
  ordering issues are not covered by the current tests (the prefix-sharing tests call
  `merge_prefix_blocks()` directly), so they should be reproduced with the real
  allocator before being treated as live production defects.
- **Scheduler scope.** 3 sequence ids and a max batch of 2; the pending queue is
  a set rather than FIFO, `Waiting` is never stored by `states_`, `Evicted` is
  only the unseen-id answer, and there is no reset method in the class. Compose
  may choose any admissible Running ids (the code takes the FIFO front) and the
  token model assumes `BlockManager::append_tokens` succeeds. Threads, CUDA
  streams and the actual `forward_batch` launch are out of scope.
- **BlockManager scope.** 2 block-table slots, 3 sequence ids and 4 KV blocks;
  a create whose blocks do not fit the KV pool is disabled rather than modelled
  as a throwing rollback. The normal create-from-`max_tokens` lifecycle makes
  append table growth unreachable, which is what the model checks; slot reuse is
  any free slot rather than the exact LIFO `free_indices_.back()`. The real
  `cudaMemcpyAsync`/event path is not modelled -- the model checks the length
  guard that protects the slot, not device memory.
- **StreamingCache scope.** The queue is a counter; eviction tracks free/
  allocated blocks, not sequence identities or importance ordering, and a fixed
  eviction can overshoot the request because whole sequences are freed. The 10%
  threshold is modelled as `10*free < total` for integer block counts; negative
  `num_tokens_ahead` and the exact float rounding are not modelled.
- **No reset API.** None of `Scheduler`, `BlockManager` or
  `StreamingCacheManager` exposes a `reset()`. The models prove the equivalent
  empty/all-freed recovery instead (counters zero, KV and slot pools restored,
  queue drained); they do not invent a reset transition that the code lacks.
- **FP8 scope.** The finite decoder is modelled with rational arithmetic for all
  256 bit patterns; special values are checked as Z3 floating-point
  `+inf/-inf/NaN/signed zero`. Only the E5M2 historical encoder is modelled
  (`2^-16 -> 0x10`); the E4M3 carry/subnormal encoder history is **not**
  modelled and is not counted as a check. `frexp`, rounding inside `lround`,
  and signaling/quiet NaN payload distinctions are not modelled. The historical
  E5M2 probe output is pre-`a9999f2` and was not rebuilt against current
  headers; it makes no current-source claim.
- **INT8 scope.** The model uses the quantization ratio and exact
  `Real`/`Int` arithmetic; it assumes `scale > 0` (the calibrator's contract) and
  does not model zero/negative scales, float last-bit rounding at a tie,
  `__float2int_rn` overflow behavior, or the histogram/percentile calibrator.
  The calibrated kernel's `[min,max] -> [-127,127]` mapping is documented but
  only its inverse error bound is checked in the shared `QuantizationParams`
  path.
- **Pipeline scope.** The 1F1B/interleaved loops are represented by a K=2,M=2
  transcript (interleaved order is not modelled); ActivationBuffer models the
  live/released ping/pong state and the pong allocation-failure transition; it
  does not model device restore or pointer identity; StageBalance uses Integer/Real values and does
  not model float NaN/Inf or the exact variance formula (its negative-index
  defect is an arithmetic counterexample, not an ASan memory model).
- **NCCL/topology scope.** `from_env()` / `set_nccl_env()` string and list
  parsing is not modelled; NIC selection abstracts names to integer bandwidth
  and the RDMA flag; `NcclGroupHandle` tracks a group-depth variable, queued
  operations and the executed flag, not real NCCL collectives or device errors.
- **Timeline scope.** Records are counts of B/X/E kinds rather than a sequence
  carrying names, timestamps, thread ids or JSON bytes; export ordering is a
  snapshot count, and same-nanosecond begin/end is not modelled beyond `dur=0`.
- **Calibrator scope.** Data is assumed finite (`Real` has no NaN/Inf); the
  histogram kernel, cache file bytes and the exact float `std::round`/overflow
  behavior are not modelled. Empty-input, percentile and per-channel
  counterexamples are arithmetic reproductions of the cited commits, not
  executed C++.
- **Autotuner scope.** Four candidates and two cache keys; timings are exact
  `Real` values, not CUDA event measurements; cache-file string parsing is
  abstracted to the malformed-field counterexample; no threads/timing
  synchronisation. The duplicate-candidate observation is model-level and does
  not change the selected best result.
- **Checkpoint scope.** Checksums are abstract booleans (SHA-256 and collisions
  not modelled); field sizes are integer arithmetic, not serialized bytes; the
  storage backend/file I/O and step-counter/emergency scheduling are not
  re-simulated.
- **Graph scope.** BFS is a fixed four-vertex path graph, not arbitrary graphs or
  the GPU frontier/merge kernels; PageRank checks cover option/iteration
  arithmetic and accessor bounds, not rank values or dangling-sink semantics.
- **Comm-recovery scope.** Bounded state over failures/open/clock, not real
  atomics, mutexes or NCCL calls; retry delay uses exact `Real` arithmetic (no
  integer truncation/RNG distribution); the health-monitor stream loop, thread
  races and callback lifecycle are not modelled.
- **Graph-executor scope.** CUDA graph handles are counted resources; device
  capture, node callbacks, GraphNode/ParameterNode and move assignment are not
  modelled; CUDA-exception cleanup is represented only by reset/destructor
  success paths.
- **memory_error scope.** Counters are integer arithmetic, not atomics;
  mutex/reentrancy, monitor-thread scheduling and real CUDA health queries are
  not modelled; health threshold checks are domain predicates.
- **Optimizer scope.** Bias correction is checked for steps 1..5 (symbolic real
  exponent is outside the fragment); moments are capacity/zero flags, not float
  arrays or device kernels; training loss/accuracy and checkpoint byte IO are
  not modelled.
- **Observability/ring scope.** Counters and shard/step sizes are arithmetic,
  not CUDA events/kernels; zero-elapsed bandwidth is reported as a model-level
  unguarded division; online-softmax numerics are not re-simulated.
- **No liveness/deadlock proof.** The timeout, accounting, memory and inference
  models contain no blocking transitions. The preemption model only has a
  bounded progress witness through explicit worker actions; it does not claim
  that the worker is enabled in every reachable state, and no lock acquisition,
  thread starvation or callback re-entrancy is modelled.
- **No GPU/ctest claims.** This prototype does not run the C++ tests, ctest or
  GPU benchmarks. The line numbers and semantics were verified by reading the
  sources and, for the historical counterexamples, by checking the commit
  message and the existing C++ regression tests
  (`tests/preemption/preemption_handler_test.cpp:456-477` documents the same
  5 s + 10 s mid-shutdown scenario, and `tests/memory_pool_test.cpp:337-405`
  covers the two historical MemoryPool bugs replayed here). The historical
  E5M2 numbers come from `probes/fp8_probe.cpp`, a host-only g++ build of the
  pre-fix header; it is not rebuilt here and makes no current-source claim.

## Files

| File                            | Purpose                                                                                                                                |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `pyproject.toml`                | uv project: `z3-solver` dependency, `ruff`/`ty` dev group, `target-version = "py312"`, `[tool.ty.environment] python-version = "3.12"` |
| `uv.lock`                       | locked interpreter-facing dependency set                                                                                               |
| `verify.py`                     | single entry point; result table, traces, summary, exit status                                                                         |
| `formal/bmc.py`                 | bounded-model-checking core, query helpers, trace rendering                                                                            |
| `formal/preemption.py`          | `ShutdownCoordinator::extend_timeout` model and checks                                                                                 |
| `formal/retry.py`               | `retry_executor` attempt-bound and delay models                                                                                        |
| `formal/timeout_ctx.py`         | `timeout_context` / `timeout_manager` models                                                                                           |
| `formal/memory_pool.py`         | `MemoryPool` bump allocation and accounting models                                                                                     |
| `formal/kv_cache.py`            | `KVCacheAllocator` block counts, ref counts and fragmentation scan                                                                     |
| `formal/inference_scheduler.py` | `Scheduler` sequence/batch/token state machines                                                                                        |
| `formal/inference_block.py`     | `BlockManager` slot and block-table accounting                                                                                         |
| `formal/streaming_cache.py`     | `StreamingCacheManager` prefetch/eviction counters                                                                                     |
| `formal/pool_lifecycle.py`      | `MemoryPool` defragment/clear/release/destructor lifecycle and move ownership models                                                   |
| `formal/ownership.py`           | `Buffer<T>` resize/move/release and `unique_ptr<T>` move/release/reset ownership models                                                |
| `formal/fp8.py`                 | FP8 E4M3/E5M2 decode and branch-level encode models, special values and historical carries                                             |
| `formal/int8_quant.py`          | INT8 round/clamp/dequantize arithmetic and the old asymmetric inverse                                                                  |
| `probes/fp8_probe.cpp`          | host probe that reproduces the E5M2 subnormal findings with the real header                                                            |
| `formal/pipeline.py`            | PipelineScheduler bubble/coverage, ActivationBuffer and StageBalance models                                                            |
| `formal/nccl_topology.py`       | collective/NIC selection, communicator counts and NcclGroupHandle depth                                                                |
| `formal/timeline.py`            | TimelineExporter begin/end/export and clear/reset model                                                                                |
| `formal/calibrator.py`          | MinMax/Histogram/MSE/PerChannel scale, zero-point and shape invariants                                                                 |
| `formal/autotuner.py`           | Autotuner best/min search, cache consistency and malformed-cache history                                                               |
| `formal/checkpoint.py`          | checkpoint manifest/payload bounds, checksums and transactional load                                                                   |
| `formal/graph.py`               | BFS path frontier/level invariants and PageRank options/iteration bounds                                                               |
| `formal/comm_recovery.py`       | comm circuit breaker, retry-delay bounds and error classification                                                                      |
| `formal/graph_executor.py`      | production GraphExecutor ownership, recapture/launch refusal and parameter slots                                                       |
| `formal/memory_error.py`        | memory-error telemetry/callback accounting and health thresholds                                                                       |
| `formal/optimizer.py`           | AdamW step/bias correction and moment checkpoint state                                                                                 |
| `formal/observability.py`       | bandwidth/kernel-stat accounting                                                                                                       |
| `formal/ring_attention.py`      | ring-attention block/step/shard arithmetic                                                                                             |
| `formal/fft_activation.py`      | FFT plan type/size mapping and FP8 activation launch arithmetic                                                                        |
| `formal/memory_defrag_mesh.py`  | MemoryPool defrag accounting and DeviceMesh init lifecycle                                                                             |
| `formal/mesh_timeline.py`       | DeviceMesh peer matrix and TimelineVisualizer event pairing                                                                            |
| `formal/nccl_importance.py`     | importance-ordered eviction and NcclContext lifecycle                                                                                  |
| `formal/production_async.py`    | production error injection/health/pressure and PinnedMemory lifecycle                                                                  |
| `formal/cublas_priority.py`     | CublasContext handle and PriorityStreamPool lifecycle                                                                                  |
| `formal/beam_sampling.py`       | beam stopping/counts and top-k/top-p bounds                                                                                            |
| `formal/memory_opt.py`          | GradientAccumulator and CheckpointCompressor transition models                                                                         |
| `formal/metrics_health.py`      | memory-metrics snapshot and health-threshold transition models                                                                         |
| `formal/multinode_cache.py`     | MultiNode config/failure cleanup and StreamingCache prefetch queue                                                                     |
| `README.md`                     | this document                                                                                                                          |

To re-generate the result table after changing a model, run
`uv run python verify.py`; the table above was copied from its output. The
recorded run took about 59 s on the machine used for this prototype.
