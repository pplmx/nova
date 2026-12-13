"""Bounded models of ``cuda::memory::KVCacheAllocator`` block accounting.

Source of truth (line numbers from the tree at verification time, HEAD 7aee3b5):

* ``include/cuda/memory/kv_cache_allocator.h:37-53`` -- configuration, including
  ``num_blocks`` and ``enable_prefix_caching`` (default true).
* ``include/cuda/memory/kv_cache_allocator.h:55-85`` -- ``KVCacheStats``:
  ``total_blocks``, ``allocated_blocks``, ``free_blocks``, plus fields with no
  writer (documented at :61-73).
* ``include/cuda/memory/kv_cache_allocator.h:284-298`` -- construction: every
  block starts free, ``free_blocks = total_blocks = num_blocks``.
* ``include/cuda/memory/kv_cache_allocator.h:303-343`` -- ``allocate``:
  ceiling-division to blocks, ``evict`` when the free list is short, return {}
  and count ``allocation_failures`` when still short, otherwise pop blocks and
  update ``allocated_blocks`` / ``free_blocks`` / ``used_memory``.
* ``include/cuda/memory/kv_cache_allocator.h:454-497`` -- current ``free()``:
  it erases ``sequence_blocks_`` unconditionally, removes the sequence from
  each block's ``shared_by``, decrements one reference when ``ref_count > 1``
  and otherwise returns the block to the free list. Commit ``8704f06``
  replaced the old merge-then-loop body; ``723c1dc`` fixed the stale
  ``shared_by`` list.
* ``include/cuda/memory/kv_cache_allocator.h:450-482`` -- ``evict`` frees the
  oldest sequence's blocks and updates the counters.
* ``include/cuda/memory/kv_cache_allocator.h:575-582`` -- ``get_stats`` computes
  ``fragmentation_percent = 100 * free / total``.
* ``include/cuda/memory/kv_cache_allocator.h:646-668`` -- ``fork_prefix_blocks``
  increments ``ref_count`` for shared prefix blocks.
* ``include/cuda/memory/kv_cache_allocator.h:670-698`` -- ``merge_prefix_blocks``
  decrements shared ``ref_count`` and erases the sequence entry.
* ``include/cuda/memory/kv_cache_allocator.h:770-814`` -- ``analyze_fragmentation``:
  the number of free blocks is ``free_list_.size()``, ``largest_free_block_size``
  is the largest consecutive run of ``!blocks_[i].in_use`` in tokens, and the
  average is ``num_free * block_size / num_free`` (i.e. the block size when any
  block is free).  Commit ``60b0e20`` documents the old constant-value bug.

Three abstractions are modelled:

1. **block-count allocator** -- two sequence ids, symbolic allocate/evict/free
   order, counters and per-sequence held counts.  Current ``free()`` erases the
   sequence entry unconditionally, so a second free is a miss even with prefix
   caching off.  The pre-``8704f06`` variant that leaves the entry in place is
   retained only as ``historical_prefix_off`` and its double-free trace is
   labelled historical.
2. **prefix reference counting** -- the concrete two-sequence case: the source
   owns a shared prefix block and one private block; a fork shares the prefix.
   Current ``free()`` erases the sequence entry, removes the holder from
   ``shared_by``, decrements one reference and keeps the block in use until the
   last holder releases it.  The ``correct`` variant models that body; the
   ``code`` variant is the pre-``8704f06`` merge-before-loop ordering and its
   trace is labelled historical.
3. **fragmentation scan** -- ``analyze_fragmentation``'s loop over a symbolic
   four-block layout, proving ``largest_free_block_size`` equals the longest
   run of free blocks, plus the free-count/ratio/average fields; the pre-fix
   constant-value implementation is reproduced as a counterexample.

Not modelled: GPU allocation itself, dynamic block sizes (``allocate_with_dynamic_size``),
prefix-cache hashing/lookup, compaction, eviction ordering, ref-counts beyond
the two-sequence case, and concurrent access.  ``allocate(k)`` in the count
model requires the blocks to be free; the real ``allocate`` evicts
automatically first, so callers of this model use explicit ``evict`` steps --
the reachable counter/sequence states are the same after the eviction loop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    concrete_path,
    eval_expr,
    first_violation,
    int_max,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "memory/KVCacheAllocator"

TOTAL_BLOCKS = 4
BLOCK_SIZE_TOKENS = 16
BLOCK_MEMORY_SIZE = 1  # abstract bytes per block, only used for used_memory
PROOF_DEPTH = 6

COUNT_LAST_NONE = 0
COUNT_LAST_ALLOCATE = 1
COUNT_LAST_EVICT = 2
COUNT_LAST_FREE = 3
COUNT_LAST_FREE_MISS = 4
COUNT_LAST_REFUSE = 5

REF_LAST_NONE = 0
REF_LAST_ALLOC_SOURCE = 1
REF_LAST_FORK = 2
REF_LAST_FREE_FORK = 3
REF_LAST_FREE_SOURCE = 4

SCAN_LAST_NONE = 0
SCAN_LAST_SCAN = 1


def held_at(state: State, seq: Any) -> Any:
    return z3.If(seq == 0, state["held0"], state["held1"])


def exists_at(state: State, seq: Any) -> Any:
    return z3.If(seq == 0, state["exists0"], state["exists1"])


def _count_successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_allocated": state["allocated"],
        "prev_free": state["free_blocks"],
        "prev_held0": state["held0"],
        "prev_held1": state["held1"],
        "prev_exists0": state["exists0"],
        "prev_exists1": state["exists1"],
        "prev_requests": state["allocation_requests"],
        "prev_failures": state["allocation_failures"],
    }
    return system.updated(state, **{**ghosts, **updates})


def build_count_system(
    variant: Literal["prefix_on", "prefix_off", "historical_prefix_off"] = "prefix_on",
) -> TransitionSystem:
    system = TransitionSystem(
        name=f"kv_cache_count[{variant}]",
        init={
            "total_blocks": z3.IntVal(TOTAL_BLOCKS),
            "allocated": z3.IntVal(0),
            "free_blocks": z3.IntVal(TOTAL_BLOCKS),
            "held0": z3.IntVal(0),
            "held1": z3.IntVal(0),
            "exists0": z3.BoolVal(False),
            "exists1": z3.BoolVal(False),
            "used_memory": z3.IntVal(0),
            "allocation_requests": z3.IntVal(0),
            "allocation_failures": z3.IntVal(0),
            "last": z3.IntVal(COUNT_LAST_NONE),
            "last_seq": z3.IntVal(-1),
            "last_k": z3.IntVal(0),
            "prev_allocated": z3.IntVal(0),
            "prev_free": z3.IntVal(TOTAL_BLOCKS),
            "prev_held0": z3.IntVal(0),
            "prev_held1": z3.IntVal(0),
            "prev_exists0": z3.BoolVal(False),
            "prev_exists1": z3.BoolVal(False),
            "prev_requests": z3.IntVal(0),
            "prev_failures": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return _count_successor(system, state, **updates)

    def allocate(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        count = params["k"]
        new_allocated = state["allocated"] + count
        return successor(
            state,
            allocated=new_allocated,
            free_blocks=state["free_blocks"] - count,
            held0=z3.If(seq == 0, state["held0"] + count, state["held0"]),
            held1=z3.If(seq == 1, state["held1"] + count, state["held1"]),
            exists0=z3.If(seq == 0, z3.BoolVal(True), state["exists0"]),
            exists1=z3.If(seq == 1, z3.BoolVal(True), state["exists1"]),
            used_memory=new_allocated * BLOCK_MEMORY_SIZE,
            allocation_requests=state["allocation_requests"] + 1,
            last=z3.IntVal(COUNT_LAST_ALLOCATE),
            last_seq=seq,
            last_k=count,
        )

    def evict(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        held_before = held_at(state, seq)
        new_allocated = state["allocated"] - 1
        exhausted = held_before == 1
        return successor(
            state,
            allocated=new_allocated,
            free_blocks=state["free_blocks"] + 1,
            held0=z3.If(seq == 0, state["held0"] - 1, state["held0"]),
            held1=z3.If(seq == 1, state["held1"] - 1, state["held1"]),
            exists0=z3.If(z3.And(seq == 0, exhausted), z3.BoolVal(False), state["exists0"]),
            exists1=z3.If(z3.And(seq == 1, exhausted), z3.BoolVal(False), state["exists1"]),
            used_memory=new_allocated * BLOCK_MEMORY_SIZE,
            last=z3.IntVal(COUNT_LAST_EVICT),
            last_seq=seq,
            last_k=1,
        )

    def free(state: State, params: dict[str, Any]) -> dict[str, Any]:
        seq = params["seq"]
        held_before = held_at(state, seq)
        new_allocated = state["allocated"] - held_before
        # Historical pre-8704f06: the prefix-off path skipped
        # merge_prefix_blocks() and left the sequence entry behind. Current free()
        # erases the entry unconditionally, so clear_entry is true here too.
        clear_entry = variant != "historical_prefix_off"
        return successor(
            state,
            allocated=new_allocated,
            free_blocks=state["free_blocks"] + held_before,
            held0=z3.If(z3.And(seq == 0, clear_entry), z3.IntVal(0), state["held0"]),
            held1=z3.If(z3.And(seq == 1, clear_entry), z3.IntVal(0), state["held1"]),
            exists0=z3.If(z3.And(seq == 0, clear_entry), z3.BoolVal(False), state["exists0"]),
            exists1=z3.If(z3.And(seq == 1, clear_entry), z3.BoolVal(False), state["exists1"]),
            used_memory=new_allocated * BLOCK_MEMORY_SIZE,
            last=z3.IntVal(COUNT_LAST_FREE),
            last_seq=seq,
            last_k=held_before,
        )

    def free_miss(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(COUNT_LAST_FREE_MISS), last_seq=z3.IntVal(-1), last_k=z3.IntVal(0))

    def refuse(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            allocation_failures=state["allocation_failures"] + 1,
            last=z3.IntVal(COUNT_LAST_REFUSE),
            last_seq=params["seq"],
            last_k=params["k"],
        )

    system.add_action(
        "allocate",
        allocate,
        guard=lambda state, params: z3.And(
            params["seq"] >= 0,
            params["seq"] <= 1,
            params["k"] >= 1,
            params["k"] <= state["total_blocks"],
            state["free_blocks"] >= params["k"],
        ),
        params=(("seq", z3.IntSort()), ("k", z3.IntSort())),
    )
    system.add_action(
        "evict_one",
        evict,
        guard=lambda state, params: z3.And(
            params["seq"] >= 0,
            params["seq"] <= 1,
            exists_at(state, params["seq"]),
            held_at(state, params["seq"]) > 0,
        ),
        params=(("seq", z3.IntSort()),),
    )
    system.add_action(
        "free_sequence",
        free,
        guard=lambda state, params: z3.And(
            params["seq"] >= 0,
            params["seq"] <= 1,
            exists_at(state, params["seq"]),
        ),
        params=(("seq", z3.IntSort()),),
    )
    system.add_action("free_missing", free_miss)
    system.add_action(
        "allocate_refused",
        refuse,
        guard=lambda state, params: z3.And(
            params["seq"] >= 0,
            params["seq"] <= 1,
            params["k"] > state["total_blocks"],
            state["free_blocks"] < params["k"],
        ),
        params=(("seq", z3.IntSort()), ("k", z3.IntSort())),
    )
    return system


def count_display(state: State) -> dict[str, Any]:
    return {
        "allocated": state["allocated"],
        "free": state["free_blocks"],
        "held": state["held0"] + state["held1"],
        "req": state["allocation_requests"],
        "fail": state["allocation_failures"],
        "used_mem": state["used_memory"],
    }


def _in_count_bounds(state: State, _step: int) -> Any:
    return z3.And(
        state["allocated"] >= 0,
        state["allocated"] <= state["total_blocks"],
        state["free_blocks"] >= 0,
        state["free_blocks"] <= state["total_blocks"],
        state["total_blocks"] == TOTAL_BLOCKS,
    )


def _inv_count_conservation(state: State, _step: int) -> Any:
    return state["allocated"] + state["free_blocks"] == state["total_blocks"]


def _inv_held_conservation(state: State, _step: int) -> Any:
    return state["allocated"] == state["held0"] + state["held1"]


def _inv_used_memory(state: State, _step: int) -> Any:
    return state["used_memory"] == state["allocated"] * BLOCK_MEMORY_SIZE


def _inv_counters_nonnegative(state: State, _step: int) -> Any:
    return z3.And(state["allocation_requests"] >= 0, state["allocation_failures"] >= 0)


def _inv_allocate_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == COUNT_LAST_ALLOCATE,
        z3.And(
            state["allocated"] == state["prev_allocated"] + state["last_k"],
            state["free_blocks"] == state["prev_free"] - state["last_k"],
            exists_at(state, state["last_seq"]) == z3.BoolVal(True),
            state["allocation_requests"] == state["prev_requests"] + 1,
        ),
    )


def _inv_evict_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == COUNT_LAST_EVICT,
        z3.And(
            state["allocated"] == state["prev_allocated"] - 1,
            state["free_blocks"] == state["prev_free"] + 1,
        ),
    )


def _inv_free_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == COUNT_LAST_FREE,
        z3.And(
            state["allocated"] == state["prev_allocated"] - state["last_k"],
            state["free_blocks"] == state["prev_free"] + state["last_k"],
            held_at(state, state["last_seq"]) == 0,
            exists_at(state, state["last_seq"]) == z3.BoolVal(False),
        ),
    )


def _inv_free_miss_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == COUNT_LAST_FREE_MISS,
        z3.And(
            state["allocated"] == state["prev_allocated"],
            state["free_blocks"] == state["prev_free"],
            state["held0"] == state["prev_held0"],
            state["held1"] == state["prev_held1"],
            state["exists0"] == state["prev_exists0"],
            state["exists1"] == state["prev_exists1"],
        ),
    )


def _inv_refuse_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == COUNT_LAST_REFUSE,
        z3.And(
            state["allocated"] == state["prev_allocated"],
            state["free_blocks"] == state["prev_free"],
            state["held0"] == state["prev_held0"],
            state["held1"] == state["prev_held1"],
            state["allocation_failures"] == state["prev_failures"] + 1,
        ),
    )


def _count_checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_count_system("prefix_on"), PROOF_DEPTH)
    proofs = [
        (
            "allocated + free blocks equals total_blocks",
            _inv_count_conservation,
            "kv_cache_allocator.h:284-298,335-336,443-444,472-473",
        ),
        ("block counters never leave [0, total_blocks]", _in_count_bounds, "kv_cache_allocator.h:303-343,418-482"),
        (
            "allocated blocks equal the sequences' held blocks",
            _inv_held_conservation,
            "kv_cache_allocator.h:228,333,406,426",
        ),
        (
            "used_memory is allocated_blocks * block_memory_size",
            _inv_used_memory,
            "kv_cache_allocator.h:340,413,447,481",
        ),
        (
            "request and failure counters stay non-negative",
            _inv_counters_nonnegative,
            "kv_cache_allocator.h:314-315,339,412",
        ),
        ("a successful allocate moves exactly k blocks", _inv_allocate_step, "kv_cache_allocator.h:321-340"),
        ("eviction moves exactly one block", _inv_evict_step, "kv_cache_allocator.h:450-482"),
        (
            "free releases exactly the sequence's blocks (prefix caching on)",
            _inv_free_step,
            "kv_cache_allocator.h:418-448 + merge at :670-698",
        ),
        ("free of a missing id is a no-op", _inv_free_miss_step, "kv_cache_allocator.h:421-424"),
        ("a refused oversized request changes no counts", _inv_refuse_step, "kv_cache_allocator.h:308-316"),
    ]
    for name, invariant, detail in proofs:
        results.append(
            run_check(
                path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(path, invariant),
                detail=detail,
                display=count_display,
            )
        )

    # Witness: allocate all blocks, then a double free of a missing id is a no-op.
    double_free = concrete_path(
        build_count_system("prefix_on"),
        [
            ("allocate", {"seq": 0, "k": 2}),
            ("free_sequence", {"seq": 0}),
            ("free_missing", {}),
        ],
    )
    results.append(
        run_check(
            double_free,
            component=DESCRIPTION,
            name="prefix on: second free of a freed sequence is a no-op",
            kind="witness",
            expected="sat",
            query=z3.And(
                double_free.states[-1]["allocated"] == 0,
                double_free.states[-1]["free_blocks"] == TOTAL_BLOCKS,
                double_free.states[-1]["last"] == COUNT_LAST_FREE_MISS,
            ),
            detail="free() calls merge_prefix_blocks(), which erases sequence_blocks_",
            display=count_display,
            evidence=lambda model: (
                f"allocated={_state_value(double_free, model, -1, 'allocated')}, "
                f"free={_state_value(double_free, model, -1, 'free_blocks')}"
            ),
        )
    )

    # Exhaustion: an oversized request evicts everything, then is refused.
    exhausted = concrete_path(
        build_count_system("prefix_on"),
        [
            ("allocate", {"seq": 0, "k": 4}),
            ("evict_one", {"seq": 0}),
            ("evict_one", {"seq": 0}),
            ("evict_one", {"seq": 0}),
            ("evict_one", {"seq": 0}),
            ("allocate_refused", {"seq": 1, "k": 5}),
        ],
    )
    results.append(
        run_check(
            exhausted,
            component=DESCRIPTION,
            name="exhaustion: oversized request is refused, counters conserved",
            kind="witness",
            expected="sat",
            query=z3.And(
                exhausted.states[-1]["allocation_failures"] == 1,
                exhausted.states[-1]["allocated"] == 0,
                exhausted.states[-1]["free_blocks"] == TOTAL_BLOCKS,
                exhausted.states[-1]["allocated"] + exhausted.states[-1]["free_blocks"] == TOTAL_BLOCKS,
            ),
            detail="kv_cache_allocator.h:308-316: evict(need), then return {} and count a failure",
            display=count_display,
            evidence=lambda model: (
                f"failures={_state_value(exhausted, model, -1, 'allocation_failures')}, "
                f"allocated={_state_value(exhausted, model, -1, 'allocated')}, "
                f"free={_state_value(exhausted, model, -1, 'free_blocks')}"
            ),
        )
    )

    # Historical pre-8704f06: with prefix caching disabled, free() left the entry.
    stale_path = symbolic_path(build_count_system("historical_prefix_off"), PROOF_DEPTH)
    stale_run = concrete_path(
        build_count_system("historical_prefix_off"),
        [
            ("allocate", {"seq": 0, "k": 2}),
            ("free_sequence", {"seq": 0}),
            ("free_sequence", {"seq": 0}),
        ],
    )
    results.append(
        run_check(
            stale_run,
            component=DESCRIPTION,
            name="historical pre-8704f06: prefix-off double free exceeds total_blocks",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                stale_run.states[-1]["allocated"] == -2,
                stale_run.states[-1]["free_blocks"] == 6,
                stale_run.states[-1]["held0"] == 2,
                stale_run.states[-1]["free_blocks"] > stale_run.states[-1]["total_blocks"],
            ),
            detail="pre-8704f06 prefix-off free left sequence_blocks_; current erases it at :467-468",
            display=count_display,
            evidence=lambda model: (
                f"allocated={_state_value(stale_run, model, -1, 'allocated')}, "
                f"free={_state_value(stale_run, model, -1, 'free_blocks')}, "
                f"total={_state_value(stale_run, model, -1, 'total_blocks')}, "
                f"held={_state_value(stale_run, model, -1, 'held0')}"
            ),
        )
    )
    results.append(
        run_check(
            stale_path,
            component=DESCRIPTION,
            name="sanity: historical prefix-off double free breaks the counter bounds",
            kind="sanity",
            expected="sat",
            query=negated_invariant(stale_path, _in_count_bounds),
            detail="the same bounds proof must reject the pre-8704f06 prefix-off free path",
            display=count_display,
            evidence=lambda model: _violation_evidence(stale_path, model, _in_count_bounds),
        )
    )
    # Current source: free() erases the entry unconditionally, so the second
    # free with prefix caching off is a miss and does not touch counters.
    current_run = concrete_path(
        build_count_system("prefix_off"),
        [
            ("allocate", {"seq": 0, "k": 2}),
            ("free_sequence", {"seq": 0}),
            ("free_missing", {}),
        ],
    )
    results.append(
        run_check(
            current_run,
            component=DESCRIPTION,
            name="current prefix-off: second free is a miss and counters stay valid",
            kind="witness",
            expected="sat",
            query=z3.And(
                current_run.states[-1]["last"] == COUNT_LAST_FREE_MISS,
                current_run.states[-1]["allocated"] == 0,
                current_run.states[-1]["free_blocks"] == TOTAL_BLOCKS,
            ),
            detail="kv_cache_allocator.h:454-468 erases sequence_blocks_ before the loop",
            display=count_display,
            evidence=lambda _model: "current double free is a miss; allocated=0/free=total",
        )
    )
    return results


# ---------------------------------------------------------------------------
# Prefix reference counting: source + fork sharing one prefix block.
# ---------------------------------------------------------------------------


def _ref_successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_allocated": state["allocated"],
        "prev_free": state["free_blocks"],
        "prev_in_use_b": state["in_use_b"],
        "prev_in_use_c": state["in_use_c"],
        "prev_ref_b": state["ref_b"],
        "prev_src_b": state["src_b"],
        "prev_src_c": state["src_c"],
        "prev_fork": state["fork"],
        "prev_pushes": state["b_free_pushes"],
    }
    return system.updated(state, **{**ghosts, **updates})


def build_refcount_system(variant: Literal["correct", "code"] = "code") -> TransitionSystem:
    system = TransitionSystem(
        name=f"kv_prefix_refcount[{variant}]",
        init={
            "total_blocks": z3.IntVal(2),
            "allocated": z3.IntVal(0),
            "free_blocks": z3.IntVal(2),
            "in_use_b": z3.BoolVal(False),
            "in_use_c": z3.BoolVal(False),
            "ref_b": z3.IntVal(0),
            "src_b": z3.BoolVal(False),
            "src_c": z3.BoolVal(False),
            "fork": z3.BoolVal(False),
            "b_free_pushes": z3.IntVal(0),
            "last": z3.IntVal(REF_LAST_NONE),
            "prev_allocated": z3.IntVal(0),
            "prev_free": z3.IntVal(2),
            "prev_in_use_b": z3.BoolVal(False),
            "prev_in_use_c": z3.BoolVal(False),
            "prev_ref_b": z3.IntVal(0),
            "prev_src_b": z3.BoolVal(False),
            "prev_src_c": z3.BoolVal(False),
            "prev_fork": z3.BoolVal(False),
            "prev_pushes": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return _ref_successor(system, state, **updates)

    def allocate_source(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            allocated=z3.IntVal(2),
            free_blocks=z3.IntVal(0),
            in_use_b=z3.BoolVal(True),
            in_use_c=z3.BoolVal(True),
            ref_b=z3.IntVal(1),
            src_b=z3.BoolVal(True),
            src_c=z3.BoolVal(True),
            fork=z3.BoolVal(False),
            b_free_pushes=z3.IntVal(0),
            last=z3.IntVal(REF_LAST_ALLOC_SOURCE),
        )

    def fork(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            ref_b=state["ref_b"] + 1,
            fork=z3.BoolVal(True),
            last=z3.IntVal(REF_LAST_FORK),
        )

    def free_fork(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        pre_ref = state["ref_b"]
        after_ref = z3.If(pre_ref > 1, pre_ref - 1, pre_ref)
        # The code variant checks the post-merge refcount, which is already
        # decremented; the corrected variant frees only a uniquely-owned block.
        frees = pre_ref == 1 if variant == "correct" else after_ref == 1
        return successor(
            state,
            allocated=z3.If(frees, state["allocated"] - 1, state["allocated"]),
            free_blocks=z3.If(frees, state["free_blocks"] + 1, state["free_blocks"]),
            in_use_b=z3.If(frees, z3.BoolVal(False), state["in_use_b"]),
            ref_b=after_ref,
            fork=z3.BoolVal(False),
            b_free_pushes=z3.If(frees, state["b_free_pushes"] + 1, state["b_free_pushes"]),
            last=z3.IntVal(REF_LAST_FREE_FORK),
        )

    def free_source(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        pre_ref = state["ref_b"]
        if variant == "correct":
            # A shared B survives its owner: decrement, do not free. C is unique.
            frees_b = pre_ref == 1
            after_ref = z3.If(pre_ref > 1, pre_ref - 1, pre_ref)
            b_in_use_after = z3.If(frees_b, z3.BoolVal(False), z3.BoolVal(True))
            b_pushes_after = z3.If(frees_b, state["b_free_pushes"] + 1, state["b_free_pushes"])
        else:
            after_ref = z3.If(pre_ref > 1, pre_ref - 1, pre_ref)
            b_in_use_after = z3.BoolVal(False)
            b_pushes_after = state["b_free_pushes"] + 1
        return successor(
            state,
            allocated=state["allocated"] - 1 - z3.If(b_in_use_after == z3.BoolVal(False), z3.IntVal(1), z3.IntVal(0)),
            free_blocks=state["free_blocks"]
            + 1
            + z3.If(b_in_use_after == z3.BoolVal(False), z3.IntVal(1), z3.IntVal(0)),
            in_use_b=b_in_use_after,
            in_use_c=z3.BoolVal(False),
            ref_b=after_ref,
            src_b=z3.BoolVal(False),
            src_c=z3.BoolVal(False),
            b_free_pushes=b_pushes_after,
            last=z3.IntVal(REF_LAST_FREE_SOURCE),
        )

    system.add_action(
        "allocate_source",
        allocate_source,
        guard=lambda state, _params: z3.And(z3.Not(state["src_b"]), z3.Not(state["src_c"]), z3.Not(state["fork"])),
    )
    system.add_action(
        "fork_prefix",
        fork,
        guard=lambda state, _params: z3.And(state["src_b"], z3.Not(state["fork"])),
    )
    system.add_action(
        "free_fork",
        free_fork,
        guard=lambda state, _params: state["fork"],
    )
    system.add_action(
        "free_source",
        free_source,
        guard=lambda state, _params: state["src_b"],
    )
    return system


def ref_display(state: State) -> dict[str, Any]:
    return {
        "allocated": state["allocated"],
        "free": state["free_blocks"],
        "in_use_b": state["in_use_b"],
        "in_use_c": state["in_use_c"],
        "ref_b": state["ref_b"],
        "src_b": state["src_b"],
        "fork": state["fork"],
        "b_pushes": state["b_free_pushes"],
    }


def _inv_ref_conservation(state: State, _step: int) -> Any:
    return state["allocated"] + state["free_blocks"] == state["total_blocks"]


def _inv_ref_allocated_matches_in_use(state: State, _step: int) -> Any:
    return state["allocated"] == z3.If(state["in_use_b"], z3.IntVal(1), z3.IntVal(0)) + z3.If(
        state["in_use_c"], z3.IntVal(1), z3.IntVal(0)
    )


def _inv_ref_holders_in_use(state: State, _step: int) -> Any:
    return z3.And(
        z3.Implies(state["src_b"], state["in_use_b"]),
        z3.Implies(state["src_c"], state["in_use_c"]),
        z3.Implies(state["fork"], state["in_use_b"]),
    )


def _inv_ref_free_count(state: State, _step: int) -> Any:
    expected_free = (
        z3.IntVal(2)
        - z3.If(state["in_use_b"], z3.IntVal(1), z3.IntVal(0))
        - z3.If(state["in_use_c"], z3.IntVal(1), z3.IntVal(0))
    )
    return z3.And(
        state["free_blocks"] == expected_free,
        state["b_free_pushes"] <= 1,
        state["ref_b"] >= 0,
        state["ref_b"] <= 2,
    )


def _ref_checks() -> list[Check]:
    results: list[Check] = []
    correct_path = symbolic_path(build_refcount_system("correct"), 5)
    code_path = symbolic_path(build_refcount_system("code"), 5)

    for name, invariant, detail in [
        ("refcount: allocated + free equals total_blocks", _inv_ref_conservation, "kv_cache_allocator.h:646-698"),
        (
            "refcount: allocated equals physically in-use blocks",
            _inv_ref_allocated_matches_in_use,
            "kv_cache_allocator.h:335-336,443-444",
        ),
        (
            "refcount: every sequence reference points to an in-use block",
            _inv_ref_holders_in_use,
            "kv_cache_allocator.h:432-445",
        ),
        (
            "refcount: free count and free-list pushes are consistent",
            _inv_ref_free_count,
            "kv_cache_allocator.h:441-445",
        ),
    ]:
        results.append(
            run_check(
                correct_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(correct_path, invariant),
                detail=detail,
            )
        )

    # Historical pre-8704f06: the code variant frees the shared block after
    # decrementing its refcount. Current free() is the "correct" variant.
    ref_run = concrete_path(
        build_refcount_system("code"),
        [
            ("allocate_source", {}),
            ("fork_prefix", {}),
            ("free_fork", {}),
            ("free_source", {}),
        ],
    )
    results.append(
        run_check(
            ref_run,
            component=DESCRIPTION,
            name="historical pre-8704f06: freeing a fork freed the source's shared block",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                ref_run.states[3]["in_use_b"] == z3.BoolVal(False),
                ref_run.states[3]["src_b"] == z3.BoolVal(True),
                ref_run.states[-1]["allocated"] == -1,
                ref_run.states[-1]["b_free_pushes"] == 2,
            ),
            detail="pre-8704f06 merge_prefix_blocks() decremented ref_count before the free loop",
            display=ref_display,
            evidence=lambda model: (
                f"after free_fork: in_use_b={_state_value(ref_run, model, 3, 'in_use_b')}, "
                f"src still holds B={_state_value(ref_run, model, 3, 'src_b')}; "
                f"final allocated={_state_value(ref_run, model, -1, 'allocated')}, "
                f"B free-list pushes={_state_value(ref_run, model, -1, 'b_free_pushes')}"
            ),
        )
    )
    results.append(
        run_check(
            code_path,
            component=DESCRIPTION,
            name="sanity: historical refcount model breaks holder validity",
            kind="sanity",
            expected="sat",
            query=negated_invariant(code_path, _inv_ref_holders_in_use),
            detail="the corrected refcount proof must reject the pre-8704f06 free() ordering",
            display=ref_display,
            evidence=lambda model: _ref_violation_evidence(code_path, model),
        )
    )
    return results


# ---------------------------------------------------------------------------
# Fragmentation scan: largest free run, free count, ratio, average.
# ---------------------------------------------------------------------------

SCAN_BLOCKS = 4


def used_at(state: State, index: Any) -> Any:
    return z3.If(
        index == 0,
        state["used0"],
        z3.If(index == 1, state["used1"], z3.If(index == 2, state["used2"], state["used3"])),
    )


def spec_largest_run(state: State) -> Any:
    """Longest consecutive run of free blocks, as an independent specification."""
    spec: Any = z3.IntVal(0)
    for start in range(SCAN_BLOCKS):
        for end in range(start, SCAN_BLOCKS):
            run = z3.And(*[z3.Not(state[f"used{idx}"]) for idx in range(start, end + 1)])
            spec = z3.If(run, int_max(spec, z3.IntVal(end - start + 1)), spec)
    return spec


def free_block_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"used{idx}"], z3.IntVal(0), z3.IntVal(1)) for idx in range(SCAN_BLOCKS)])


def _scan_successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_i": state["i"],
        "prev_current": state["current_run"],
        "prev_largest": state["largest_blocks"],
        "prev_num_free": state["num_free"],
    }
    return system.updated(state, **{**ghosts, **updates})


def build_scan_system(variant: Literal["fixed", "old_constant"] = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"kv_fragmentation_scan[{variant}]",
        init={
            "used0": z3.Bool("layout_used0"),
            "used1": z3.Bool("layout_used1"),
            "used2": z3.Bool("layout_used2"),
            "used3": z3.Bool("layout_used3"),
            "i": z3.IntVal(0),
            "current_run": z3.IntVal(0),
            "largest_blocks": z3.IntVal(0),
            "num_free": z3.IntVal(0),
            "ratio_pct": z3.IntVal(0),
            "avg_tokens": z3.IntVal(0),
            "last": z3.IntVal(SCAN_LAST_NONE),
            "prev_i": z3.IntVal(0),
            "prev_current": z3.IntVal(0),
            "prev_largest": z3.IntVal(0),
            "prev_num_free": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return _scan_successor(system, state, **updates)

    def scan(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        block = state["i"]
        is_free = z3.Not(used_at(state, block))
        new_current = z3.If(is_free, state["current_run"] + 1, z3.IntVal(0))
        if variant == "fixed":
            new_largest = z3.If(
                is_free,
                int_max(state["largest_blocks"], state["current_run"] + 1),
                state["largest_blocks"],
            )
        else:
            # commit 60b0e20: max(largest, block_size) on every iteration.
            new_largest = int_max(state["largest_blocks"], z3.IntVal(1))
        new_num_free = state["num_free"] + z3.If(is_free, z3.IntVal(1), z3.IntVal(0))
        return successor(
            state,
            i=block + 1,
            current_run=new_current,
            largest_blocks=new_largest,
            num_free=new_num_free,
            ratio_pct=z3.If(new_num_free == 0, z3.IntVal(0), z3.IntVal(25) * new_num_free),
            avg_tokens=z3.If(new_num_free == 0, z3.IntVal(0), z3.IntVal(BLOCK_SIZE_TOKENS)),
            last=z3.IntVal(SCAN_LAST_SCAN),
        )

    system.add_action(
        "scan",
        scan,
        guard=lambda state, _params: z3.And(state["i"] >= 0, state["i"] < SCAN_BLOCKS),
    )
    return system


def scan_display(state: State) -> dict[str, Any]:
    return {
        "i": state["i"],
        "used": z3.If(state["used0"], z3.IntVal(1), z3.IntVal(0))
        + z3.If(state["used1"], z3.IntVal(2), z3.IntVal(0))
        + z3.If(state["used2"], z3.IntVal(4), z3.IntVal(0)),
        "current": state["current_run"],
        "largest": state["largest_blocks"],
        "free": state["num_free"],
        "ratio": state["ratio_pct"],
        "avg": state["avg_tokens"],
    }


def _scan_finished(state: State) -> Any:
    return state["i"] == SCAN_BLOCKS


def _inv_scan_largest(state: State, _step: int) -> Any:
    return z3.Implies(
        _scan_finished(state),
        z3.And(
            state["largest_blocks"] == spec_largest_run(state),
            state["largest_blocks"] >= 0,
            state["largest_blocks"] <= state["num_free"],
        ),
    )


def _inv_scan_num_free(state: State, _step: int) -> Any:
    return z3.Implies(
        _scan_finished(state),
        z3.And(
            state["num_free"] == free_block_count(state),
            state["num_free"] >= 0,
            state["num_free"] <= SCAN_BLOCKS,
        ),
    )


def _inv_scan_fields(state: State, _step: int) -> Any:
    return z3.Implies(
        _scan_finished(state),
        z3.And(
            state["ratio_pct"] == z3.IntVal(25) * state["num_free"],
            state["avg_tokens"] == z3.If(state["num_free"] == 0, z3.IntVal(0), z3.IntVal(BLOCK_SIZE_TOKENS)),
            z3.Implies(state["num_free"] == 0, state["largest_blocks"] == 0),
        ),
    )


def _scan_checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_scan_system("fixed"), SCAN_BLOCKS)
    old_path = symbolic_path(build_scan_system("old_constant"), SCAN_BLOCKS)

    for name, invariant, detail in [
        (
            "fragmentation: largest free run matches the block layout",
            _inv_scan_largest,
            "kv_cache_allocator.h:785-806 + commit 60b0e20",
        ),
        (
            "fragmentation: num_free_blocks matches the free blocks",
            _inv_scan_num_free,
            "kv_cache_allocator.h:774-811",
        ),
        (
            "fragmentation: ratio, average and zero-free case agree",
            _inv_scan_fields,
            "kv_cache_allocator.h:776-781,808-811",
        ),
    ]:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=scan_display,
            )
        )

    # Known historical defect 60b0e20: largest_free_block_size was the block size.
    old_run = concrete_path(
        build_scan_system("old_constant"),
        [("scan", {}), ("scan", {}), ("scan", {}), ("scan", {})],
        extra=(
            z3.Bool("layout_used0") == z3.BoolVal(True),
            z3.Bool("layout_used1") == z3.BoolVal(False),
            z3.Bool("layout_used2") == z3.BoolVal(False),
            z3.Bool("layout_used3") == z3.BoolVal(True),
        ),
    )
    results.append(
        run_check(
            old_run,
            component=DESCRIPTION,
            name="historical fragmentation bug: two free blocks reported as one",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["largest_blocks"] == 1,
                spec_largest_run(old_run.states[-1]) == 2,
                old_run.states[-1]["num_free"] == 2,
            ),
            detail="commit 60b0e20: layout used/free/free/used -> correct 32 tokens, old reported 16",
            display=scan_display,
            evidence=lambda model: (
                f"largest_blocks={_state_value(old_run, model, -1, 'largest_blocks')} "
                f"({_state_value(old_run, model, -1, 'largest_blocks') * BLOCK_SIZE_TOKENS} tokens), "
                f"correct={eval_expr(model, spec_largest_run(old_run.states[-1]))} blocks, "
                f"free_blocks={_state_value(old_run, model, -1, 'num_free')}"
            ),
        )
    )

    # Witness for the fixed scan on the same layout.
    fixed_run = concrete_path(
        build_scan_system("fixed"),
        [("scan", {}), ("scan", {}), ("scan", {}), ("scan", {})],
        extra=(
            z3.Bool("layout_used0") == z3.BoolVal(True),
            z3.Bool("layout_used1") == z3.BoolVal(False),
            z3.Bool("layout_used2") == z3.BoolVal(False),
            z3.Bool("layout_used3") == z3.BoolVal(True),
        ),
    )
    results.append(
        run_check(
            fixed_run,
            component=DESCRIPTION,
            name="fixed fragmentation: used/free/free/used reports 32 tokens",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_run.states[-1]["largest_blocks"] == 2,
                fixed_run.states[-1]["num_free"] == 2,
                fixed_run.states[-1]["ratio_pct"] == 50,
            ),
            detail="kv_cache_allocator.h:798-811",
            display=scan_display,
            evidence=lambda model: (
                f"largest={_state_value(fixed_run, model, -1, 'largest_blocks') * BLOCK_SIZE_TOKENS} tokens, "
                f"free={_state_value(fixed_run, model, -1, 'num_free')}, "
                f"ratio={_state_value(fixed_run, model, -1, 'ratio_pct')}%"
            ),
        )
    )
    results.append(
        run_check(
            old_path,
            component=DESCRIPTION,
            name="sanity: old fragmentation scan breaks the largest-run invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_path, _inv_scan_largest),
            detail="the same largest-run proof must reject the constant-value scan",
            display=scan_display,
        )
    )
    return results


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _violation_evidence(
    path: Path,
    model: z3.ModelRef,
    invariant: Callable[[State, int], Any],
) -> str:
    step = first_violation(path, model, invariant)
    state = path.states[step]
    return (
        f"first violation at step {step}: allocated={eval_expr(model, state['allocated'])}, "
        f"free={eval_expr(model, state['free_blocks'])}, "
        f"total={eval_expr(model, state['total_blocks'])}"
    )


def _ref_violation_evidence(path: Path, model: z3.ModelRef) -> str:
    step = first_violation(path, model, _inv_ref_holders_in_use)
    state = path.states[step]
    return (
        f"first violation at step {step}: in_use_b={eval_expr(model, state['in_use_b'])}, "
        f"src_b={eval_expr(model, state['src_b'])}, fork={eval_expr(model, state['fork'])}"
    )


def checks() -> list[Check]:
    return _count_checks() + _ref_checks() + _scan_checks()
