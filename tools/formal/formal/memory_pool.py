"""Bounded model of ``cuda::memory::MemoryPool`` accounting and bump allocation.

Source of truth (line numbers from the tree at verification time, HEAD 7aee3b5):

* ``include/cuda/memory/memory_pool.h:42-43`` -- ``allocate(bytes)`` /
  ``deallocate(ptr, bytes)``.
* ``include/cuda/memory/memory_pool.h:139-157`` -- ``AllocationInfo`` records the
  real ``bytes`` handed out; ``total_allocated_`` / ``total_available_`` are the
  pool-wide counters.
* ``src/memory/memory_pool.cpp:95-120`` -- ``allocate_block`` adds a block,
  fails at ``max_blocks``, and adds ``block_size`` to ``total_available_``.
* ``src/memory/memory_pool.cpp:132-139`` -- first-fit search by
  ``block.size - block.offset >= bytes``.
* ``src/memory/memory_pool.cpp:141-182`` -- ``allocate``: rejects 0 bytes and
  requests larger than a block, obtains a block, records
  ``allocation_map_[result] = {block_idx, stream_id, bytes}``, bumps
  ``block->offset`` by ``bytes``, moves ``bytes`` from available to allocated.
* ``src/memory/memory_pool.cpp:184-252`` -- ``deallocate``: null/unknown
  pointers return; the release uses ``it->second.bytes`` (not the caller's
  ``bytes``); ``total_allocated_`` is clamped at zero; ``offset`` is rewound to
  zero only when the block has no live allocations left.  Commit ``1c82384``
  documents the old unconditional rewind (two live allocations shared memory)
  and ``095b7a4`` documents the old caller-size subtraction (underflow).
* ``src/memory/memory_pool.cpp:254-300`` -- ``clear`` / ``release_noexcept``
  zero both counters and drop every block.

Abstraction: at most 2 blocks of 64 bytes and at most 3 live allocations.  A
pointer is represented by the allocation slot that owns it; a stale/unknown
deallocation is the model's ``miss`` action.  The model may allocate from any
block with room, while the C++ uses first-fit; that is a superset of reachable
placement, so safety proofs still apply (and the concrete traces below use a
valid first-fit placement).  Pointer reuse after a block becomes empty is not
distinguished from a new slot; a stale pointer that happens to alias a later
allocation is outside this abstraction.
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
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "memory/MemoryPool"
BLOCK_SIZE = 64
MAX_BLOCKS = 2
SLOTS = 3
PROOF_DEPTH = 5

LAST_NONE = 0
LAST_ALLOCATE = 1
LAST_DEALLOCATE = 2
LAST_MISS = 3

Variant = Literal["fixed", "buggy_rewind", "caller_size"]


def active_at(state: State, index: Any) -> Any:
    return z3.If(
        index == 0,
        state["active0"],
        z3.If(index == 1, state["active1"], state["active2"]),
    )


def offset_at(state: State, index: Any) -> Any:
    return z3.If(
        index == 0,
        state["offset0"],
        z3.If(index == 1, state["offset1"], z3.IntVal(0)),
    )


def active_count(state: State) -> Any:
    return (
        z3.If(state["active0"], z3.IntVal(1), z3.IntVal(0))
        + z3.If(state["active1"], z3.IntVal(1), z3.IntVal(0))
        + z3.If(state["active2"], z3.IntVal(1), z3.IntVal(0))
    )


def active_bytes(state: State) -> Any:
    return (
        z3.If(state["active0"], state["bytes0"], z3.IntVal(0))
        + z3.If(state["active1"], state["bytes1"], z3.IntVal(0))
        + z3.If(state["active2"], state["bytes2"], z3.IntVal(0))
    )


def active_bytes_in_block(state: State, block: int) -> Any:
    return z3.Sum(
        [
            z3.If(z3.And(state[f"active{slot}"], state[f"block{slot}"] == block), state[f"bytes{slot}"], z3.IntVal(0))
            for slot in range(SLOTS)
        ]
    )


def _successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_total_allocated": state["total_allocated"],
        "prev_total_available": state["total_available"],
        "prev_blocks": state["blocks"],
        "prev_offset0": state["offset0"],
        "prev_offset1": state["offset1"],
        "prev_active0": state["active0"],
        "prev_active1": state["active1"],
        "prev_active2": state["active2"],
    }
    return system.updated(state, **{**ghosts, **updates})


def build_system(variant: Variant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"memory_pool[{variant}]",
        init={
            "blocks": z3.IntVal(0),
            "offset0": z3.IntVal(0),
            "offset1": z3.IntVal(0),
            "active0": z3.BoolVal(False),
            "active1": z3.BoolVal(False),
            "active2": z3.BoolVal(False),
            "block0": z3.IntVal(0),
            "block1": z3.IntVal(0),
            "block2": z3.IntVal(0),
            "off0": z3.IntVal(0),
            "off1": z3.IntVal(0),
            "off2": z3.IntVal(0),
            "bytes0": z3.IntVal(0),
            "bytes1": z3.IntVal(0),
            "bytes2": z3.IntVal(0),
            "total_allocated": z3.IntVal(0),
            "total_available": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
            "last_slot": z3.IntVal(-1),
            "last_block": z3.IntVal(0),
            "last_bytes": z3.IntVal(0),
            "last_reported": z3.IntVal(0),
            "last_created": z3.BoolVal(False),
            "prev_total_allocated": z3.IntVal(0),
            "prev_total_available": z3.IntVal(0),
            "prev_blocks": z3.IntVal(0),
            "prev_offset0": z3.IntVal(0),
            "prev_offset1": z3.IntVal(0),
            "prev_active0": z3.BoolVal(False),
            "prev_active1": z3.BoolVal(False),
            "prev_active2": z3.BoolVal(False),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return _successor(system, state, **updates)

    def allocate(slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            block = params["block"]
            nbytes = params["bytes"]
            created = block == state["blocks"]
            return successor(
                state,
                blocks=z3.If(created, state["blocks"] + 1, state["blocks"]),
                offset0=z3.If(block == 0, state["offset0"] + nbytes, state["offset0"]),
                offset1=z3.If(block == 1, state["offset1"] + nbytes, state["offset1"]),
                **{
                    f"active{slot}": z3.BoolVal(True),
                    f"block{slot}": block,
                    f"off{slot}": offset_at(state, block),
                    f"bytes{slot}": nbytes,
                },
                total_allocated=state["total_allocated"] + nbytes,
                total_available=state["total_available"] + z3.If(created, z3.IntVal(BLOCK_SIZE), z3.IntVal(0)) - nbytes,
                last=z3.IntVal(LAST_ALLOCATE),
                last_slot=z3.IntVal(slot),
                last_block=block,
                last_bytes=nbytes,
                last_reported=z3.IntVal(0),
                last_created=created,
            )

        return action

    def allocate_guard(state: State, params: dict[str, Any]) -> Any:
        block = params["block"]
        nbytes = params["bytes"]
        room_in_existing = z3.And(
            block < state["blocks"],
            offset_at(state, block) + nbytes <= BLOCK_SIZE,
        )
        new_block = z3.And(
            block == state["blocks"],
            state["blocks"] < MAX_BLOCKS,
        )
        return z3.And(
            nbytes >= 1,
            nbytes <= BLOCK_SIZE,
            block >= 0,
            block <= MAX_BLOCKS,
            z3.Or(room_in_existing, new_block),
        )

    def deallocate(slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            other_live = z3.Or(
                *[
                    z3.And(state[f"active{other}"], state[f"block{other}"] == state[f"block{slot}"])
                    for other in range(SLOTS)
                    if other != slot
                ]
            )
            return _deallocate_effect(
                system,
                state,
                slot,
                params,
                other_live=other_live,
                variant=variant,
            )

        return action

    system.add_action(
        "allocate0",
        allocate(0),
        guard=lambda state, params: z3.And(state["active0"] == z3.BoolVal(False), allocate_guard(state, params)),
        params=(("block", z3.IntSort()), ("bytes", z3.IntSort())),
    )
    system.add_action(
        "allocate1",
        allocate(1),
        guard=lambda state, params: z3.And(state["active1"] == z3.BoolVal(False), allocate_guard(state, params)),
        params=(("block", z3.IntSort()), ("bytes", z3.IntSort())),
    )
    system.add_action(
        "allocate2",
        allocate(2),
        guard=lambda state, params: z3.And(state["active2"] == z3.BoolVal(False), allocate_guard(state, params)),
        params=(("block", z3.IntSort()), ("bytes", z3.IntSort())),
    )
    system.add_action(
        "deallocate0",
        deallocate(0),
        guard=lambda state, _params: state["active0"],
        params=(("reported", z3.IntSort()),),
    )
    system.add_action(
        "deallocate1",
        deallocate(1),
        guard=lambda state, _params: state["active1"],
        params=(("reported", z3.IntSort()),),
    )
    system.add_action(
        "deallocate2",
        deallocate(2),
        guard=lambda state, _params: state["active2"],
        params=(("reported", z3.IntSort()),),
    )

    def miss(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_MISS), last_slot=z3.IntVal(-1))

    system.add_action("deallocate_miss", miss)
    return system


def _deallocate_effect(
    system: TransitionSystem,
    state: State,
    slot: int,
    params: dict[str, Any],
    *,
    other_live: Any,
    variant: Variant,
) -> dict[str, Any]:
    block = state[f"block{slot}"]
    recorded = state[f"bytes{slot}"]
    reported = params["reported"]
    released = reported if variant == "caller_size" else recorded

    if variant == "fixed":
        new_offset0 = z3.If(
            block == 0,
            z3.If(z3.Not(other_live), z3.IntVal(0), state["offset0"]),
            state["offset0"],
        )
        new_offset1 = z3.If(
            block == 1,
            z3.If(z3.Not(other_live), z3.IntVal(0), state["offset1"]),
            state["offset1"],
        )
        new_allocated = z3.If(
            state["total_allocated"] >= released,
            state["total_allocated"] - released,
            z3.IntVal(0),
        )
    elif variant == "buggy_rewind":
        # Commit 1c82384's old body: offset -= released unconditionally.
        new_offset0 = z3.If(block == 0, state["offset0"] - released, state["offset0"])
        new_offset1 = z3.If(block == 1, state["offset1"] - released, state["offset1"])
        new_allocated = z3.If(
            state["total_allocated"] >= released,
            state["total_allocated"] - released,
            z3.IntVal(0),
        )
    else:  # caller_size: commit 095b7a4's old body used the caller's byte count.
        new_offset0 = z3.If(block == 0, state["offset0"] - reported, state["offset0"])
        new_offset1 = z3.If(block == 1, state["offset1"] - reported, state["offset1"])
        new_allocated = state["total_allocated"] - reported

    return _successor(
        system,
        state,
        offset0=new_offset0,
        offset1=new_offset1,
        total_allocated=new_allocated,
        total_available=state["total_available"] + released,
        **{
            f"active{slot}": z3.BoolVal(False),
        },
        last=z3.IntVal(LAST_DEALLOCATE),
        last_slot=z3.IntVal(slot),
        last_block=block,
        last_bytes=recorded,
        last_reported=reported,
        last_created=z3.BoolVal(False),
    )


def display(state: State) -> dict[str, Any]:
    return {
        "blocks": state["blocks"],
        "off": state["offset0"],
        "alloc": state["total_allocated"],
        "avail": state["total_available"],
        "live": active_count(state),
        "slots": z3.If(
            state["active0"],
            z3.IntVal(1),
            z3.IntVal(0),
        )
        + z3.If(state["active1"], z3.IntVal(2), z3.IntVal(0))
        + z3.If(state["active2"], z3.IntVal(4), z3.IntVal(0)),
    }


def _inv_allocated_is_sum(state: State, _step: int) -> Any:
    return state["total_allocated"] == active_bytes(state)


def _inv_conservation(state: State, _step: int) -> Any:
    return state["total_allocated"] + state["total_available"] == state["blocks"] * BLOCK_SIZE


def _inv_bounds(state: State, _step: int) -> Any:
    return z3.And(
        state["blocks"] >= 0,
        state["blocks"] <= MAX_BLOCKS,
        state["offset0"] >= 0,
        state["offset0"] <= BLOCK_SIZE,
        state["offset1"] >= 0,
        state["offset1"] <= BLOCK_SIZE,
        state["total_allocated"] >= 0,
        state["total_available"] >= 0,
        state["total_available"] <= state["blocks"] * BLOCK_SIZE,
        z3.Implies(state["blocks"] <= 0, state["offset0"] == 0),
        z3.Implies(state["blocks"] <= 1, state["offset1"] == 0),
    )


def _inv_active_valid(state: State, _step: int) -> Any:
    clauses = []
    for slot in range(SLOTS):
        active = state[f"active{slot}"]
        clauses.append(
            z3.Implies(
                active,
                z3.And(
                    state[f"block{slot}"] >= 0,
                    state[f"block{slot}"] < state["blocks"],
                    state[f"off{slot}"] >= 0,
                    state[f"off{slot}"] + state[f"bytes{slot}"] <= BLOCK_SIZE,
                    state[f"bytes{slot}"] > 0,
                    state[f"bytes{slot}"] <= BLOCK_SIZE,
                ),
            )
        )
    return z3.And(*clauses)


def _inv_offset_covers(state: State, _step: int) -> Any:
    clauses = []
    for block in range(MAX_BLOCKS):
        covered = active_bytes_in_block(state, block)
        offset = state[f"offset{block}"]
        clauses.append(offset >= covered)
        clauses.append(z3.Implies(covered == 0, offset == 0))
    return z3.And(*clauses)


def _inv_no_overlap(state: State, _step: int) -> Any:
    clauses = []
    for first in range(SLOTS):
        for second in range(first + 1, SLOTS):
            same_block = state[f"block{first}"] == state[f"block{second}"]
            overlap = z3.And(
                same_block,
                state[f"off{first}"] < state[f"off{second}"] + state[f"bytes{second}"],
                state[f"off{second}"] < state[f"off{first}"] + state[f"bytes{first}"],
            )
            clauses.append(
                z3.Implies(
                    z3.And(state[f"active{first}"], state[f"active{second}"]),
                    z3.Not(overlap),
                )
            )
    return z3.And(*clauses)


def _inv_all_freed(state: State, _step: int) -> Any:
    return z3.Implies(
        active_count(state) == 0,
        z3.And(
            state["total_allocated"] == 0,
            state["total_available"] == state["blocks"] * BLOCK_SIZE,
            state["offset0"] == 0,
            state["offset1"] == 0,
        ),
    )


def _inv_free_space_relation(state: State, _step: int) -> Any:
    tail_free = state["blocks"] * BLOCK_SIZE - state["offset0"] - state["offset1"]
    return z3.And(
        state["total_available"] >= tail_free,
        state["total_available"] - tail_free == state["offset0"] + state["offset1"] - active_bytes(state),
    )


def _inv_allocate_step(state: State, _step: int) -> Any:
    created = z3.If(state["last_created"], z3.IntVal(1), z3.IntVal(0))
    return z3.Implies(
        state["last"] == LAST_ALLOCATE,
        z3.And(
            state["total_allocated"] == state["prev_total_allocated"] + state["last_bytes"],
            state["total_available"] + state["last_bytes"] == state["prev_total_available"] + created * BLOCK_SIZE,
            state["blocks"] == state["prev_blocks"] + created,
            state["last_bytes"] >= 1,
            state["last_bytes"] <= BLOCK_SIZE,
            active_at(state, state["last_slot"]),
        ),
    )


def _inv_deallocate_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_DEALLOCATE,
        z3.And(
            state["total_allocated"] == state["prev_total_allocated"] - state["last_bytes"],
            state["total_available"] == state["prev_total_available"] + state["last_bytes"],
            z3.Not(active_at(state, state["last_slot"])),
        ),
    )


def _inv_miss_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MISS,
        z3.And(
            state["total_allocated"] == state["prev_total_allocated"],
            state["total_available"] == state["prev_total_available"],
            state["blocks"] == state["prev_blocks"],
            state["offset0"] == state["prev_offset0"],
            state["offset1"] == state["prev_offset1"],
            state["active0"] == state["prev_active0"],
            state["active1"] == state["prev_active1"],
            state["active2"] == state["prev_active2"],
        ),
    )


def _allocate_step(slot: int, block: int, nbytes: int) -> tuple[str, dict[str, int]]:
    return (f"allocate{slot}", {"block": block, "bytes": nbytes})


def _deallocate_step(slot: int, reported: int) -> tuple[str, dict[str, int]]:
    return (f"deallocate{slot}", {"reported": reported})


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _counterexample(
    path: Path,
    *,
    name: str,
    kind: Literal["counterexample", "sanity", "witness"],
    query: Any,
    detail: str,
    evidence: Callable[[z3.ModelRef], str] | None = None,
) -> Check:
    return run_check(
        path,
        component=DESCRIPTION,
        name=name,
        kind=kind,
        expected="sat",
        query=query,
        detail=detail,
        display=display,
        evidence=evidence,
    )


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_system("fixed"), PROOF_DEPTH)
    rewind_path = symbolic_path(build_system("buggy_rewind"), PROOF_DEPTH)
    caller_path = symbolic_path(build_system("caller_size"), PROOF_DEPTH)

    proofs = [
        ("allocated bytes equal the sum of live allocations", _inv_allocated_is_sum, "memory_pool.cpp:172-177,210-217"),
        ("allocated + available equals the block capacity", _inv_conservation, "memory_pool.cpp:117,176-177,210-216"),
        ("allocation sizes, offsets and counters stay in range", _inv_bounds, "memory_pool.cpp:95-120,150-172"),
        ("every live allocation lies inside an allocated block", _inv_active_valid, "memory_pool.cpp:132-139,172-181"),
        (
            "block offsets cover their live allocations",
            _inv_offset_covers,
            "memory_pool.cpp:219-248 (rewind only when the block is empty)",
        ),
        ("live allocations never overlap", _inv_no_overlap, "commit 1c82384 / memory_pool.cpp:219-248"),
        (
            "releasing everything returns the whole capacity",
            _inv_all_freed,
            "memory_pool.cpp:245-248",
        ),
        (
            "available space is capacity minus live bytes plus holes",
            _inv_free_space_relation,
            "memory_pool.cpp:172-177,210-216 (total_available_ vs block.tail)",
        ),
        ("allocate moves exactly the requested bytes", _inv_allocate_step, "memory_pool.cpp:172-181"),
        (
            "deallocate releases the recorded size, not the reported one",
            _inv_deallocate_step,
            "memory_pool.cpp:196-217 (it->second.bytes)",
        ),
        (
            "a stale or unknown pointer is a no-op",
            _inv_miss_step,
            "memory_pool.cpp:191-194",
        ),
    ]
    for name, invariant, detail in proofs:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
            )
        )

    # Witness: all allocations released -> zero allocated, full capacity available.
    all_freed = concrete_path(
        build_system("fixed"),
        [
            _allocate_step(0, 0, 16),
            _allocate_step(1, 0, 16),
            _deallocate_step(0, 16),
            _deallocate_step(1, 16),
        ],
    )
    results.append(
        _counterexample(
            all_freed,
            name="all released: allocated 0, full capacity available",
            kind="witness",
            query=z3.And(
                all_freed.states[-1]["total_allocated"] == 0,
                all_freed.states[-1]["total_available"] == all_freed.states[-1]["blocks"] * BLOCK_SIZE,
                all_freed.states[-1]["offset0"] == 0,
                all_freed.states[-1]["total_allocated"] + all_freed.states[-1]["total_available"]
                == all_freed.states[-1]["blocks"] * BLOCK_SIZE,
            ),
            detail="memory_pool.cpp:245-248",
            evidence=lambda model: (
                f"allocated={_state_value(all_freed, model, -1, 'total_allocated')}, "
                f"available={_state_value(all_freed, model, -1, 'total_available')}, "
                f"blocks={_state_value(all_freed, model, -1, 'blocks')}"
            ),
        )
    )

    # Witness: double release of the same pointer is a no-op (the map entry is gone).
    double_free = concrete_path(
        build_system("fixed"),
        [
            _allocate_step(0, 0, 16),
            _deallocate_step(0, 16),
            ("deallocate_miss", {}),
        ],
    )
    results.append(
        _counterexample(
            double_free,
            name="double release of an unknown pointer is a no-op",
            kind="witness",
            query=z3.And(
                double_free.states[-1]["total_allocated"] == 0,
                double_free.states[-1]["total_available"] == double_free.states[-1]["blocks"] * BLOCK_SIZE,
                double_free.states[-1]["last"] == LAST_MISS,
            ),
            detail="memory_pool.cpp:191-194 (allocation_map_.find misses)",
            evidence=lambda model: (
                f"allocated={_state_value(double_free, model, -1, 'total_allocated')}, "
                f"available={_state_value(double_free, model, -1, 'total_available')}"
            ),
        )
    )

    # Known historical defect 1c82384: unconditional offset rewind hands out a live range.
    rewind_run = concrete_path(
        build_system("buggy_rewind"),
        [
            _allocate_step(0, 0, 16),
            _allocate_step(1, 0, 16),
            _allocate_step(2, 0, 16),
            _deallocate_step(0, 16),
            _allocate_step(0, 0, 16),
        ],
    )
    results.append(
        _counterexample(
            rewind_run,
            name="historical rewind bug: two live allocations share a range",
            kind="counterexample",
            query=z3.And(
                rewind_run.states[-1]["active2"] == z3.BoolVal(True),
                rewind_run.states[-1]["active0"] == z3.BoolVal(True),
                rewind_run.states[-1]["off2"] == rewind_run.states[-1]["off0"],
                rewind_run.states[-1]["off0"] == 32,
            ),
            detail="commit 1c82384: a=256, b=256, c=256, free(a), allocate(256) reused c's address",
            evidence=lambda model: (
                f"slot0 off={_state_value(rewind_run, model, -1, 'off0')}, "
                f"slot2 off={_state_value(rewind_run, model, -1, 'off2')}, "
                f"both live"
            ),
        )
    )
    results.append(
        run_check(
            rewind_path,
            component=DESCRIPTION,
            name="sanity: rewind model violates non-overlap",
            kind="sanity",
            expected="sat",
            query=negated_invariant(rewind_path, _inv_no_overlap),
            detail="the same non-overlap proof must reject the old deallocate body",
            display=display,
        )
    )

    # Known historical defect 095b7a4: accounting used the caller-reported size.
    caller_run = concrete_path(
        build_system("caller_size"),
        [
            _allocate_step(0, 0, 32),
            _deallocate_step(0, 40),
        ],
    )
    results.append(
        _counterexample(
            caller_run,
            name="historical caller-size bug (Int model -8; C++ size_t wraps to 2^64-8)",
            kind="counterexample",
            query=z3.And(
                caller_run.states[-1]["total_allocated"] < 0,
                caller_run.states[-1]["last_bytes"] == 32,
                caller_run.states[-1]["last_reported"] == 40,
            ),
            detail="commit 095b7a4: 32 recorded / 40 reported; model -8, C++ size_t wraps to 2^64-8",
            evidence=lambda model: (
                f"model Int allocated={_state_value(caller_run, model, -1, 'total_allocated')} "
                "(C++ size_t wraps to 2^64-8 = 18446744073709551608), "
                f"recorded={_state_value(caller_run, model, -1, 'last_bytes')}, "
                f"reported={_state_value(caller_run, model, -1, 'last_reported')}"
            ),
        )
    )
    results.append(
        run_check(
            caller_path,
            component=DESCRIPTION,
            name="sanity: caller-size model breaks the allocation sum",
            kind="sanity",
            expected="sat",
            query=negated_invariant(caller_path, _inv_allocated_is_sum),
            detail="the same accounting proof must reject the old deallocate body",
            display=display,
            evidence=lambda model: _violation_evidence(caller_path, model, _inv_allocated_is_sum),
        )
    )
    return results


def _violation_evidence(
    path: Path,
    model: z3.ModelRef,
    invariant: Callable[[State, int], Any],
) -> str:
    step = first_violation(path, model, invariant)
    state = path.states[step]
    return (
        f"first violation at step {step}: total_allocated={eval_expr(model, state['total_allocated'])}, "
        f"live bytes={eval_expr(model, active_bytes(state))}, "
        f"last={eval_expr(model, state['last'])}"
    )
