"""Bounded models of ``cuda::memory::MemoryPool`` ownership lifecycle.

Source of truth (line numbers from the tree at verification time, HEAD 66424e4):

* ``include/cuda/memory/memory_pool.h:77-89`` -- ``defragment()`` contract: it
  frees and reallocates each *used* block, so it invalidates every pointer the
  pool handed out; the implementation therefore refuses to run while any
  allocation is live.  Before commit ``eb4937c`` it ran anyway and moved the
  memory out from under live pointers; the same commit records the second
  defect: ``Block::size`` stays at the old block size, so ``total_available()``
  advertised capacity the replacement buffer did not have.
* ``src/memory/memory_pool.cpp:254-280`` -- ``clear()`` records the first
  failing ``cudaFree``, walks the whole block list, clears the block list,
  ``allocation_map_``, both totals and both hit counters, then rethrows.  Commit
  ``9cb64ae`` records the old body: it threw on the first failing free, so every
  block after it was leaked while the pool still reported holding them.
* ``src/memory/memory_pool.cpp:282-300`` -- ``release_noexcept()`` drops
  ``cudaFree`` errors, clears the same state, and is ``noexcept``.
* ``src/memory/memory_pool.cpp:45-47`` -- the destructor calls
  ``release_noexcept()``.  Commit ``9cb64ae`` records the pre-fix body calling
  ``clear()``, which throws out of an implicitly ``noexcept`` destructor and
  calls ``std::terminate``.
* ``src/memory/memory_pool.cpp:49-93`` -- move construction and move assignment
  transfer ``blocks_``/``allocation_map_``, the totals, ``peak_allocated_bytes_``,
  ``hits_``, ``misses_`` and ``throw_on_failure_``, and empty the source.
  Commit ``637c020`` records the pre-fix body: the destination started at
  ``hits=0, misses=0, peak=0`` and ``throw_on_failure_`` reverted to its default
  ``true``, while the moved-from pool kept its counters.
* ``src/memory/memory_pool.cpp:72-93`` -- move assignment releases the current
  blocks first (``release_noexcept``) and guards ``this != &other``.

Two abstract systems:

* ``lifecycle`` -- one pool with two blocks of 4096 bytes and two allocation
  slots.  Modelled operations: allocate, deallocate (including a stale pointer
  whose recorded block generation no longer matches), ``defragment``,
  ``clear``, ``release_noexcept`` and the destructor.  A ``cudaFree`` failure is
  a symbolic parameter of the release-like actions, so the failure paths are
  checked, not assumed away.  ``freed``/``created`` count physical blocks over
  the pool's whole life, which is what "released exactly once" is stated over.
* ``move`` -- two pools A and B, one 4096-byte block and two slots each.  The
  move constructor and move assignment, pool destructors, self-move assignment
  and the ``set_throw_on_failure`` setter are modelled; the pre-fix move body is
  a separate variant so commit ``637c020`` can be replayed.

Abstraction limits: real device pointers are block generations plus offsets; the
model tracks only whether a recorded pointer still belongs to the current block,
not its numeric value.  Allocation placement is "any block with room" where the
C++ uses first fit -- a superset of placements, so the safety proofs still
apply.  The model uses the real 4096-byte block size so the historical traces
show the numbers from the commit messages.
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

DESCRIPTION_LIFECYCLE = "memory/MemoryPool lifecycle"
DESCRIPTION_MOVE = "memory/MemoryPool move"

BLOCK_SIZE = 4096
MAX_BLOCKS = 2
SLOTS = 2
PROOF_DEPTH = 5

ERROR_NONE = 0
ERROR_THROW = 1
ERROR_TERMINATE = 2

LAST_NONE = 0
LAST_ALLOCATE = 1
LAST_DEALLOCATE = 2
LAST_STALE = 3
LAST_MISS = 4
LAST_DEFRAGMENT = 5
LAST_CLEAR = 6
LAST_RELEASE = 7
LAST_DESTROY = 8
LAST_MOVE_CONSTRUCT = 9
LAST_MOVE_ASSIGN = 10
LAST_SELF_MOVE = 11
LAST_SET_THROW = 12
LAST_DESTROY_A = 13
LAST_DESTROY_B = 14
LAST_DEFRAGMENT_IDLE = 15

LIFECYCLE_VARIANT = Literal["fixed", "buggy_defragment", "buggy_clear", "buggy_destructor"]
MOVE_VARIANT = Literal["fixed", "buggy_move", "buggy_self_move"]

# Variables snapshotted into prev_* ghosts so one-step postconditions can say
# "this action changed nothing" without repeating the action bodies.
LIFECYCLE_CORE_INTS = (
    "blocks",
    "size0",
    "size1",
    "real0",
    "real1",
    "offset0",
    "offset1",
    "high0",
    "high1",
    "gen0",
    "gen1",
    "sblock0",
    "sblock1",
    "soff0",
    "soff1",
    "sgen0",
    "sgen1",
    "sbytes0",
    "sbytes1",
    "total_allocated",
    "total_available",
    "hits",
    "misses",
    "peak",
    "created",
    "freed",
    "error",
)
LIFECYCLE_CORE_BOOLS = ("act0", "act1", "throw_on_failure")

MOVE_POOL_INTS = (
    "blocks",
    "offset",
    "s0off",
    "s1off",
    "s0bytes",
    "s1bytes",
    "alloc",
    "avail",
    "hits",
    "misses",
    "peak",
)
MOVE_POOL_BOOLS = ("s0act", "s1act", "throw")


def _int_at(state: State, prefix: str, index: Any) -> Any:
    return z3.If(index == 0, state[f"{prefix}0"], state[f"{prefix}1"])


def _size_at(state: State, block: Any) -> Any:
    return _int_at(state, "size", block)


def _real_at(state: State, block: Any) -> Any:
    return _int_at(state, "real", block)


def _offset_at(state: State, block: Any) -> Any:
    return _int_at(state, "offset", block)


def _high_at(state: State, block: Any) -> Any:
    return z3.If(block == 0, state["high0"], state["high1"])


def _gen_at(state: State, block: Any) -> Any:
    return _int_at(state, "gen", block)


def _active(state: State, slot: int) -> Any:
    return state[f"act{slot}"]


def _active_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"act{slot}"], z3.IntVal(1), z3.IntVal(0)) for slot in range(SLOTS)])


def _active_bytes(state: State) -> Any:
    return z3.Sum([z3.If(state[f"act{slot}"], state[f"sbytes{slot}"], z3.IntVal(0)) for slot in range(SLOTS)])


def _claimed(state: State) -> Any:
    return z3.Sum([z3.If(state["blocks"] > block, state[f"size{block}"], z3.IntVal(0)) for block in range(MAX_BLOCKS)])


def _real_capacity(state: State) -> Any:
    return z3.Sum([z3.If(state["blocks"] > block, state[f"real{block}"], z3.IntVal(0)) for block in range(MAX_BLOCKS)])


def _live_in_block(state: State, block: Any, skip: int = -1) -> Any:
    return z3.Sum(
        [
            z3.If(z3.And(state[f"act{slot}"], state[f"sblock{slot}"] == block), z3.IntVal(1), z3.IntVal(0))
            for slot in range(SLOTS)
            if slot != skip
        ]
    )


def _pointer_live(state: State, slot: int) -> Any:
    return z3.Or(
        *[
            z3.And(
                state[f"sblock{slot}"] == block,
                state[f"sblock{slot}"] < state["blocks"],
                state[f"sgen{slot}"] == _gen_at(state, block),
            )
            for block in range(MAX_BLOCKS)
        ]
    )


def _any_room(state: State, nbytes: Any) -> Any:
    return z3.Or(
        *[
            z3.And(state["blocks"] > block, _size_at(state, block) - _offset_at(state, block) >= nbytes)
            for block in range(MAX_BLOCKS)
        ]
    )


def _zero_lifecycle_updates(state: State, *, last: int) -> dict[str, Any]:
    """Ground successor values matching ``blocks_.clear(); allocation_map_.clear(); ...``."""
    return {
        "blocks": z3.IntVal(0),
        "size0": z3.IntVal(0),
        "size1": z3.IntVal(0),
        "real0": z3.IntVal(0),
        "real1": z3.IntVal(0),
        "offset0": z3.IntVal(0),
        "offset1": z3.IntVal(0),
        "high0": z3.IntVal(0),
        "high1": z3.IntVal(0),
        "gen0": z3.IntVal(0),
        "gen1": z3.IntVal(0),
        "act0": z3.BoolVal(False),
        "act1": z3.BoolVal(False),
        "sblock0": z3.IntVal(0),
        "sblock1": z3.IntVal(0),
        "soff0": z3.IntVal(0),
        "soff1": z3.IntVal(0),
        "sgen0": z3.IntVal(0),
        "sgen1": z3.IntVal(0),
        "sbytes0": z3.IntVal(0),
        "sbytes1": z3.IntVal(0),
        "total_allocated": z3.IntVal(0),
        "total_available": z3.IntVal(0),
        "hits": z3.IntVal(0),
        "misses": z3.IntVal(0),
        "freed": state["freed"] + state["blocks"],
        "last": z3.IntVal(last),
    }


def build_lifecycle_system(variant: LIFECYCLE_VARIANT = "fixed") -> TransitionSystem:
    init: dict[str, Any] = {
        "blocks": z3.IntVal(0),
        "size0": z3.IntVal(0),
        "size1": z3.IntVal(0),
        "real0": z3.IntVal(0),
        "real1": z3.IntVal(0),
        "offset0": z3.IntVal(0),
        "offset1": z3.IntVal(0),
        "high0": z3.IntVal(0),
        "high1": z3.IntVal(0),
        "gen0": z3.IntVal(0),
        "gen1": z3.IntVal(0),
        "act0": z3.BoolVal(False),
        "act1": z3.BoolVal(False),
        "sblock0": z3.IntVal(0),
        "sblock1": z3.IntVal(0),
        "soff0": z3.IntVal(0),
        "soff1": z3.IntVal(0),
        "sgen0": z3.IntVal(0),
        "sgen1": z3.IntVal(0),
        "sbytes0": z3.IntVal(0),
        "sbytes1": z3.IntVal(0),
        "total_allocated": z3.IntVal(0),
        "total_available": z3.IntVal(0),
        "hits": z3.IntVal(0),
        "misses": z3.IntVal(0),
        "peak": z3.IntVal(0),
        "created": z3.IntVal(0),
        "freed": z3.IntVal(0),
        "error": z3.IntVal(ERROR_NONE),
        "last": z3.IntVal(LAST_NONE),
        "last_created": z3.BoolVal(False),
        "last_failed": z3.BoolVal(False),
        "throw_on_failure": z3.BoolVal(True),
    }
    init.update({f"prev_{name}": z3.IntVal(0) for name in LIFECYCLE_CORE_INTS})
    init.update({f"prev_{name}": z3.BoolVal(False) for name in LIFECYCLE_CORE_BOOLS})
    system = TransitionSystem(name=f"memory_pool_lifecycle[{variant}]", init=init)

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {f"prev_{name}": state[name] for name in LIFECYCLE_CORE_INTS + LIFECYCLE_CORE_BOOLS}
        return system.updated(state, **{**ghosts, **updates})

    def allocate(slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            block = params["block"]
            nbytes = params["bytes"]
            created = block == state["blocks"]
            updates: dict[str, Any] = {
                f"act{slot}": z3.BoolVal(True),
                f"sblock{slot}": block,
                f"soff{slot}": _offset_at(state, block),
                f"sgen{slot}": _gen_at(state, block),
                f"sbytes{slot}": nbytes,
                "blocks": state["blocks"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                "total_allocated": state["total_allocated"] + nbytes,
                "total_available": state["total_available"]
                + z3.If(created, z3.IntVal(BLOCK_SIZE), z3.IntVal(0))
                - nbytes,
                "hits": state["hits"] + z3.If(created, z3.IntVal(0), z3.IntVal(1)),
                "misses": state["misses"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                "peak": z3.If(
                    state["peak"] >= state["total_allocated"] + nbytes,
                    state["peak"],
                    state["total_allocated"] + nbytes,
                ),
                "created": state["created"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                "last": z3.IntVal(LAST_ALLOCATE),
                "last_created": created,
            }
            for block_index in range(MAX_BLOCKS):
                selected = z3.And(created, block == block_index)
                updates[f"size{block_index}"] = z3.If(selected, z3.IntVal(BLOCK_SIZE), state[f"size{block_index}"])
                updates[f"real{block_index}"] = z3.If(selected, z3.IntVal(BLOCK_SIZE), state[f"real{block_index}"])
                updates[f"gen{block_index}"] = z3.If(selected, z3.IntVal(0), state[f"gen{block_index}"])
                new_offset = _offset_at(state, block_index) + nbytes
                updates[f"offset{block_index}"] = z3.If(
                    block == block_index,
                    new_offset,
                    state[f"offset{block_index}"],
                )
                updates[f"high{block_index}"] = z3.If(
                    block == block_index,
                    z3.If(_high_at(state, block_index) > new_offset, _high_at(state, block_index), new_offset),
                    state[f"high{block_index}"],
                )
            return successor(state, **updates)

        return action

    def allocate_guard(state: State, params: dict[str, Any]) -> Any:
        block = params["block"]
        nbytes = params["bytes"]
        room = _any_room(state, nbytes)
        return z3.And(
            nbytes >= 1,
            nbytes <= BLOCK_SIZE,
            block >= 0,
            block <= MAX_BLOCKS,
            z3.Or(
                z3.And(
                    block < state["blocks"],
                    room,
                    _size_at(state, block) - _offset_at(state, block) >= nbytes,
                ),
                z3.And(block == state["blocks"], state["blocks"] < MAX_BLOCKS, z3.Not(room)),
            ),
        )

    for slot in range(SLOTS):
        system.add_action(
            f"allocate{slot}",
            allocate(slot),
            guard=lambda state, params, slot=slot: z3.And(z3.Not(_active(state, slot)), allocate_guard(state, params)),
            params=(("block", z3.IntSort()), ("bytes", z3.IntSort())),
        )

    def deallocate(slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            block = state[f"sblock{slot}"]
            recorded = state[f"sbytes{slot}"]
            other_live = _live_in_block(state, block, skip=slot) > 0
            updates: dict[str, Any] = {
                "total_allocated": z3.If(
                    state["total_allocated"] >= recorded,
                    state["total_allocated"] - recorded,
                    z3.IntVal(0),
                ),
                "total_available": state["total_available"] + recorded,
                f"act{slot}": z3.BoolVal(False),
                "last": z3.IntVal(LAST_DEALLOCATE),
            }
            for block_index in range(MAX_BLOCKS):
                updates[f"offset{block_index}"] = z3.If(
                    z3.And(block == block_index, z3.Not(other_live)),
                    z3.IntVal(0),
                    state[f"offset{block_index}"],
                )
            return successor(state, **updates)

        return action

    for slot in range(SLOTS):
        system.add_action(
            f"deallocate{slot}",
            deallocate(slot),
            guard=lambda state, _params, slot=slot: z3.And(_active(state, slot), _pointer_live(state, slot)),
        )

    def deallocate_stale(slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            # allocation_map_ still holds the old pointer, deallocate() finds it, but the
            # range check fails: the entry is erased and nothing else changes.
            return successor(state, **{f"act{slot}": z3.BoolVal(False), "last": z3.IntVal(LAST_STALE)})

        return action

    for slot in range(SLOTS):
        system.add_action(
            f"deallocate_stale{slot}",
            deallocate_stale(slot),
            guard=lambda state, _params, slot=slot: z3.And(_active(state, slot), z3.Not(_pointer_live(state, slot))),
        )

    def miss(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_MISS))

    system.add_action("deallocate_miss", miss)

    def defragment_body(state: State, last: int = LAST_DEFRAGMENT) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        new_offset: dict[int, Any] = {}
        for block_index in range(MAX_BLOCKS):
            if variant == "buggy_defragment":
                reallocated = z3.And(state["blocks"] > block_index, state[f"offset{block_index}"] > 0)
                used = state[f"offset{block_index}"]
                new_size = state[f"size{block_index}"]
            else:
                used = state[f"high{block_index}"]
                active = z3.And(state["blocks"] > block_index, used > 0)
                reallocated = z3.And(active, used < state[f"size{block_index}"])
                new_size = z3.If(reallocated, used, state[f"size{block_index}"])
            active = z3.And(state["blocks"] > block_index, used > 0)
            new_offset[block_index] = z3.If(active, z3.IntVal(0), state[f"offset{block_index}"])
            updates[f"real{block_index}"] = z3.If(reallocated, used, state[f"real{block_index}"])
            updates[f"size{block_index}"] = new_size
            updates[f"gen{block_index}"] = z3.If(
                reallocated, state[f"gen{block_index}"] + z3.IntVal(1), state[f"gen{block_index}"]
            )
            updates[f"offset{block_index}"] = new_offset[block_index]
            updates[f"high{block_index}"] = z3.If(active, z3.IntVal(0), state[f"high{block_index}"])
        updates["total_available"] = z3.Sum(
            [
                z3.If(
                    state["blocks"] > block_index,
                    updates[f"size{block_index}"] - new_offset[block_index],
                    z3.IntVal(0),
                )
                for block_index in range(MAX_BLOCKS)
            ]
        )
        updates["last"] = z3.IntVal(last)
        return successor(state, **updates)

    def defragment_live(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_DEFRAGMENT))

    def defragment(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return defragment_body(state)

    def defragment_idle(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return defragment_body(state, LAST_DEFRAGMENT_IDLE)

    if variant == "buggy_defragment":
        system.add_action("defragment", defragment)
    else:
        system.add_action(
            "defragment_live",
            defragment_live,
            guard=lambda state, _params: z3.Or(_active(state, 0), _active(state, 1)),
        )
        system.add_action(
            "defragment_idle",
            defragment_idle,
            guard=lambda state, _params: z3.Not(z3.Or(_active(state, 0), _active(state, 1))),
        )

    def release_action(last: int, kind: Literal["clear", "release", "destroy"]) -> Callable[..., dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            failing = z3.And(params["fail"] >= 0, params["fail"] < state["blocks"])
            cleanup = _zero_lifecycle_updates(state, last=last)
            if kind == "clear" and variant == "buggy_clear":
                return successor(
                    state,
                    **{
                        **{
                            name: z3.If(failing, state[name], value)
                            for name, value in cleanup.items()
                            if name not in ("last", "freed")
                        },
                        "freed": z3.If(failing, state["freed"], cleanup["freed"]),
                        "last": z3.IntVal(last),
                        "last_failed": failing,
                        "error": z3.If(failing, z3.IntVal(ERROR_THROW), z3.IntVal(ERROR_NONE)),
                    },
                )
            if kind == "destroy" and variant == "buggy_destructor":
                return successor(
                    state,
                    **{
                        **{
                            name: z3.If(failing, state[name], value)
                            for name, value in cleanup.items()
                            if name not in ("last", "freed")
                        },
                        "freed": z3.If(failing, state["freed"], cleanup["freed"]),
                        "last": z3.IntVal(last),
                        "last_failed": failing,
                        "error": z3.If(
                            failing,
                            z3.IntVal(ERROR_TERMINATE),
                            z3.IntVal(ERROR_NONE),
                        ),
                    },
                )
            updates = dict(cleanup)
            updates["last_failed"] = failing
            updates["error"] = (
                z3.If(failing, z3.IntVal(ERROR_THROW), z3.IntVal(ERROR_NONE))
                if kind == "clear"
                else z3.IntVal(ERROR_NONE)
            )
            return successor(state, **updates)

        return action

    release_params = (("fail", z3.IntSort()),)
    system.add_action(
        "clear",
        release_action(LAST_CLEAR, "clear"),
        guard=lambda _state, params: z3.And(params["fail"] >= 0, params["fail"] <= MAX_BLOCKS),
        params=release_params,
    )
    system.add_action(
        "release_noexcept",
        release_action(LAST_RELEASE, "release"),
        guard=lambda _state, params: z3.And(params["fail"] >= 0, params["fail"] <= MAX_BLOCKS),
        params=release_params,
    )
    system.add_action(
        "destroy",
        release_action(LAST_DESTROY, "destroy"),
        guard=lambda _state, params: z3.And(params["fail"] >= 0, params["fail"] <= MAX_BLOCKS),
        params=release_params,
    )
    return system


def lifecycle_display(state: State) -> dict[str, Any]:
    return {
        "blocks": state["blocks"],
        "off0": state["offset0"],
        "off1": state["offset1"],
        "alloc": state["total_allocated"],
        "avail": state["total_available"],
        "gen0": state["gen0"],
        "gen1": state["gen1"],
        "live": _active_count(state),
        "freed": state["freed"],
        "err": state["error"],
    }


def _zero_lifecycle_state(state: State) -> Any:
    return z3.And(
        state["blocks"] == 0,
        state["size0"] == 0,
        state["size1"] == 0,
        state["real0"] == 0,
        state["real1"] == 0,
        state["offset0"] == 0,
        state["offset1"] == 0,
        state["gen0"] == 0,
        state["gen1"] == 0,
        z3.Not(state["act0"]),
        z3.Not(state["act1"]),
        state["total_allocated"] == 0,
        state["total_available"] == 0,
        state["hits"] == 0,
        state["misses"] == 0,
        state["created"] == state["freed"],
    )


def _lifecycle_unchanged(state: State) -> Any:
    return z3.And(*[state[name] == state[f"prev_{name}"] for name in LIFECYCLE_CORE_INTS + LIFECYCLE_CORE_BOOLS])


def _inv_consistency(state: State, _step: int) -> Any:
    per_block = []
    for block in range(MAX_BLOCKS):
        exists = state["blocks"] > block
        per_block.extend(
            [
                z3.Implies(exists, state[f"size{block}"] >= 0),
                z3.Implies(exists, state[f"size{block}"] <= BLOCK_SIZE),
                z3.Implies(exists, state[f"real{block}"] >= 0),
                z3.Implies(exists, state[f"real{block}"] <= state[f"size{block}"]),
                z3.Implies(exists, state[f"high{block}"] >= 0),
                z3.Implies(exists, state[f"high{block}"] <= state[f"size{block}"]),
                z3.Implies(exists, state[f"offset{block}"] >= 0),
                z3.Implies(exists, state[f"offset{block}"] <= state[f"real{block}"]),
                z3.Implies(z3.Not(exists), state[f"size{block}"] == 0),
            ]
        )
    pointers = []
    for slot in range(SLOTS):
        pointers.append(
            z3.Implies(
                state[f"act{slot}"],
                z3.And(
                    state[f"sblock{slot}"] >= 0,
                    state[f"sblock{slot}"] < state["blocks"],
                    state[f"sgen{slot}"] == _gen_at(state, state[f"sblock{slot}"]),
                    state[f"sbytes{slot}"] >= 1,
                    state[f"sbytes{slot}"] <= BLOCK_SIZE,
                    state[f"soff{slot}"] >= 0,
                    state[f"soff{slot}"] + state[f"sbytes{slot}"] <= _real_at(state, state[f"sblock{slot}"]),
                ),
            )
        )
    no_live = z3.Not(z3.Or(state["act0"], state["act1"]))
    return z3.And(
        state["blocks"] >= 0,
        state["blocks"] <= MAX_BLOCKS,
        state["total_allocated"] >= 0,
        state["total_available"] >= 0,
        state["hits"] >= 0,
        state["misses"] >= 0,
        state["peak"] >= 0,
        state["created"] >= 0,
        state["freed"] >= 0,
        state["peak"] >= state["total_allocated"],
        state["created"] == state["blocks"] + state["freed"],
        state["total_allocated"] == _active_bytes(state),
        state["total_allocated"] + state["total_available"] == _claimed(state),
        _claimed(state) == _real_capacity(state),
        z3.Implies(no_live, z3.And(state["offset0"] == 0, state["offset1"] == 0)),
        z3.And(*per_block),
        z3.And(*pointers),
    )


def _inv_defragment_is_noop(state: State, _step: int) -> Any:
    return z3.Implies(state["last"] == LAST_DEFRAGMENT, _lifecycle_unchanged(state))


def _inv_clear_zeroes(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_CLEAR,
        z3.And(
            _zero_lifecycle_state(state),
            state["error"] == z3.If(state["last_failed"], z3.IntVal(ERROR_THROW), z3.IntVal(ERROR_NONE)),
        ),
    )


def _inv_release_zeroes(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RELEASE,
        z3.And(_zero_lifecycle_state(state), state["error"] == ERROR_NONE),
    )


def _inv_destroy_zeroes(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_DESTROY,
        z3.And(_zero_lifecycle_state(state), state["error"] == ERROR_NONE),
    )


def _inv_never_terminates(state: State, _step: int) -> Any:
    return state["error"] != ERROR_TERMINATE


def _allocate_step(slot: int, block: int, nbytes: int) -> tuple[str, dict[str, int]]:
    return (f"allocate{slot}", {"block": block, "bytes": nbytes})


def _deallocate_step(slot: int) -> tuple[str, dict[str, int]]:
    return (f"deallocate{slot}", {})


def _clear_step(fail: int) -> tuple[str, dict[str, int]]:
    return ("clear", {"fail": fail})


def _release_step(fail: int) -> tuple[str, dict[str, int]]:
    return ("release_noexcept", {"fail": fail})


def _destroy_step(fail: int) -> tuple[str, dict[str, int]]:
    return ("destroy", {"fail": fail})


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _lifecycle_check(
    path: Path,
    *,
    name: str,
    kind: Literal["proof", "counterexample", "sanity", "witness"],
    query: Any,
    detail: str,
    evidence: Callable[[z3.ModelRef], str] | None = None,
) -> Check:
    return run_check(
        path,
        component=DESCRIPTION_LIFECYCLE,
        name=name,
        kind=kind,
        expected="unsat" if kind == "proof" else "sat",
        query=query,
        detail=detail,
        display=lifecycle_display,
        evidence=evidence,
    )


def lifecycle_checks() -> list[Check]:
    results: list[Check] = []
    fixed = build_lifecycle_system("fixed")
    fixed_path = symbolic_path(fixed, PROOF_DEPTH)
    buggy_defragment_path = symbolic_path(build_lifecycle_system("buggy_defragment"), PROOF_DEPTH)
    buggy_clear_path = symbolic_path(build_lifecycle_system("buggy_clear"), PROOF_DEPTH)
    buggy_destructor_path = symbolic_path(build_lifecycle_system("buggy_destructor"), PROOF_DEPTH)

    proofs = [
        (
            "defragment while any allocation is live changes nothing",
            _inv_defragment_is_noop,
            "memory_pool.cpp:349-364 (the guard returns before touching blocks/counters)",
        ),
        (
            "clear zeroes the pool even when a cudaFree fails",
            _inv_clear_zeroes,
            "memory_pool.cpp:254-280 (first_error is rethrown only after the cleanup)",
        ),
        (
            "release_noexcept zeroes the pool and never reports an error",
            _inv_release_zeroes,
            "memory_pool.cpp:282-300, memory_pool.h:119-129",
        ),
        (
            "the destructor releases without throwing",
            _inv_destroy_zeroes,
            "memory_pool.cpp:45-47 (destructor calls release_noexcept)",
        ),
        (
            "the destructor never reaches std::terminate",
            _inv_never_terminates,
            "commit 9cb64ae; include/cuda/memory/memory_pool.h:119-129",
        ),
        (
            "one owner per block and one owner per allocation",
            _inv_consistency,
            "memory_pool.cpp:172-181,219-248,254-300 (map entry per live pointer, blocks owned once)",
        ),
    ]
    for name, invariant, detail in proofs:
        results.append(
            _lifecycle_check(
                fixed_path,
                name=name,
                kind="proof",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
            )
        )

    clear_success = concrete_path(
        fixed,
        [
            _allocate_step(0, 0, 1000),
            _allocate_step(1, 0, 2000),
            _clear_step(2),
        ],
    )
    results.append(
        _lifecycle_check(
            clear_success,
            name="clear witness: one block, 3000 live bytes, all counters reset",
            kind="witness",
            query=z3.And(
                clear_success.states[-1]["blocks"] == 0,
                clear_success.states[-1]["total_allocated"] == 0,
                clear_success.states[-1]["total_available"] == 0,
                clear_success.states[-1]["created"] == clear_success.states[-1]["freed"],
                clear_success.states[-1]["error"] == ERROR_NONE,
            ),
            detail="memory_pool.cpp:270-279",
            evidence=lambda model: (
                f"freed={_state_value(clear_success, model, -1, 'freed')}, "
                f"blocks={_state_value(clear_success, model, -1, 'blocks')}, "
                f"error={_state_value(clear_success, model, -1, 'error')}"
            ),
        )
    )

    release_failure = concrete_path(
        fixed,
        [
            _allocate_step(0, 0, 1000),
            _allocate_step(1, 0, 2000),
            _release_step(0),
        ],
    )
    results.append(
        _lifecycle_check(
            release_failure,
            name="release_noexcept witness: a failing cudaFree still releases every block",
            kind="witness",
            query=z3.And(
                release_failure.states[-1]["blocks"] == 0,
                release_failure.states[-1]["freed"] == 1,
                release_failure.states[-1]["total_allocated"] == 0,
                release_failure.states[-1]["error"] == ERROR_NONE,
            ),
            detail="memory_pool.cpp:282-300 (the cudaFree result is discarded)",
            evidence=lambda model: (
                f"freed={_state_value(release_failure, model, -1, 'freed')}, "
                f"blocks={_state_value(release_failure, model, -1, 'blocks')}, "
                f"error={_state_value(release_failure, model, -1, 'error')}"
            ),
        )
    )

    defragment_idle = concrete_path(
        fixed,
        [
            _allocate_step(0, 0, 1000),
            _deallocate_step(0),
            ("defragment_idle", {}),
        ],
    )
    results.append(
        _lifecycle_check(
            defragment_idle,
            name="defragment witness: shrinks 1000-byte high_water tail, size/total=1000",
            kind="witness",
            query=z3.And(
                defragment_idle.states[-1]["blocks"] == 1,
                defragment_idle.states[-1]["offset0"] == 0,
                defragment_idle.states[-1]["gen0"] == 1,
                defragment_idle.states[-1]["real0"] == 1000,
                defragment_idle.states[-1]["size0"] == 1000,
                defragment_idle.states[-1]["high0"] == 0,
                defragment_idle.states[-1]["total_available"] == 1000,
            ),
            detail="memory_pool.cpp:374-399 (high_water shrink, block.size=used_size, recompute total)",
            evidence=lambda model: (
                f"gen0={_state_value(defragment_idle, model, -1, 'gen0')}, "
                f"real0={_state_value(defragment_idle, model, -1, 'real0')}, "
                f"size0={_state_value(defragment_idle, model, -1, 'size0')}, "
                f"offset0={_state_value(defragment_idle, model, -1, 'offset0')}"
            ),
        )
    )

    destroy_failure = concrete_path(
        fixed,
        [
            _allocate_step(0, 0, 1000),
            _destroy_step(0),
        ],
    )
    results.append(
        _lifecycle_check(
            destroy_failure,
            name="destructor witness: a failing cudaFree in teardown does not terminate",
            kind="witness",
            query=z3.And(
                destroy_failure.states[-1]["blocks"] == 0,
                destroy_failure.states[-1]["freed"] == 1,
                destroy_failure.states[-1]["error"] == ERROR_NONE,
            ),
            detail="memory_pool.cpp:45-47; commit 9cb64ae",
            evidence=lambda model: (
                f"error={_state_value(destroy_failure, model, -1, 'error')}, "
                f"freed={_state_value(destroy_failure, model, -1, 'freed')}"
            ),
        )
    )

    # Historical defect eb4937c: defragment() without the live-allocation guard moves a
    # 1000-byte allocation out of a 4096-byte block, leaves Block::size at 4096, and
    # rewrites total_available_ to 4096. The pool then advertises 4096 free bytes in a
    # 1000-byte allocation and serves allocate(3000) from memory that does not exist.
    buggy_defragment = build_lifecycle_system("buggy_defragment")
    defragment_replay = concrete_path(
        buggy_defragment,
        [
            _allocate_step(0, 0, 1000),
            ("defragment", {}),
            _allocate_step(1, 0, 3000),
        ],
    )
    results.append(
        _lifecycle_check(
            defragment_replay,
            name="historical defragment bug: stale pointer and 4096 phantom free bytes in a 1000-byte block",
            kind="counterexample",
            query=z3.And(
                defragment_replay.states[2]["act0"],
                defragment_replay.states[2]["sgen0"] < defragment_replay.states[2]["gen0"],
                defragment_replay.states[2]["real0"] == 1000,
                defragment_replay.states[2]["size0"] == BLOCK_SIZE,
                defragment_replay.states[2]["total_available"] == BLOCK_SIZE,
                defragment_replay.states[2]["total_allocated"] + defragment_replay.states[2]["total_available"]
                > defragment_replay.states[2]["real0"],
                defragment_replay.states[-1]["act1"],
                defragment_replay.states[-1]["offset0"] > defragment_replay.states[-1]["real0"],
            ),
            detail="commit eb4937c: allocate(1000); defragment(); allocate(3000) is served from a 1000-byte buffer",
            evidence=lambda model: (
                f"available after defragment={_state_value(defragment_replay, model, 2, 'total_available')}, "
                f"real capacity={_state_value(defragment_replay, model, 2, 'real0')}, "
                f"offset after allocate(3000)={_state_value(defragment_replay, model, -1, 'offset0')}, "
                f"slot0 generation={_state_value(defragment_replay, model, 2, 'sgen0')} "
                f"vs block generation={_state_value(defragment_replay, model, 2, 'gen0')}"
            ),
        )
    )

    # Historical defect 9cb64ae: clear() threw on the first failing cudaFree and never
    # reached the cleanup at the end of the function, so every later block leaked while
    # the counters still described it.
    buggy_clear = build_lifecycle_system("buggy_clear")
    clear_replay = concrete_path(
        buggy_clear,
        [
            _allocate_step(0, 0, 3000),
            _allocate_step(1, 1, 2000),
            _clear_step(0),
        ],
    )
    results.append(
        _lifecycle_check(
            clear_replay,
            name="historical clear bug: the first failing cudaFree leaks the rest and keeps the counters",
            kind="counterexample",
            query=z3.And(
                clear_replay.states[-1]["blocks"] == 2,
                clear_replay.states[-1]["total_allocated"] == 5000,
                clear_replay.states[-1]["total_available"] == 3192,
                clear_replay.states[-1]["freed"] == 0,
                clear_replay.states[-1]["error"] == ERROR_THROW,
            ),
            detail="commit 9cb64ae: clear() threw out of the block loop; two blocks stayed owned and reported",
            evidence=lambda model: (
                f"blocks={_state_value(clear_replay, model, -1, 'blocks')}, "
                f"allocated={_state_value(clear_replay, model, -1, 'total_allocated')}, "
                f"available={_state_value(clear_replay, model, -1, 'total_available')}, "
                f"freed={_state_value(clear_replay, model, -1, 'freed')}"
            ),
        )
    )

    # Historical defect 9cb64ae: the destructor called clear(); a throwing cudaFree
    # escaped an implicitly noexcept destructor and terminated the process.
    buggy_destructor = build_lifecycle_system("buggy_destructor")
    terminate_replay = concrete_path(
        buggy_destructor,
        [
            _allocate_step(0, 0, 1000),
            _destroy_step(0),
        ],
    )
    results.append(
        _lifecycle_check(
            terminate_replay,
            name="historical destructor bug: a failing cudaFree calls std::terminate",
            kind="counterexample",
            query=terminate_replay.states[-1]["error"] == ERROR_TERMINATE,
            detail="commit 9cb64ae: ~MemoryPool() called clear(), whose CUDA_CHECK throws",
            evidence=lambda model: (
                f"error={_state_value(terminate_replay, model, -1, 'error')} (2 = terminate); "
                f"blocks={_state_value(terminate_replay, model, -1, 'blocks')}"
            ),
        )
    )

    sanity = [
        (
            buggy_defragment_path,
            "sanity: pre-fix defragment violates the capacity invariant",
            _inv_consistency,
            "the same consistency proof must reject the unguarded defragment body",
        ),
        (
            buggy_clear_path,
            "sanity: pre-fix clear violates the post-clear zero state",
            _inv_clear_zeroes,
            "the same clear proof must reject the first-failure-throws body",
        ),
        (
            buggy_destructor_path,
            "sanity: pre-fix destructor reaches std::terminate",
            _inv_never_terminates,
            "the same destructor proof must reject clear() in a noexcept destructor",
        ),
    ]
    for path, name, invariant, detail in sanity:
        results.append(
            _lifecycle_check(
                path,
                name=name,
                kind="sanity",
                query=negated_invariant(path, invariant),
                detail=detail,
                evidence=lambda model, _path=path, _inv=invariant: _violation_evidence(_path, model, _inv),
            )
        )
    return results


def _violation_evidence(path: Path, model: z3.ModelRef, invariant: Callable[[State, int], Any]) -> str:
    step = first_violation(path, model, invariant)
    state = path.states[step]
    return (
        f"first violation at step {step}: blocks={eval_expr(model, state['blocks'])}, "
        f"allocated={eval_expr(model, state['total_allocated'])}, "
        f"available={eval_expr(model, state['total_available'])}, "
        f"real capacity={eval_expr(model, _real_capacity(state))}, "
        f"error={eval_expr(model, state['error'])}, last={eval_expr(model, state['last'])}"
    )


# ---------------------------------------------------------------------------
# Move construction / move assignment: two pools, one block each.
# ---------------------------------------------------------------------------


def _pool_int(state: State, pool: str, name: str) -> Any:
    return state[f"{name}_{pool}"]


def _pool_bool(state: State, pool: str, name: str) -> Any:
    return state[f"{name}_{pool}"]


def _pool_allocated(state: State, pool: str) -> Any:
    return z3.Sum(
        [
            z3.If(_pool_bool(state, pool, f"s{slot}act"), _pool_int(state, pool, f"s{slot}bytes"), z3.IntVal(0))
            for slot in range(SLOTS)
        ]
    )


def _pool_live(state: State, pool: str) -> Any:
    return z3.Or(*[_pool_bool(state, pool, f"s{slot}act") for slot in range(SLOTS)])


def build_move_system(variant: MOVE_VARIANT = "fixed") -> TransitionSystem:
    init: dict[str, Any] = {"created": z3.IntVal(0), "freed": z3.IntVal(0), "last": z3.IntVal(LAST_NONE)}
    for pool in ("a", "b"):
        for name in MOVE_POOL_INTS:
            init[f"{name}_{pool}"] = z3.IntVal(0)
        for name in MOVE_POOL_BOOLS:
            init[f"{name}_{pool}"] = z3.BoolVal(True) if name == "throw" else z3.BoolVal(False)
    for pool in ("a", "b"):
        for name in MOVE_POOL_INTS:
            init[f"prev_{name}_{pool}"] = z3.IntVal(0)
        for name in MOVE_POOL_BOOLS:
            init[f"prev_{name}_{pool}"] = z3.BoolVal(False)
    init.update(
        {
            "prev_created": z3.IntVal(0),
            "prev_freed": z3.IntVal(0),
            "prev_last": z3.IntVal(LAST_NONE),
        }
    )
    system = TransitionSystem(name=f"memory_pool_move[{variant}]", init=init)

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts: dict[str, Any] = {}
        for pool in ("a", "b"):
            for name in MOVE_POOL_INTS + MOVE_POOL_BOOLS:
                ghosts[f"prev_{name}_{pool}"] = state[f"{name}_{pool}"]
        ghosts.update(
            {
                "prev_created": state["created"],
                "prev_freed": state["freed"],
                "prev_last": state["last"],
            }
        )
        return system.updated(state, **{**ghosts, **updates})

    def allocate(pool: str, slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            nbytes = params["bytes"]
            created = state[f"blocks_{pool}"] == 0
            updates: dict[str, Any] = {
                f"blocks_{pool}": state[f"blocks_{pool}"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                f"offset_{pool}": state[f"offset_{pool}"] + nbytes,
                f"s{slot}act_{pool}": z3.BoolVal(True),
                f"s{slot}off_{pool}": state[f"offset_{pool}"],
                f"s{slot}bytes_{pool}": nbytes,
                f"alloc_{pool}": state[f"alloc_{pool}"] + nbytes,
                f"avail_{pool}": state[f"avail_{pool}"] + z3.If(created, z3.IntVal(BLOCK_SIZE), z3.IntVal(0)) - nbytes,
                f"hits_{pool}": state[f"hits_{pool}"] + z3.If(created, z3.IntVal(0), z3.IntVal(1)),
                f"misses_{pool}": state[f"misses_{pool}"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                f"peak_{pool}": z3.If(
                    state[f"peak_{pool}"] >= state[f"alloc_{pool}"] + nbytes,
                    state[f"peak_{pool}"],
                    state[f"alloc_{pool}"] + nbytes,
                ),
                "created": state["created"] + z3.If(created, z3.IntVal(1), z3.IntVal(0)),
                "last": z3.IntVal(LAST_ALLOCATE),
            }
            return successor(state, **updates)

        return action

    def allocate_guard(state: State, params: dict[str, Any], pool: str) -> Any:
        nbytes = params["bytes"]
        return z3.And(
            nbytes >= 1,
            nbytes <= BLOCK_SIZE,
            z3.Or(
                z3.And(
                    state[f"blocks_{pool}"] == 1,
                    state[f"offset_{pool}"] + nbytes <= BLOCK_SIZE,
                ),
                state[f"blocks_{pool}"] == 0,
            ),
        )

    def deallocate(pool: str, slot: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            recorded = state[f"s{slot}bytes_{pool}"]
            other_live = z3.Or(*[state[f"s{other}act_{pool}"] for other in range(SLOTS) if other != slot])
            return successor(
                state,
                **{
                    f"alloc_{pool}": z3.If(
                        state[f"alloc_{pool}"] >= recorded,
                        state[f"alloc_{pool}"] - recorded,
                        z3.IntVal(0),
                    ),
                    f"avail_{pool}": state[f"avail_{pool}"] + recorded,
                    f"offset_{pool}": z3.If(z3.Not(other_live), z3.IntVal(0), state[f"offset_{pool}"]),
                    f"s{slot}act_{pool}": z3.BoolVal(False),
                    "last": z3.IntVal(LAST_DEALLOCATE),
                },
            )

        return action

    for pool_name in ("a", "b"):
        for slot in range(SLOTS):
            system.add_action(
                f"allocate_{pool_name}{slot}",
                allocate(pool_name, slot),
                guard=lambda state, params, slot=slot, pool_name=pool_name: z3.And(
                    z3.Not(state[f"s{slot}act_{pool_name}"]), allocate_guard(state, params, pool_name)
                ),
                params=(("bytes", z3.IntSort()),),
            )
        for slot in range(SLOTS):
            system.add_action(
                f"deallocate_{pool_name}{slot}",
                deallocate(pool_name, slot),
                guard=lambda state, _params, slot=slot, pool_name=pool_name: state[f"s{slot}act_{pool_name}"],
            )

    def set_throw(pool: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            return successor(
                state,
                **{f"throw_{pool}": params["value"], "last": z3.IntVal(LAST_SET_THROW)},
            )

        return action

    for pool_name in ("a", "b"):
        system.add_action(
            f"set_throw_{pool_name}",
            set_throw(pool_name),
            params=(("value", z3.BoolSort()),),
        )

    def release_pool(
        state: State,
        pool: str,
        *,
        keep_throw: bool = True,
        keep_peak: bool = True,
        keep_hits: bool = False,
    ) -> dict[str, Any]:
        """The state ``release_noexcept()`` leaves for one pool."""
        updates: dict[str, Any] = {
            f"blocks_{pool}": z3.IntVal(0),
            f"offset_{pool}": z3.IntVal(0),
            f"alloc_{pool}": z3.IntVal(0),
            f"avail_{pool}": z3.IntVal(0),
        }
        if not keep_hits:
            updates[f"hits_{pool}"] = z3.IntVal(0)
            updates[f"misses_{pool}"] = z3.IntVal(0)
        for slot in range(SLOTS):
            updates[f"s{slot}act_{pool}"] = z3.BoolVal(False)
            updates[f"s{slot}off_{pool}"] = z3.IntVal(0)
            updates[f"s{slot}bytes_{pool}"] = z3.IntVal(0)
        if not keep_peak:
            updates[f"peak_{pool}"] = z3.IntVal(0)
        if not keep_throw:
            updates[f"throw_{pool}"] = z3.BoolVal(True)
        return updates

    def take_pool(state: State, source: str, target: str) -> dict[str, Any]:
        """``blocks_ = std::move(other.blocks_)`` plus the allocation map and totals."""
        updates: dict[str, Any] = {
            f"blocks_{target}": state[f"blocks_{source}"],
            f"offset_{target}": state[f"offset_{source}"],
            f"alloc_{target}": state[f"alloc_{source}"],
            f"avail_{target}": state[f"avail_{source}"],
        }
        for slot in range(SLOTS):
            updates[f"s{slot}act_{target}"] = state[f"s{slot}act_{source}"]
            updates[f"s{slot}off_{target}"] = state[f"s{slot}off_{source}"]
            updates[f"s{slot}bytes_{target}"] = state[f"s{slot}bytes_{source}"]
        return updates

    def transfer_counters(state: State, source: str, target: str) -> dict[str, Any]:
        return {
            f"hits_{target}": state[f"hits_{source}"],
            f"misses_{target}": state[f"misses_{source}"],
            f"peak_{target}": state[f"peak_{source}"],
            f"throw_{target}": state[f"throw_{source}"],
        }

    def move_construct(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates = take_pool(state, "a", "b")
        if variant == "buggy_move":
            # Commit 637c020: the old initialisers stopped after total_available_,
            # so the destination took defaults 0/0/0 and the in-class `true`.
            updates.update(
                {
                    "hits_b": z3.IntVal(0),
                    "misses_b": z3.IntVal(0),
                    "peak_b": z3.IntVal(0),
                    "throw_b": z3.BoolVal(True),
                }
            )
            updates.update(release_pool(state, "a", keep_throw=True, keep_peak=True, keep_hits=True))
        else:
            updates.update(transfer_counters(state, "a", "b"))
            updates.update(release_pool(state, "a", keep_throw=True, keep_peak=False))
        updates["last"] = z3.IntVal(LAST_MOVE_CONSTRUCT)
        return successor(state, **updates)

    system.add_action(
        "move_construct_a_to_b",
        move_construct,
        guard=lambda state, _params: z3.And(
            state["blocks_b"] == 0,
            state["alloc_b"] == 0,
            z3.Not(z3.Or(state["s0act_b"], state["s1act_b"])),
        ),
    )

    def move_assign(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates = take_pool(state, "a", "b")
        released = state["blocks_b"]
        if variant == "buggy_move":
            # clear() zeroed hits/misses but not peak; the old assignment then copied
            # blocks/map/totals only, so B kept its old peak and failure policy.
            updates.update(
                {
                    "hits_b": z3.IntVal(0),
                    "misses_b": z3.IntVal(0),
                }
            )
            updates.update(release_pool(state, "a", keep_throw=True, keep_peak=True, keep_hits=True))
        else:
            updates.update(transfer_counters(state, "a", "b"))
            updates.update(release_pool(state, "a", keep_throw=True, keep_peak=False))
        updates["freed"] = state["freed"] + released
        updates["last"] = z3.IntVal(LAST_MOVE_ASSIGN)
        return successor(state, **updates)

    system.add_action("move_assign_a_to_b", move_assign)

    def self_move(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        if variant == "buggy_self_move":
            return successor(
                state,
                **{
                    **release_pool(state, "a", keep_throw=True, keep_peak=True),
                    "freed": state["freed"] + state["blocks_a"],
                    "last": z3.IntVal(LAST_SELF_MOVE),
                },
            )
        return successor(state, last=z3.IntVal(LAST_SELF_MOVE))

    system.add_action("self_move_assign_a", self_move)

    def destroy(pool: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            return successor(
                state,
                **{
                    **release_pool(state, pool, keep_throw=True, keep_peak=False),
                    "freed": state["freed"] + state[f"blocks_{pool}"],
                    "last": z3.IntVal(LAST_DESTROY_A if pool == "a" else LAST_DESTROY_B),
                },
            )

        return action

    for pool_name in ("a", "b"):
        system.add_action(f"destroy_{pool_name}", destroy(pool_name))
    return system


def move_display(state: State) -> dict[str, Any]:
    return {
        "blocks_a": state["blocks_a"],
        "blocks_b": state["blocks_b"],
        "alloc_a": state["alloc_a"],
        "alloc_b": state["alloc_b"],
        "hits_a": state["hits_a"],
        "hits_b": state["hits_b"],
        "peak_a": state["peak_a"],
        "peak_b": state["peak_b"],
        "freed": state["freed"],
        "created": state["created"],
    }


def _pool_core(state: State, pool: str) -> list[Any]:
    return [state[f"{name}_{pool}"] for name in MOVE_POOL_INTS + MOVE_POOL_BOOLS]


def _pool_unchanged(state: State, pool: str) -> Any:
    return z3.And(
        *[state[f"{name}_{pool}"] == state[f"prev_{name}_{pool}"] for name in MOVE_POOL_INTS + MOVE_POOL_BOOLS]
    )


def _pool_zero(state: State, pool: str) -> Any:
    return z3.And(
        state[f"blocks_{pool}"] == 0,
        state[f"offset_{pool}"] == 0,
        state[f"alloc_{pool}"] == 0,
        state[f"avail_{pool}"] == 0,
        state[f"hits_{pool}"] == 0,
        state[f"misses_{pool}"] == 0,
        z3.Not(state[f"s0act_{pool}"]),
        z3.Not(state[f"s1act_{pool}"]),
    )


def _pool_transferred(state: State, source: str, target: str) -> Any:
    clauses = [
        state[f"blocks_{target}"] == state[f"blocks_{source}"],
        state[f"offset_{target}"] == state[f"offset_{source}"],
        state[f"alloc_{target}"] == state[f"alloc_{source}"],
        state[f"avail_{target}"] == state[f"avail_{source}"],
        state[f"hits_{target}"] == state[f"hits_{source}"],
        state[f"misses_{target}"] == state[f"misses_{source}"],
        state[f"peak_{target}"] == state[f"peak_{source}"],
        state[f"throw_{target}"] == state[f"throw_{source}"],
    ]
    for slot in range(SLOTS):
        clauses.extend(
            [
                state[f"s{slot}act_{target}"] == state[f"s{slot}act_{source}"],
                state[f"s{slot}off_{target}"] == state[f"s{slot}off_{source}"],
                state[f"s{slot}bytes_{target}"] == state[f"s{slot}bytes_{source}"],
            ]
        )
    return z3.And(*clauses)


def _move_inv_ownership(state: State, _step: int) -> Any:
    clauses: list[Any] = [
        state["blocks_a"] >= 0,
        state["blocks_a"] <= 1,
        state["blocks_b"] >= 0,
        state["blocks_b"] <= 1,
        state["created"] == state["blocks_a"] + state["blocks_b"] + state["freed"],
        state["freed"] >= 0,
    ]
    for pool in ("a", "b"):
        clauses.extend(
            [
                state[f"alloc_{pool}"] >= 0,
                state[f"avail_{pool}"] >= 0,
                state[f"alloc_{pool}"] + state[f"avail_{pool}"] == state[f"blocks_{pool}"] * BLOCK_SIZE,
                state[f"alloc_{pool}"] == _pool_allocated(state, pool),
                state[f"offset_{pool}"] >= 0,
                state[f"offset_{pool}"] <= BLOCK_SIZE,
                z3.Implies(
                    z3.Not(z3.Or(state[f"s0act_{pool}"], state[f"s1act_{pool}"])),
                    state[f"offset_{pool}"] == 0,
                ),
                z3.Implies(
                    state[f"blocks_{pool}"] == 0,
                    z3.Not(z3.Or(state[f"s0act_{pool}"], state[f"s1act_{pool}"])),
                ),
                z3.Implies(
                    state[f"blocks_{pool}"] == 0,
                    state[f"alloc_{pool}"] == 0,
                ),
            ]
        )
        for slot in range(SLOTS):
            clauses.append(
                z3.Implies(
                    state[f"s{slot}act_{pool}"],
                    z3.And(
                        state[f"blocks_{pool}"] == 1,
                        state[f"s{slot}off_{pool}"] >= 0,
                        state[f"s{slot}bytes_{pool}"] >= 1,
                        state[f"s{slot}off_{pool}"] + state[f"s{slot}bytes_{pool}"] <= BLOCK_SIZE,
                        state[f"s{slot}off_{pool}"] + state[f"s{slot}bytes_{pool}"] <= state[f"offset_{pool}"],
                    ),
                )
            )
    return z3.And(*clauses)


def _move_inv_construct(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MOVE_CONSTRUCT,
        z3.And(
            _pool_transferred_prev(state, "a", "b"),
            _pool_zero(state, "a"),
            state["throw_a"] == state["prev_throw_a"],
        ),
    )


def _move_inv_construct_no_free(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MOVE_CONSTRUCT,
        z3.And(
            state["freed"] == state["prev_freed"],
            state["created"] == state["prev_created"],
            state["blocks_a"] + state["blocks_b"] == state["prev_blocks_a"] + state["prev_blocks_b"],
        ),
    )


def _pool_transferred_prev(state: State, source: str, target: str) -> Any:
    clauses = [
        state[f"blocks_{target}"] == state[f"prev_blocks_{source}"],
        state[f"offset_{target}"] == state[f"prev_offset_{source}"],
        state[f"alloc_{target}"] == state[f"prev_alloc_{source}"],
        state[f"avail_{target}"] == state[f"prev_avail_{source}"],
        state[f"hits_{target}"] == state[f"prev_hits_{source}"],
        state[f"misses_{target}"] == state[f"prev_misses_{source}"],
        state[f"peak_{target}"] == state[f"prev_peak_{source}"],
        state[f"throw_{target}"] == state[f"prev_throw_{source}"],
    ]
    for slot in range(SLOTS):
        clauses.extend(
            [
                state[f"s{slot}act_{target}"] == state[f"prev_s{slot}act_{source}"],
                state[f"s{slot}off_{target}"] == state[f"prev_s{slot}off_{source}"],
                state[f"s{slot}bytes_{target}"] == state[f"prev_s{slot}bytes_{source}"],
            ]
        )
    return z3.And(*clauses)


def _move_inv_assign(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MOVE_ASSIGN,
        z3.And(
            _pool_transferred_prev(state, "a", "b"),
            _pool_zero(state, "a"),
            state["freed"] == state["prev_freed"] + state["prev_blocks_b"],
            state["created"] == state["prev_created"],
        ),
    )


def _move_inv_self_noop(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_SELF_MOVE,
        z3.And(_pool_unchanged(state, "a"), _pool_unchanged(state, "b")),
    )


def _move_inv_destroy(state: State, _step: int) -> Any:
    return z3.And(
        z3.Implies(
            state["last"] == LAST_DESTROY_A,
            z3.And(_pool_zero(state, "a"), state["freed"] == state["prev_freed"] + state["prev_blocks_a"]),
        ),
        z3.Implies(
            state["last"] == LAST_DESTROY_B,
            z3.And(_pool_zero(state, "b"), state["freed"] == state["prev_freed"] + state["prev_blocks_b"]),
        ),
    )


def _move_evidence(path: Path, model: z3.ModelRef, step: int = -1) -> str:
    return (
        f"A(blocks={_state_value(path, model, step, 'blocks_a')}, "
        f"alloc={_state_value(path, model, step, 'alloc_a')}, "
        f"hits={_state_value(path, model, step, 'hits_a')}, "
        f"peak={_state_value(path, model, step, 'peak_a')}, "
        f"throw={_state_value(path, model, step, 'throw_a')}), "
        f"B(blocks={_state_value(path, model, step, 'blocks_b')}, "
        f"alloc={_state_value(path, model, step, 'alloc_b')}, "
        f"hits={_state_value(path, model, step, 'hits_b')}, "
        f"peak={_state_value(path, model, step, 'peak_b')}, "
        f"throw={_state_value(path, model, step, 'throw_b')}), "
        f"created={_state_value(path, model, step, 'created')}, "
        f"freed={_state_value(path, model, step, 'freed')}"
    )


def move_checks() -> list[Check]:
    results: list[Check] = []
    fixed = build_move_system("fixed")
    fixed_path = symbolic_path(fixed, PROOF_DEPTH)
    buggy_move_path = symbolic_path(build_move_system("buggy_move"), PROOF_DEPTH)
    buggy_self_path = symbolic_path(build_move_system("buggy_self_move"), PROOF_DEPTH)

    proofs = [
        (
            "move construction transfers the pool and empties the source",
            _move_inv_construct,
            "memory_pool.cpp:49-70",
        ),
        (
            "move construction releases no block",
            _move_inv_construct_no_free,
            "memory_pool.cpp:49-70 (the blocks list is moved, not freed)",
        ),
        (
            "move assignment releases the destination once and takes the source",
            _move_inv_assign,
            "memory_pool.cpp:72-93 (release_noexcept, then transfer)",
        ),
        (
            "every block has one owner or has been released once",
            _move_inv_ownership,
            "memory_pool.cpp:49-93 (created == owned by A + owned by B + released)",
        ),
        (
            "self move assignment changes nothing",
            _move_inv_self_noop,
            "memory_pool.cpp:73 (if (this != &other))",
        ),
        (
            "the destructor releases only the blocks the pool still owns",
            _move_inv_destroy,
            "memory_pool.cpp:45-47,282-300",
        ),
    ]
    for name, invariant, detail in proofs:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION_MOVE,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=move_display,
            )
        )

    move_witness = concrete_path(
        fixed,
        [
            ("allocate_a0", {"bytes": 1000}),
            ("allocate_a1", {"bytes": 2000}),
            ("set_throw_a", {"value": False}),
            ("move_construct_a_to_b", {}),
            ("deallocate_b1", {}),
            ("deallocate_b0", {}),
            ("destroy_b", {}),
        ],
    )
    results.append(
        run_check(
            move_witness,
            component=DESCRIPTION_MOVE,
            name="move witness: destination owns the 3000 live bytes, deallocates and releases once",
            kind="witness",
            expected="sat",
            query=z3.And(
                move_witness.states[4]["alloc_b"] == 3000,
                move_witness.states[4]["hits_b"] == 1,
                move_witness.states[4]["misses_b"] == 1,
                move_witness.states[4]["peak_b"] == 3000,
                move_witness.states[4]["throw_b"] == z3.BoolVal(False),
                move_witness.states[4]["blocks_a"] == 0,
                move_witness.states[4]["alloc_a"] == 0,
                move_witness.states[-1]["blocks_b"] == 0,
                move_witness.states[-1]["freed"] == 1,
                move_witness.states[-1]["created"] == 1,
            ),
            detail="memory_pool.cpp:49-70,184-252,282-300",
            display=move_display,
            evidence=lambda model: _move_evidence(move_witness, model),
        )
    )

    assign_witness = concrete_path(
        fixed,
        [
            ("allocate_a0", {"bytes": 1000}),
            ("allocate_b0", {"bytes": 500}),
            ("move_assign_a_to_b", {}),
        ],
    )
    results.append(
        run_check(
            assign_witness,
            component=DESCRIPTION_MOVE,
            name="move assignment witness: the old destination block is released exactly once",
            kind="witness",
            expected="sat",
            query=z3.And(
                assign_witness.states[-1]["blocks_b"] == 1,
                assign_witness.states[-1]["alloc_b"] == 1000,
                assign_witness.states[-1]["blocks_a"] == 0,
                assign_witness.states[-1]["freed"] == 1,
                assign_witness.states[-1]["created"] == 2,
                assign_witness.states[-1]["created"]
                == assign_witness.states[-1]["blocks_a"]
                + assign_witness.states[-1]["blocks_b"]
                + assign_witness.states[-1]["freed"],
            ),
            detail="memory_pool.cpp:72-93",
            display=move_display,
            evidence=lambda model: _move_evidence(assign_witness, model),
        )
    )

    moved_from_destroy = concrete_path(
        fixed,
        [
            ("allocate_a0", {"bytes": 1000}),
            ("move_construct_a_to_b", {}),
            ("destroy_a", {}),
        ],
    )
    results.append(
        run_check(
            moved_from_destroy,
            component=DESCRIPTION_MOVE,
            name="moved-from destructor witness: it releases nothing the destination owns",
            kind="witness",
            expected="sat",
            query=z3.And(
                moved_from_destroy.states[-1]["freed"] == 0,
                moved_from_destroy.states[-1]["blocks_b"] == 1,
                moved_from_destroy.states[-1]["alloc_b"] == 1000,
                moved_from_destroy.states[-1]["blocks_a"] == 0,
            ),
            detail="memory_pool.cpp:63-69 (source is cleared, not freed)",
            display=move_display,
            evidence=lambda model: _move_evidence(moved_from_destroy, model),
        )
    )

    # Historical defect 637c020: the old move initialisers transferred blocks/map and
    # the two totals only. The destination kept hits=0, misses=0, peak=0 and the
    # default throw_on_failure=true; the moved-from pool kept its hits/misses/peak.
    buggy_move = build_move_system("buggy_move")
    move_replay = concrete_path(
        buggy_move,
        [
            ("set_throw_a", {"value": False}),
            ("allocate_a0", {"bytes": 1000}),
            ("allocate_a1", {"bytes": 2000}),
            ("move_construct_a_to_b", {}),
        ],
    )
    results.append(
        run_check(
            move_replay,
            component=DESCRIPTION_MOVE,
            name="historical move bug: destination reports hits=0 misses=0 peak=0 and the default failure policy",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                move_replay.states[-1]["blocks_b"] == 1,
                move_replay.states[-1]["alloc_b"] == 3000,
                move_replay.states[-1]["hits_b"] == 0,
                move_replay.states[-1]["misses_b"] == 0,
                move_replay.states[-1]["peak_b"] == 0,
                move_replay.states[-1]["throw_b"] == z3.BoolVal(True),
                move_replay.states[-1]["hits_a"] == 1,
                move_replay.states[-1]["misses_a"] == 1,
                move_replay.states[-1]["peak_a"] == 3000,
                move_replay.states[-1]["throw_a"] == z3.BoolVal(False),
                move_replay.states[-1]["blocks_a"] == 0,
            ),
            detail="commit 637c020: measured source hits=1 misses=1 peak=3000, moved hits=0 misses=0 peak=0, flag 1",
            display=move_display,
            evidence=lambda model: _move_evidence(move_replay, model),
        )
    )

    # Defensive mutant: removing the `this != &other` guard makes self-move-assignment
    # release the pool's own blocks, so live allocations are silently freed and the
    # caller's pointers are gone. The fixed model's no-op proof rejects this.
    self_move = concrete_path(
        build_move_system("buggy_self_move"),
        [
            ("allocate_a0", {"bytes": 1000}),
            ("self_move_assign_a", {}),
        ],
    )
    results.append(
        run_check(
            self_move,
            component=DESCRIPTION_MOVE,
            name="sanity: self move assignment without the guard frees the live allocation",
            kind="sanity",
            expected="sat",
            query=z3.And(
                self_move.states[1]["alloc_a"] == 1000,
                self_move.states[1]["s0act_a"],
                self_move.states[-1]["blocks_a"] == 0,
                self_move.states[-1]["alloc_a"] == 0,
                self_move.states[-1]["freed"] == 1,
                self_move.states[-1]["created"] == 1,
            ),
            detail="memory_pool.cpp:73; the guard prevents destructing the pool being assigned to itself",
            display=move_display,
            evidence=lambda model: _move_evidence(self_move, model),
        )
    )

    # Mutants of the fixed invariants: the same proof queries must come back SAT.
    results.append(
        run_check(
            buggy_move_path,
            component=DESCRIPTION_MOVE,
            name="sanity: pre-fix move violates the transfer invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(buggy_move_path, _move_inv_construct),
            detail="the transfer proof must reject a move that drops counters and the failure policy",
            display=move_display,
        )
    )
    results.append(
        run_check(
            buggy_self_path,
            component=DESCRIPTION_MOVE,
            name="sanity: unguarded self move breaks the no-op invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(buggy_self_path, _move_inv_self_noop),
            detail="the self-move proof must reject the body without the this != &other guard",
            display=move_display,
        )
    )
    return results


def checks() -> list[Check]:
    return [*lifecycle_checks(), *move_checks()]
