"""Bounded models of ``cuda::memory::Buffer<T>`` and ``cuda::memory::unique_ptr<T>``.

Source of truth (line numbers from the tree at verification time, HEAD 66424e4):

* ``include/cuda/memory/buffer-inl.h:115-134`` -- ``Buffer<T>::resize``: early
  return when the size is unchanged, allocate the replacement **before**
  releasing the original, then publish ``data_`` and ``size_``.  Commit
  ``1482b8a`` records the pre-fix order: free the old block, publish
  ``size_ = new_size``, then ``cudaMalloc``.  A failed allocation therefore left
  ``data_`` pointing at a freed block (the destructor then freed it a second
  time) and reported a size the object did not own.  ``resize`` did not appear
  in any call path, which is why the defect survived.
* ``include/cuda/memory/buffer-inl.h:56-89`` -- construction allocates
  ``count * sizeof(T)`` bytes, move construction and move assignment transfer
  ``data_``/``size_`` and clear the source; a self move assignment is guarded by
  ``this != &other``.
* ``include/cuda/memory/buffer-inl.h:101-107`` -- ``release()`` returns the
  pointer and clears the object; nothing else owns it, so an ignored return
  value leaks.
* ``include/cuda/memory/unique_ptr.h:24-92`` -- construction (count zero leaves
  the pointer null), move construction/assignment, ``release()`` (ownership
  handed to the caller), ``reset()`` (free the current pointer, take the new
  one), ``swap`` and the destructor.  Commit ``70df2f2`` documents that the
  header had no documentation and that a test leaked 4 MB per run by ignoring
  ``release()``'s return value; the code itself has no recorded ownership
  defect.

Both models share a bounded block table: three device blocks identified by a
fresh monotone id, each in one of the states *unallocated*, *owned by A*, *owned
by B*, *released to the caller* or *freed*.  A fourth or double release is a
``faults`` increment; the fixed systems prove it never happens.  A pointer is
just the block id, so address reuse after a free is not modelled (a stale
pointer cannot be told apart from a reused address).  ``copy_from``/``copy_to``
and ``swap`` are out of scope; the modelled operations are exactly the
ownership/lifecycle API.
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
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION_BUFFER = "memory/Buffer"
DESCRIPTION_UNIQUE = "memory/unique_ptr"

BLOCKS = 3
IDS = (1, 2, 3)
PROOF_DEPTH = 5

FREE = 0
OWNED_A = 1
OWNED_B = 2
RELEASED = 3
FREED = 4

BUFFER_VARIANT = Literal["fixed", "buggy_resize", "buggy_self_move"]
UNIQUE_VARIANT = Literal["fixed", "buggy_self_move"]

LAST_NONE = 0
LAST_ALLOCATE = 1
LAST_RESIZE_OK = 2
LAST_RESIZE_FAIL = 3
LAST_RESIZE_SAME = 4
LAST_MOVE_CONSTRUCT = 5
LAST_MOVE_ASSIGN = 6
LAST_SELF_MOVE = 7
LAST_RELEASE = 8
LAST_DESTROY = 9
LAST_CALLER_FREE = 10
LAST_CONSTRUCT = 11
LAST_RESET = 12
LAST_DESTROY_A = 13
LAST_DESTROY_B = 14

BUFFER_INTS = ("data_a", "size_a", "data_b", "size_b", "b1", "b2", "b3", "created", "freed", "faults", "error")
UNIQUE_INTS = ("ptr_a", "ptr_b", "b1", "b2", "b3", "created", "freed", "faults")


def _block_state(state: State, pid: Any) -> Any:
    return z3.If(
        pid == 0,
        z3.IntVal(FREE),
        z3.If(
            pid == 1,
            state["b1"],
            z3.If(pid == 2, state["b2"], z3.If(pid == 3, state["b3"], z3.IntVal(FREE))),
        ),
    )


def _update_block(state: State, pid: Any, value: Any) -> dict[str, Any]:
    return {f"b{block}": z3.If(pid == block, value, state[f"b{block}"]) for block in IDS}


def _owns(state: State, pid: Any, owner: int) -> Any:
    return z3.And(pid > 0, _block_state(state, pid) == owner)


def _free_updates(state: State, pid: Any, owner: int) -> dict[str, Any]:
    owned = _owns(state, pid, owner)
    updates: dict[str, Any] = {}
    for block in IDS:
        updates[f"b{block}"] = z3.If(
            pid == block,
            z3.If(owned, z3.IntVal(FREED), state[f"b{block}"]),
            state[f"b{block}"],
        )
    updates["freed"] = state["freed"] + z3.If(owned, z3.IntVal(1), z3.IntVal(0))
    updates["faults"] = state["faults"] + z3.If(z3.And(pid > 0, z3.Not(owned)), z3.IntVal(1), z3.IntVal(0))
    return updates


def _census(state: State) -> Any:
    return z3.Sum([z3.If(state[f"b{block}"] == FREED, z3.IntVal(1), z3.IntVal(0)) for block in IDS])


def _allocated_census(state: State) -> Any:
    return z3.Sum([z3.If(state[f"b{block}"] != FREE, z3.IntVal(1), z3.IntVal(0)) for block in IDS])


# ---------------------------------------------------------------------------
# Buffer<T>
# ---------------------------------------------------------------------------


def build_buffer_system(variant: BUFFER_VARIANT = "fixed") -> TransitionSystem:
    init: dict[str, Any] = {
        "data_a": z3.IntVal(0),
        "size_a": z3.IntVal(0),
        "data_b": z3.IntVal(0),
        "size_b": z3.IntVal(0),
        "b1": z3.IntVal(FREE),
        "b2": z3.IntVal(FREE),
        "b3": z3.IntVal(FREE),
        "created": z3.IntVal(0),
        "freed": z3.IntVal(0),
        "faults": z3.IntVal(0),
        "error": z3.IntVal(0),
        "last": z3.IntVal(LAST_NONE),
        "last_size": z3.IntVal(0),
        "last_data": z3.IntVal(0),
    }
    init.update({f"prev_{name}": z3.IntVal(0) for name in BUFFER_INTS})
    system = TransitionSystem(name=f"buffer[{variant}]", init=init)

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {f"prev_{name}": state[name] for name in BUFFER_INTS}
        return system.updated(state, **{**ghosts, **updates})

    def allocate(obj: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            new_id = state["created"] + 1
            updates = _update_block(state, new_id, z3.IntVal(OWNED_A if obj == "a" else OWNED_B))
            updates.update(
                {
                    f"data_{obj}": new_id,
                    f"size_{obj}": params["count"],
                    "created": state["created"] + 1,
                    "last": z3.IntVal(LAST_ALLOCATE),
                }
            )
            return successor(state, **updates)

        return action

    for obj in ("a", "b"):
        system.add_action(
            f"allocate_{obj}",
            allocate(obj),
            guard=lambda state, params, obj=obj: z3.And(
                state[f"data_{obj}"] == 0,
                params["count"] >= 1,
                state["created"] < BLOCKS,
            ),
            params=(("count", z3.IntSort()),),
        )

    def resize_same(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            last=z3.IntVal(LAST_RESIZE_SAME),
            last_size=params["new_size"],
            last_data=state["data_a"],
        )

    system.add_action(
        "resize_same",
        resize_same,
        guard=lambda state, params: z3.And(params["new_size"] >= 0, params["new_size"] == state["size_a"]),
        params=(("new_size", z3.IntSort()),),
    )

    def resize_fail(state: State, params: dict[str, Any]) -> dict[str, Any]:
        new_size = params["new_size"]
        if variant == "buggy_resize":
            updates = _free_updates(state, state["data_a"], OWNED_A)
            updates.update(
                {
                    "size_a": new_size,
                    "error": z3.IntVal(1),
                    "last": z3.IntVal(LAST_RESIZE_FAIL),
                    "last_size": new_size,
                }
            )
            return successor(state, **updates)
        return successor(
            state,
            error=z3.IntVal(1),
            last=z3.IntVal(LAST_RESIZE_FAIL),
            last_size=new_size,
        )

    system.add_action(
        "resize_fail",
        resize_fail,
        guard=lambda state, params: z3.And(
            params["new_size"] >= 1,
            params["new_size"] != state["size_a"],
        ),
        params=(("new_size", z3.IntSort()),),
    )

    def resize_ok(state: State, params: dict[str, Any]) -> dict[str, Any]:
        new_size = params["new_size"]
        old = state["data_a"]
        replacement = state["created"] + 1
        old_owned = _owns(state, old, OWNED_A)
        updates: dict[str, Any] = {}
        for block in IDS:
            freed_old = old == block
            new_block = z3.And(new_size > 0, replacement == block)
            updates[f"b{block}"] = z3.If(
                freed_old,
                z3.IntVal(FREED),
                z3.If(new_block, z3.IntVal(OWNED_A), state[f"b{block}"]),
            )
        updates.update(
            {
                "data_a": z3.If(new_size > 0, replacement, z3.IntVal(0)),
                "size_a": new_size,
                "created": state["created"] + z3.If(new_size > 0, z3.IntVal(1), z3.IntVal(0)),
                "freed": state["freed"] + z3.If(old_owned, z3.IntVal(1), z3.IntVal(0)),
                "faults": state["faults"] + z3.If(z3.And(old > 0, z3.Not(old_owned)), z3.IntVal(1), z3.IntVal(0)),
                "error": z3.IntVal(0),
                "last": z3.IntVal(LAST_RESIZE_OK),
                "last_size": new_size,
                "last_data": z3.If(new_size > 0, replacement, z3.IntVal(0)),
            }
        )
        return successor(state, **updates)

    system.add_action(
        "resize_ok",
        resize_ok,
        guard=lambda state, params: z3.And(
            params["new_size"] >= 0,
            params["new_size"] != state["size_a"],
            z3.Implies(params["new_size"] > 0, state["created"] < BLOCKS),
        ),
        params=(("new_size", z3.IntSort()),),
    )

    def move_construct(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates = {
            f"b{block}": z3.If(
                _block_state(state, state["data_a"]) == OWNED_A,
                z3.If(state["data_a"] == block, z3.IntVal(OWNED_B), state[f"b{block}"]),
                state[f"b{block}"],
            )
            for block in IDS
        }
        updates.update(
            {
                "data_b": state["data_a"],
                "size_b": state["size_a"],
                "data_a": z3.IntVal(0),
                "size_a": z3.IntVal(0),
                "last": z3.IntVal(LAST_MOVE_CONSTRUCT),
            }
        )
        return successor(state, **updates)

    system.add_action(
        "move_construct_a_to_b",
        move_construct,
        guard=lambda state, _params: z3.And(state["data_b"] == 0, state["size_b"] == 0),
    )

    def move_assign(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        for block in IDS:
            freed_b = z3.And(state["data_b"] == block, state["b" + str(block)] == OWNED_B)
            transferred = z3.And(state["data_a"] == block, state["b" + str(block)] == OWNED_A)
            updates[f"b{block}"] = z3.If(
                freed_b,
                z3.IntVal(FREED),
                z3.If(transferred, z3.IntVal(OWNED_B), state[f"b{block}"]),
            )
        updates.update(
            {
                "data_b": state["data_a"],
                "size_b": state["size_a"],
                "data_a": z3.IntVal(0),
                "size_a": z3.IntVal(0),
                "freed": state["freed"] + z3.If(_owns(state, state["data_b"], OWNED_B), z3.IntVal(1), z3.IntVal(0)),
                "faults": state["faults"]
                + z3.If(
                    z3.And(state["data_b"] > 0, z3.Not(_owns(state, state["data_b"], OWNED_B))),
                    z3.IntVal(1),
                    z3.IntVal(0),
                ),
                "last": z3.IntVal(LAST_MOVE_ASSIGN),
            }
        )
        return successor(state, **updates)

    system.add_action("move_assign_a_to_b", move_assign)

    def self_move(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        if variant == "buggy_self_move":
            updates = _free_updates(state, state["data_a"], OWNED_A)
            updates.update(
                {
                    "data_a": z3.IntVal(0),
                    "size_a": z3.IntVal(0),
                    "last": z3.IntVal(LAST_SELF_MOVE),
                }
            )
            return successor(state, **updates)
        return successor(state, last=z3.IntVal(LAST_SELF_MOVE))

    system.add_action("self_move_a", self_move)

    def release(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        owned = _owns(state, state["data_a"], OWNED_A)
        updates: dict[str, Any] = {}
        for block in IDS:
            updates[f"b{block}"] = z3.If(
                z3.And(owned, state["data_a"] == block),
                z3.IntVal(RELEASED),
                state[f"b{block}"],
            )
        updates.update(
            {
                "data_a": z3.IntVal(0),
                "size_a": z3.IntVal(0),
                "last": z3.IntVal(LAST_RELEASE),
            }
        )
        return successor(state, **updates)

    system.add_action(
        "release_a",
        release,
        guard=lambda state, _params: state["data_a"] > 0,
    )

    def caller_free(_state: State, params: dict[str, Any]) -> dict[str, Any]:
        pid = params["pid"]
        return successor(
            _state,
            **{
                **{f"b{block}": z3.If(pid == block, z3.IntVal(FREED), _state[f"b{block}"]) for block in IDS},
                "freed": _state["freed"] + 1,
                "last": z3.IntVal(LAST_CALLER_FREE),
            },
        )

    system.add_action(
        "caller_free",
        caller_free,
        guard=lambda state, params: z3.And(
            params["pid"] >= 1,
            params["pid"] <= BLOCKS,
            _block_state(state, params["pid"]) == RELEASED,
        ),
        params=(("pid", z3.IntSort()),),
    )

    def destroy(obj: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            updates = _free_updates(state, state[f"data_{obj}"], OWNED_A if obj == "a" else OWNED_B)
            updates.update(
                {
                    f"data_{obj}": z3.IntVal(0),
                    f"size_{obj}": z3.IntVal(0),
                    "last": z3.IntVal(LAST_DESTROY_A if obj == "a" else LAST_DESTROY_B),
                }
            )
            return successor(state, **updates)

        return action

    for obj in ("a", "b"):
        system.add_action(f"destroy_{obj}", destroy(obj))
    return system


def _buffer_evidence(path: Path, model: z3.ModelRef, step: int = -1) -> str:
    return (
        f"A(data={eval_expr(model, path.states[step]['data_a'])}, "
        f"size={eval_expr(model, path.states[step]['size_a'])}), "
        f"B(data={eval_expr(model, path.states[step]['data_b'])}, "
        f"size={eval_expr(model, path.states[step]['size_b'])}), "
        f"blocks=[{eval_expr(model, path.states[step]['b1'])},"
        f"{eval_expr(model, path.states[step]['b2'])},{eval_expr(model, path.states[step]['b3'])}], "
        f"created={eval_expr(model, path.states[step]['created'])}, "
        f"freed={eval_expr(model, path.states[step]['freed'])}, "
        f"faults={eval_expr(model, path.states[step]['faults'])}"
    )


def _buffer_display(state: State) -> dict[str, Any]:
    return {
        "data_a": state["data_a"],
        "size_a": state["size_a"],
        "data_b": state["data_b"],
        "size_b": state["size_b"],
        "b1": state["b1"],
        "b2": state["b2"],
        "b3": state["b3"],
        "created": state["created"],
        "freed": state["freed"],
        "faults": state["faults"],
    }


def _buffer_inv_ownership(state: State, _step: int) -> Any:
    clauses: list[Any] = [
        state["created"] >= 0,
        state["created"] <= BLOCKS,
        state["freed"] >= 0,
        state["freed"] <= BLOCKS,
        state["faults"] == 0,
        state["created"] == _allocated_census(state),
        state["freed"] == _census(state),
        z3.Or(state["size_a"] == 0, state["data_a"] > 0),
        z3.Or(state["size_b"] == 0, state["data_b"] > 0),
        z3.Implies(state["data_a"] > 0, z3.And(state["data_a"] <= state["created"], state["size_a"] > 0)),
        z3.Implies(state["data_b"] > 0, z3.And(state["data_b"] <= state["created"], state["size_b"] > 0)),
        z3.Implies(state["data_a"] > 0, _block_state(state, state["data_a"]) == OWNED_A),
        z3.Implies(state["data_b"] > 0, _block_state(state, state["data_b"]) == OWNED_B),
        z3.Implies(state["data_a"] == 0, state["size_a"] == 0),
        z3.Implies(state["data_b"] == 0, state["size_b"] == 0),
    ]
    for block in IDS:
        clauses.append(
            z3.Implies(
                block > state["created"],
                state[f"b{block}"] == FREE,
            )
        )
        clauses.append(
            z3.Implies(
                block <= state["created"],
                z3.Or(*[state[f"b{block}"] == value for value in (OWNED_A, OWNED_B, RELEASED, FREED)]),
            )
        )
    return z3.And(*clauses)


def _buffer_inv_resize_failure(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RESIZE_FAIL,
        z3.And(
            state["data_a"] == state["prev_data_a"],
            state["size_a"] == state["prev_size_a"],
            state["created"] == state["prev_created"],
            state["freed"] == state["prev_freed"],
            state["faults"] == state["prev_faults"],
            z3.And(*[state[f"b{block}"] == state[f"prev_b{block}"] for block in IDS]),
            state["error"] == 1,
        ),
    )


def _buffer_inv_resize_success(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RESIZE_OK,
        z3.And(
            state["size_a"] == state["last_size"],
            state["data_a"] == state["last_data"],
            state["last_size"] >= 0,
            z3.Implies(state["last_size"] == 0, state["data_a"] == 0),
            z3.Implies(state["last_size"] > 0, _block_state(state, state["data_a"]) == OWNED_A),
            state["created"] == state["prev_created"] + z3.If(state["last_size"] > 0, z3.IntVal(1), z3.IntVal(0)),
            state["freed"] == state["prev_freed"] + z3.If(state["prev_data_a"] > 0, z3.IntVal(1), z3.IntVal(0)),
            state["faults"] == state["prev_faults"],
            state["error"] == 0,
        ),
    )


def _buffer_transfer_blocks(state: State, owner: int, target: int) -> Any:
    return z3.And(
        *[
            state[f"b{block}"] == z3.If(state[f"prev_b{block}"] == owner, z3.IntVal(target), state[f"prev_b{block}"])
            for block in IDS
        ]
    )


def _buffer_inv_move_construct(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MOVE_CONSTRUCT,
        z3.And(
            state["data_b"] == state["prev_data_a"],
            state["size_b"] == state["prev_size_a"],
            state["data_a"] == 0,
            state["size_a"] == 0,
            state["created"] == state["prev_created"],
            state["freed"] == state["prev_freed"],
            state["faults"] == state["prev_faults"],
            _buffer_transfer_blocks(state, OWNED_A, OWNED_B),
        ),
    )


def _buffer_inv_move_assign(state: State, _step: int) -> Any:
    released_b = z3.If(state["prev_data_b"] > 0, z3.IntVal(1), z3.IntVal(0))
    clauses = [
        state["data_b"] == state["prev_data_a"],
        state["size_b"] == state["prev_size_a"],
        state["data_a"] == 0,
        state["size_a"] == 0,
        state["created"] == state["prev_created"],
        state["freed"] == state["prev_freed"] + released_b,
        state["faults"] == state["prev_faults"],
    ]
    for block in IDS:
        previous = state[f"prev_b{block}"]
        released = z3.And(state["prev_data_b"] == block, previous == OWNED_B)
        transferred = z3.And(state["prev_data_a"] == block, previous == OWNED_A)
        clauses.append(
            state[f"b{block}"] == z3.If(released, z3.IntVal(FREED), z3.If(transferred, z3.IntVal(OWNED_B), previous))
        )
    return z3.Implies(state["last"] == LAST_MOVE_ASSIGN, z3.And(*clauses))


def _buffer_inv_self_noop(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_SELF_MOVE,
        z3.And(*[state[name] == state[f"prev_{name}"] for name in BUFFER_INTS]),
    )


def _buffer_inv_release(state: State, _step: int) -> Any:
    clauses = [
        state["data_a"] == 0,
        state["size_a"] == 0,
        state["freed"] == state["prev_freed"],
        state["faults"] == state["prev_faults"],
        state["created"] == state["prev_created"],
    ]
    for block in IDS:
        released = z3.And(state["prev_data_a"] == block, state["prev_b" + str(block)] == OWNED_A)
        clauses.append(state[f"b{block}"] == z3.If(released, z3.IntVal(RELEASED), state[f"prev_b{block}"]))
    return z3.Implies(state["last"] == LAST_RELEASE, z3.And(*clauses))


def _buffer_inv_destroy(state: State, _step: int) -> Any:
    clauses: list[Any] = []
    for obj, owner, last in (("a", OWNED_A, LAST_DESTROY_A), ("b", OWNED_B, LAST_DESTROY_B)):
        released = z3.If(state[f"prev_data_{obj}"] > 0, z3.IntVal(1), z3.IntVal(0))
        block_clauses = []
        for block in IDS:
            freed = z3.And(state[f"prev_data_{obj}"] == block, state[f"prev_b{block}"] == owner)
            block_clauses.append(state[f"b{block}"] == z3.If(freed, z3.IntVal(FREED), state[f"prev_b{block}"]))
        clauses.append(
            z3.Implies(
                state["last"] == last,
                z3.And(
                    state[f"data_{obj}"] == 0,
                    state[f"size_{obj}"] == 0,
                    state["freed"] == state["prev_freed"] + released,
                    state["faults"] == state["prev_faults"],
                    z3.And(*block_clauses),
                ),
            )
        )
    return z3.And(*clauses)


def buffer_checks() -> list[Check]:
    results: list[Check] = []
    fixed = build_buffer_system("fixed")
    fixed_path = symbolic_path(fixed, PROOF_DEPTH)
    buggy_resize_path = symbolic_path(build_buffer_system("buggy_resize"), PROOF_DEPTH)
    buggy_self_path = symbolic_path(build_buffer_system("buggy_self_move"), PROOF_DEPTH)

    proofs = [
        (
            "a non-empty buffer owns exactly one live block and an empty buffer owns none",
            _buffer_inv_ownership,
            "buffer-inl.h:56-107 (data_ and size_ are published together)",
        ),
        (
            "a failed resize leaves the buffer exactly as it was",
            _buffer_inv_resize_failure,
            "buffer-inl.h:120-134; commit 1482b8a",
        ),
        (
            "a successful resize publishes one new live block and releases the old one once",
            _buffer_inv_resize_success,
            "buffer-inl.h:125-133",
        ),
        (
            "move construction transfers ownership and releases nothing",
            _buffer_inv_move_construct,
            "buffer-inl.h:70-75",
        ),
        (
            "move assignment releases the destination block once and takes the source",
            _buffer_inv_move_assign,
            "buffer-inl.h:78-89",
        ),
        (
            "self move assignment changes nothing",
            _buffer_inv_self_noop,
            "buffer-inl.h:79 (if (this != &other))",
        ),
        (
            "release transfers the block to the caller without freeing it",
            _buffer_inv_release,
            "buffer-inl.h:101-107",
        ),
        (
            "the destructor frees exactly the block the buffer owns",
            _buffer_inv_destroy,
            "buffer-inl.h:63-67",
        ),
    ]
    for name, invariant, detail in proofs:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION_BUFFER,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=_buffer_display,
            )
        )

    failed_resize = concrete_path(
        fixed,
        [
            ("allocate_a", {"count": 16}),
            ("resize_fail", {"new_size": 4096}),
        ],
    )
    results.append(
        run_check(
            failed_resize,
            component=DESCRIPTION_BUFFER,
            name="failed resize witness: the 16-element buffer survives the exception",
            kind="witness",
            expected="sat",
            query=z3.And(
                failed_resize.states[-1]["data_a"] == 1,
                failed_resize.states[-1]["size_a"] == 16,
                failed_resize.states[-1]["b1"] == OWNED_A,
                failed_resize.states[-1]["created"] == 1,
                failed_resize.states[-1]["freed"] == 0,
                failed_resize.states[-1]["error"] == 1,
            ),
            detail="commit 1482b8a: allocate before releasing and publish after success",
            display=_buffer_display,
            evidence=lambda model: _buffer_evidence(failed_resize, model),
        )
    )

    move_chain = concrete_path(
        fixed,
        [
            ("allocate_a", {"count": 16}),
            ("move_construct_a_to_b", {}),
            ("destroy_b", {}),
        ],
    )
    results.append(
        run_check(
            move_chain,
            component=DESCRIPTION_BUFFER,
            name="move witness: construction transfers the block, destruction releases it once",
            kind="witness",
            expected="sat",
            query=z3.And(
                move_chain.states[2]["data_b"] == 1,
                move_chain.states[2]["data_a"] == 0,
                move_chain.states[-1]["b1"] == FREED,
                move_chain.states[-1]["created"] == 1,
                move_chain.states[-1]["freed"] == 1,
                move_chain.states[-1]["faults"] == 0,
            ),
            detail="buffer-inl.h:70-75,63-67",
            display=_buffer_display,
            evidence=lambda model: _buffer_evidence(move_chain, model),
        )
    )

    release_leak = concrete_path(
        fixed,
        [
            ("allocate_a", {"count": 16}),
            ("release_a", {}),
            ("destroy_a", {}),
        ],
    )
    results.append(
        run_check(
            release_leak,
            component=DESCRIPTION_BUFFER,
            name="release witness (non-empty): an ignored release leaves the block to the caller",
            kind="witness",
            expected="sat",
            query=z3.And(
                release_leak.states[2]["data_a"] == 0,
                release_leak.states[2]["b1"] == RELEASED,
                release_leak.states[-1]["b1"] == RELEASED,
                release_leak.states[-1]["created"] == 1,
                release_leak.states[-1]["freed"] == 0,
            ),
            detail="buffer-inl.h:101-107 (nothing else owns the returned pointer)",
            display=_buffer_display,
            evidence=lambda model: _buffer_evidence(release_leak, model),
        )
    )

    # Historical defect 1482b8a: free the old block and publish size_ before the
    # replacement allocation is known to have succeeded.
    buggy_resize = build_buffer_system("buggy_resize")
    resize_replay = concrete_path(
        buggy_resize,
        [
            ("allocate_a", {"count": 16}),
            ("resize_fail", {"new_size": 4096}),
            ("destroy_a", {}),
        ],
    )
    results.append(
        run_check(
            resize_replay,
            component=DESCRIPTION_BUFFER,
            name="historical resize bug: the failed resize frees the old block, then the destructor frees it again",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                resize_replay.states[2]["data_a"] == 1,
                resize_replay.states[2]["size_a"] == 4096,
                resize_replay.states[2]["b1"] == FREED,
                resize_replay.states[-1]["faults"] == 1,
                resize_replay.states[-1]["freed"] == 1,
            ),
            detail=(
                "commit 1482b8a: free first, publish size_=4096, cudaMalloc fails; "
                "~Buffer cudaFree()s the freed pointer"
            ),
            display=_buffer_display,
            evidence=lambda model: _buffer_evidence(resize_replay, model),
        )
    )

    self_move = concrete_path(
        build_buffer_system("buggy_self_move"),
        [
            ("allocate_a", {"count": 16}),
            ("self_move_a", {}),
        ],
    )
    results.append(
        run_check(
            self_move,
            component=DESCRIPTION_BUFFER,
            name="sanity: self move assignment without the guard frees the buffer",
            kind="sanity",
            expected="sat",
            query=z3.And(
                self_move.states[1]["data_a"] == 1,
                self_move.states[-1]["data_a"] == 0,
                self_move.states[-1]["b1"] == FREED,
                self_move.states[-1]["freed"] == 1,
            ),
            detail="buffer-inl.h:79; the guard prevents the move-assignment body freeing its own block",
            display=_buffer_display,
            evidence=lambda model: _buffer_evidence(self_move, model),
        )
    )
    results.append(
        run_check(
            buggy_resize_path,
            component=DESCRIPTION_BUFFER,
            name="sanity: pre-fix resize violates the failed-resize invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(buggy_resize_path, _buffer_inv_resize_failure),
            detail="the failed-resize proof must reject the free-first body",
            display=_buffer_display,
        )
    )
    results.append(
        run_check(
            buggy_self_path,
            component=DESCRIPTION_BUFFER,
            name="sanity: unguarded self move breaks the no-op invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(buggy_self_path, _buffer_inv_self_noop),
            detail="the self-move proof must reject the body without the this != &other guard",
            display=_buffer_display,
        )
    )
    return results


# ---------------------------------------------------------------------------
# unique_ptr<T>
# ---------------------------------------------------------------------------


def build_unique_system(variant: UNIQUE_VARIANT = "fixed") -> TransitionSystem:
    init: dict[str, Any] = {
        "ptr_a": z3.IntVal(0),
        "ptr_b": z3.IntVal(0),
        "b1": z3.IntVal(FREE),
        "b2": z3.IntVal(FREE),
        "b3": z3.IntVal(FREE),
        "created": z3.IntVal(0),
        "freed": z3.IntVal(0),
        "faults": z3.IntVal(0),
        "last": z3.IntVal(LAST_NONE),
        "last_data": z3.IntVal(0),
    }
    init.update({f"prev_{name}": z3.IntVal(0) for name in UNIQUE_INTS})
    system = TransitionSystem(name=f"unique_ptr[{variant}]", init=init)

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {f"prev_{name}": state[name] for name in UNIQUE_INTS}
        return system.updated(state, **{**ghosts, **updates})

    def construct(obj: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, params: dict[str, Any]) -> dict[str, Any]:
            count = params["count"]
            new_id = state["created"] + 1
            updates: dict[str, Any] = {}
            for block in IDS:
                updates[f"b{block}"] = z3.If(
                    z3.And(count > 0, new_id == block),
                    z3.IntVal(OWNED_A if obj == "a" else OWNED_B),
                    state[f"b{block}"],
                )
            updates.update(
                {
                    f"ptr_{obj}": z3.If(count > 0, new_id, z3.IntVal(0)),
                    "created": state["created"] + z3.If(count > 0, z3.IntVal(1), z3.IntVal(0)),
                    "last": z3.IntVal(LAST_CONSTRUCT),
                }
            )
            return successor(state, **updates)

        return action

    for obj in ("a", "b"):
        system.add_action(
            f"construct_{obj}",
            construct(obj),
            guard=lambda state, params, obj=obj: z3.And(
                state[f"ptr_{obj}"] == 0,
                params["count"] >= 0,
                z3.Implies(params["count"] > 0, state["created"] < BLOCKS),
            ),
            params=(("count", z3.IntSort()),),
        )

    def move_construct(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates = {
            f"b{block}": z3.If(
                state["ptr_a"] == block,
                z3.If(state[f"b{block}"] == OWNED_A, z3.IntVal(OWNED_B), state[f"b{block}"]),
                state[f"b{block}"],
            )
            for block in IDS
        }
        updates.update(
            {
                "ptr_b": state["ptr_a"],
                "ptr_a": z3.IntVal(0),
                "last": z3.IntVal(LAST_MOVE_CONSTRUCT),
            }
        )
        return successor(state, **updates)

    system.add_action(
        "move_construct_a_to_b",
        move_construct,
        guard=lambda state, _params: state["ptr_b"] == 0,
    )

    def move_assign(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        for block in IDS:
            freed_b = z3.And(state["ptr_b"] == block, state[f"b{block}"] == OWNED_B)
            transferred = z3.And(state["ptr_a"] == block, state[f"b{block}"] == OWNED_A)
            updates[f"b{block}"] = z3.If(
                freed_b,
                z3.IntVal(FREED),
                z3.If(transferred, z3.IntVal(OWNED_B), state[f"b{block}"]),
            )
        updates.update(
            {
                "ptr_b": state["ptr_a"],
                "ptr_a": z3.IntVal(0),
                "freed": state["freed"] + z3.If(_owns(state, state["ptr_b"], OWNED_B), z3.IntVal(1), z3.IntVal(0)),
                "faults": state["faults"]
                + z3.If(
                    z3.And(state["ptr_b"] > 0, z3.Not(_owns(state, state["ptr_b"], OWNED_B))),
                    z3.IntVal(1),
                    z3.IntVal(0),
                ),
                "last": z3.IntVal(LAST_MOVE_ASSIGN),
            }
        )
        return successor(state, **updates)

    system.add_action("move_assign_a_to_b", move_assign)

    def self_move(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        if variant == "buggy_self_move":
            updates = _free_updates(state, state["ptr_a"], OWNED_A)
            updates.update({"ptr_a": z3.IntVal(0), "last": z3.IntVal(LAST_SELF_MOVE)})
            return successor(state, **updates)
        return successor(state, last=z3.IntVal(LAST_SELF_MOVE))

    system.add_action("self_move_a", self_move)

    def release(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        owned = _owns(state, state["ptr_a"], OWNED_A)
        updates = {
            f"b{block}": z3.If(
                z3.And(owned, state["ptr_a"] == block),
                z3.IntVal(RELEASED),
                state[f"b{block}"],
            )
            for block in IDS
        }
        updates.update({"ptr_a": z3.IntVal(0), "last": z3.IntVal(LAST_RELEASE)})
        return successor(state, **updates)

    system.add_action("release_a", release, guard=lambda state, _params: state["ptr_a"] > 0)

    def reset_null(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        updates = _free_updates(state, state["ptr_a"], OWNED_A)
        updates.update({"ptr_a": z3.IntVal(0), "last": z3.IntVal(LAST_RESET), "last_data": z3.IntVal(0)})
        return successor(state, **updates)

    system.add_action("reset_a_null", reset_null)

    def reset_released(state: State, params: dict[str, Any]) -> dict[str, Any]:
        pid = params["pid"]
        updates = _free_updates(state, state["ptr_a"], OWNED_A)
        for block in IDS:
            updates[f"b{block}"] = z3.If(pid == block, z3.IntVal(OWNED_A), updates[f"b{block}"])
        updates.update({"ptr_a": pid, "last": z3.IntVal(LAST_RESET), "last_data": pid})
        return successor(state, **updates)

    system.add_action(
        "reset_a_from_released",
        reset_released,
        guard=lambda state, params: z3.And(
            params["pid"] >= 1,
            params["pid"] <= BLOCKS,
            _block_state(state, params["pid"]) == RELEASED,
        ),
        params=(("pid", z3.IntSort()),),
    )

    def caller_free(state: State, params: dict[str, Any]) -> dict[str, Any]:
        pid = params["pid"]
        return successor(
            state,
            **{
                **{f"b{block}": z3.If(pid == block, z3.IntVal(FREED), state[f"b{block}"]) for block in IDS},
                "freed": state["freed"] + 1,
                "last": z3.IntVal(LAST_CALLER_FREE),
            },
        )

    system.add_action(
        "caller_free",
        caller_free,
        guard=lambda state, params: z3.And(
            params["pid"] >= 1,
            params["pid"] <= BLOCKS,
            _block_state(state, params["pid"]) == RELEASED,
        ),
        params=(("pid", z3.IntSort()),),
    )

    def destroy(obj: str) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            updates = _free_updates(state, state[f"ptr_{obj}"], OWNED_A if obj == "a" else OWNED_B)
            updates.update(
                {
                    f"ptr_{obj}": z3.IntVal(0),
                    "last": z3.IntVal(LAST_DESTROY_A if obj == "a" else LAST_DESTROY_B),
                }
            )
            return successor(state, **updates)

        return action

    for obj in ("a", "b"):
        system.add_action(f"destroy_{obj}", destroy(obj))
    return system


def _unique_display(state: State) -> dict[str, Any]:
    return {
        "ptr_a": state["ptr_a"],
        "ptr_b": state["ptr_b"],
        "b1": state["b1"],
        "b2": state["b2"],
        "b3": state["b3"],
        "created": state["created"],
        "freed": state["freed"],
        "faults": state["faults"],
    }


def _unique_evidence(path: Path, model: z3.ModelRef, step: int = -1) -> str:
    return (
        f"A={eval_expr(model, path.states[step]['ptr_a'])}, "
        f"B={eval_expr(model, path.states[step]['ptr_b'])}, "
        f"blocks=[{eval_expr(model, path.states[step]['b1'])},"
        f"{eval_expr(model, path.states[step]['b2'])},{eval_expr(model, path.states[step]['b3'])}], "
        f"created={eval_expr(model, path.states[step]['created'])}, "
        f"freed={eval_expr(model, path.states[step]['freed'])}, "
        f"faults={eval_expr(model, path.states[step]['faults'])}"
    )


def _unique_inv_ownership(state: State, _step: int) -> Any:
    clauses: list[Any] = [
        state["created"] >= 0,
        state["created"] <= BLOCKS,
        state["freed"] >= 0,
        state["freed"] <= BLOCKS,
        state["faults"] == 0,
        state["created"] == _allocated_census(state),
        state["freed"] == _census(state),
        z3.Implies(state["ptr_a"] > 0, _block_state(state, state["ptr_a"]) == OWNED_A),
        z3.Implies(state["ptr_b"] > 0, _block_state(state, state["ptr_b"]) == OWNED_B),
        z3.Implies(state["ptr_a"] == 0, z3.Not(z3.Or(*[state[f"b{block}"] == OWNED_A for block in IDS]))),
        z3.Implies(state["ptr_b"] == 0, z3.Not(z3.Or(*[state[f"b{block}"] == OWNED_B for block in IDS]))),
    ]
    for block in IDS:
        clauses.append(z3.Implies(block > state["created"], state[f"b{block}"] == FREE))
        clauses.append(
            z3.Implies(
                block <= state["created"],
                z3.Or(*[state[f"b{block}"] == value for value in (OWNED_A, OWNED_B, RELEASED, FREED)]),
            )
        )
    return z3.And(*clauses)


def _unique_blocks_from_prev(state: State, owner: int, target: int) -> Any:
    return z3.And(
        *[
            state[f"b{block}"] == z3.If(state[f"prev_b{block}"] == owner, z3.IntVal(target), state[f"prev_b{block}"])
            for block in IDS
        ]
    )


def _unique_inv_move_construct(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_MOVE_CONSTRUCT,
        z3.And(
            state["ptr_b"] == state["prev_ptr_a"],
            state["ptr_a"] == 0,
            state["created"] == state["prev_created"],
            state["freed"] == state["prev_freed"],
            state["faults"] == state["prev_faults"],
            _unique_blocks_from_prev(state, OWNED_A, OWNED_B),
        ),
    )


def _unique_inv_move_assign(state: State, _step: int) -> Any:
    clauses = [
        state["ptr_b"] == state["prev_ptr_a"],
        state["ptr_a"] == 0,
        state["created"] == state["prev_created"],
        state["freed"] == state["prev_freed"] + z3.If(state["prev_ptr_b"] > 0, z3.IntVal(1), z3.IntVal(0)),
        state["faults"] == state["prev_faults"],
    ]
    for block in IDS:
        previous = state[f"prev_b{block}"]
        released = z3.And(state["prev_ptr_b"] == block, previous == OWNED_B)
        transferred = z3.And(state["prev_ptr_a"] == block, previous == OWNED_A)
        clauses.append(
            state[f"b{block}"] == z3.If(released, z3.IntVal(FREED), z3.If(transferred, z3.IntVal(OWNED_B), previous))
        )
    return z3.Implies(state["last"] == LAST_MOVE_ASSIGN, z3.And(*clauses))


def _unique_inv_self_noop(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_SELF_MOVE,
        z3.And(*[state[name] == state[f"prev_{name}"] for name in UNIQUE_INTS]),
    )


def _unique_inv_release(state: State, _step: int) -> Any:
    clauses = [
        state["ptr_a"] == 0,
        state["freed"] == state["prev_freed"],
        state["faults"] == state["prev_faults"],
        state["created"] == state["prev_created"],
    ]
    for block in IDS:
        released = z3.And(state["prev_ptr_a"] == block, state[f"prev_b{block}"] == OWNED_A)
        clauses.append(state[f"b{block}"] == z3.If(released, z3.IntVal(RELEASED), state[f"prev_b{block}"]))
    return z3.Implies(state["last"] == LAST_RELEASE, z3.And(*clauses))


def _unique_inv_reset(state: State, _step: int) -> Any:
    clauses = [
        state["ptr_a"] == state["last_data"],
        state["created"] == state["prev_created"],
        state["freed"] == state["prev_freed"] + z3.If(state["prev_ptr_a"] > 0, z3.IntVal(1), z3.IntVal(0)),
        state["faults"] == state["prev_faults"],
    ]
    for block in IDS:
        freed_old = z3.And(state["prev_ptr_a"] == block, state[f"prev_b{block}"] == OWNED_A)
        claimed = z3.And(state["last_data"] == block)
        clauses.append(
            state[f"b{block}"]
            == z3.If(freed_old, z3.IntVal(FREED), z3.If(claimed, z3.IntVal(OWNED_A), state[f"prev_b{block}"]))
        )
    return z3.Implies(state["last"] == LAST_RESET, z3.And(*clauses))


def _unique_inv_destroy(state: State, _step: int) -> Any:
    clauses: list[Any] = []
    for obj, owner, last in (("a", OWNED_A, LAST_DESTROY_A), ("b", OWNED_B, LAST_DESTROY_B)):
        released = z3.If(state[f"prev_ptr_{obj}"] > 0, z3.IntVal(1), z3.IntVal(0))
        block_clauses = []
        for block in IDS:
            freed = z3.And(state[f"prev_ptr_{obj}"] == block, state[f"prev_b{block}"] == owner)
            block_clauses.append(state[f"b{block}"] == z3.If(freed, z3.IntVal(FREED), state[f"prev_b{block}"]))
        clauses.append(
            z3.Implies(
                state["last"] == last,
                z3.And(
                    state[f"ptr_{obj}"] == 0,
                    state["freed"] == state["prev_freed"] + released,
                    state["faults"] == state["prev_faults"],
                    z3.And(*block_clauses),
                ),
            )
        )
    return z3.And(*clauses)


def unique_checks() -> list[Check]:
    results: list[Check] = []
    fixed = build_unique_system("fixed")
    fixed_path = symbolic_path(fixed, PROOF_DEPTH)
    buggy_self_path = symbolic_path(build_unique_system("buggy_self_move"), PROOF_DEPTH)

    proofs = [
        (
            "each non-null pointer owns exactly one live block and a null one owns none",
            _unique_inv_ownership,
            "unique_ptr.h:24-92",
        ),
        (
            "move construction transfers ownership without freeing",
            _unique_inv_move_construct,
            "unique_ptr.h:47-50",
        ),
        (
            "move assignment releases the destination once and takes the source",
            _unique_inv_move_assign,
            "unique_ptr.h:52-61",
        ),
        (
            "self move assignment changes nothing",
            _unique_inv_self_noop,
            "unique_ptr.h:53 (if (this != &other))",
        ),
        (
            "release hands the block to the caller without freeing it",
            _unique_inv_release,
            "unique_ptr.h:66-73",
        ),
        (
            "reset frees the old pointer once and owns the new one",
            _unique_inv_reset,
            "unique_ptr.h:76-82",
        ),
        (
            "the destructor frees exactly the block the pointer owns",
            _unique_inv_destroy,
            "unique_ptr.h:38-42",
        ),
    ]
    for name, invariant, detail in proofs:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION_UNIQUE,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=_unique_display,
            )
        )

    move_chain = concrete_path(
        fixed,
        [
            ("construct_a", {"count": 100}),
            ("move_construct_a_to_b", {}),
            ("move_assign_a_to_b", {}),
            ("destroy_a", {}),
        ],
    )
    results.append(
        run_check(
            move_chain,
            component=DESCRIPTION_UNIQUE,
            name="move witness: ownership survives a move chain and is freed exactly once",
            kind="witness",
            expected="sat",
            query=z3.And(
                move_chain.states[-1]["ptr_a"] == 0,
                move_chain.states[-1]["ptr_b"] == 0,
                move_chain.states[-1]["b1"] == FREED,
                move_chain.states[-1]["created"] == 1,
                move_chain.states[-1]["freed"] == 1,
                move_chain.states[-1]["faults"] == 0,
            ),
            detail="unique_ptr.h:47-61,38-42",
            display=_unique_display,
            evidence=lambda model: _unique_evidence(move_chain, model),
        )
    )

    release_transfer = concrete_path(
        fixed,
        [
            ("construct_a", {"count": 100}),
            ("release_a", {}),
            ("caller_free", {"pid": 1}),
        ],
    )
    results.append(
        run_check(
            release_transfer,
            component=DESCRIPTION_UNIQUE,
            name="release witness (non-empty): the caller can complete the hand-off with cudaFree",
            kind="witness",
            expected="sat",
            query=z3.And(
                release_transfer.states[2]["ptr_a"] == 0,
                release_transfer.states[2]["b1"] == RELEASED,
                release_transfer.states[-1]["b1"] == FREED,
                release_transfer.states[-1]["freed"] == 1,
                release_transfer.states[-1]["faults"] == 0,
            ),
            detail="unique_ptr.h:66-73",
            display=_unique_display,
            evidence=lambda model: _unique_evidence(release_transfer, model),
        )
    )

    ignored_release = concrete_path(
        fixed,
        [
            ("construct_a", {"count": 100}),
            ("release_a", {}),
            ("destroy_a", {}),
        ],
    )
    results.append(
        run_check(
            ignored_release,
            component=DESCRIPTION_UNIQUE,
            name="release witness (non-empty): ignoring the returned pointer leaks the block (documented in 70df2f2)",
            kind="witness",
            expected="sat",
            query=z3.And(
                ignored_release.states[-1]["b1"] == RELEASED,
                ignored_release.states[-1]["created"] == 1,
                ignored_release.states[-1]["freed"] == 0,
            ),
            detail="unique_ptr.h:66-73; commit 70df2f2 records a test leaking 4 MB per run this way",
            display=_unique_display,
            evidence=lambda model: _unique_evidence(ignored_release, model),
        )
    )

    self_move = concrete_path(
        build_unique_system("buggy_self_move"),
        [
            ("construct_a", {"count": 100}),
            ("self_move_a", {}),
        ],
    )
    results.append(
        run_check(
            self_move,
            component=DESCRIPTION_UNIQUE,
            name="sanity: self move assignment without the guard frees the owned block",
            kind="sanity",
            expected="sat",
            query=z3.And(
                self_move.states[1]["ptr_a"] == 1,
                self_move.states[-1]["ptr_a"] == 0,
                self_move.states[-1]["b1"] == FREED,
                self_move.states[-1]["freed"] == 1,
            ),
            detail="unique_ptr.h:53; the guard prevents the move-assignment body freeing its own block",
            display=_unique_display,
            evidence=lambda model: _unique_evidence(self_move, model),
        )
    )
    results.append(
        run_check(
            buggy_self_path,
            component=DESCRIPTION_UNIQUE,
            name="sanity: unguarded self move breaks the no-op invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(buggy_self_path, _unique_inv_self_noop),
            detail="the self-move proof must reject the body without the this != &other guard",
            display=_unique_display,
        )
    )
    return results


def checks() -> list[Check]:
    return [*buffer_checks(), *unique_checks()]
