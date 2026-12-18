"""Bounded transition model of the checkpoint payload decoder.

Tracks byte-offset reads, bounds checks, checksum verification and all-or-nothing
load; SHA-256 bytes and storage backends are not modelled.
Source: ``src/cuda/checkpoint/checkpoint_manager.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    concrete_path,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "checkpoint/manifest"
DEPTH = 6
OK = 0
ERROR = 1
LAST_NONE = 0
LAST_READ = 1
LAST_TENSOR = 2
LAST_CHECKSUM = 3
LAST_PREFIX = 4


def build_decoder() -> TransitionSystem:
    system = TransitionSystem(
        "checkpoint_decoder",
        {
            "payload": z3.IntVal(0),
            "blob": z3.IntVal(0),
            "offset": z3.IntVal(0),
            "tensors": z3.IntVal(0),
            "status": z3.IntVal(OK),
            "last": z3.IntVal(LAST_NONE),
            "prev_offset": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return system.updated(state, prev_offset=state["offset"], **updates)

    def prefix(state: State, params: dict[str, Any]) -> dict[str, Any]:
        actual = params["actual"]
        declared = params["declared"]
        ok = z3.And(actual >= 8, declared == actual - 8)
        return successor(
            state,
            payload=z3.If(ok, declared, state["payload"]),
            blob=z3.If(ok, actual, state["blob"]),
            offset=z3.IntVal(8),
            status=z3.If(ok, z3.IntVal(OK), z3.IntVal(ERROR)),
            last=z3.IntVal(LAST_PREFIX),
        )

    def read(state: State, params: dict[str, Any]) -> dict[str, Any]:
        width = params["width"]
        at = state["offset"]
        ok = z3.And(at >= 0, width >= 0, at + width <= state["blob"])
        return successor(
            state,
            offset=z3.If(ok, at + width, at),
            status=z3.If(ok, state["status"], z3.IntVal(ERROR)),
            last=z3.IntVal(LAST_READ),
        )

    def tensor(state: State, params: dict[str, Any]) -> dict[str, Any]:
        name = params["name"]
        shape = params["shape"]
        data = params["data"]
        needed = z3.IntVal(8) + z3.IntVal(8) + name + z3.IntVal(8) + shape + z3.IntVal(4) + data
        at = state["offset"]
        ok = z3.And(
            name >= 0,
            shape >= 0,
            data >= 0,
            at >= 0,
            at + needed <= state["blob"],
        )
        return successor(
            state,
            offset=z3.If(ok, at + needed, at),
            tensors=z3.If(ok, state["tensors"] + 1, state["tensors"]),
            status=z3.If(ok, state["status"], z3.IntVal(ERROR)),
            last=z3.IntVal(LAST_TENSOR),
        )

    def checksum(state: State, params: dict[str, Any]) -> dict[str, Any]:
        ok = z3.And(state["status"] == z3.IntVal(OK), params["matches"])
        return successor(
            state,
            status=z3.If(ok, z3.IntVal(OK), z3.IntVal(ERROR)),
            last=z3.IntVal(LAST_CHECKSUM),
        )

    system.add_action(
        "read_prefix",
        prefix,
        params=(("actual", z3.IntSort()), ("declared", z3.IntSort())),
    )
    system.add_action("read_field", read, params=(("width", z3.IntSort()),))
    system.add_action(
        "decode_tensor",
        tensor,
        params=(("name", z3.IntSort()), ("shape", z3.IntSort()), ("data", z3.IntSort())),
    )
    system.add_action("verify_checksum", checksum, params=(("matches", z3.BoolSort()),))
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "payload": state["payload"],
        "offset": state["offset"],
        "tensors": state["tensors"],
        "status": state["status"],
    }


def _inv_ok_bounds(state: State, _step: int) -> Any:
    return z3.Implies(
        state["status"] == z3.IntVal(OK),
        z3.And(state["offset"] >= 0, state["offset"] <= state["blob"], state["payload"] >= 0),
    )


def _proof(path: Path, *, name: str, invariant: Callable[[State, int], Any], detail: str) -> Check:
    return run_check(
        path,
        component=DESCRIPTION,
        name=name,
        kind="proof",
        expected="unsat",
        query=negated_invariant(path, invariant),
        detail=detail,
        display=display,
    )


def checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_decoder(), DEPTH)
    results.append(
        _proof(
            path,
            name="successful decode never leaves the declared payload",
            invariant=_inv_ok_bounds,
            detail="checkpoint_manager.cpp:405-408 in_bounds; :429-520 decoder",
        )
    )

    prefix_fail = concrete_path(build_decoder(), [("read_prefix", {"actual": 9, "declared": 99})])
    results.append(
        run_check(
            prefix_fail,
            component=DESCRIPTION,
            name="prefix mismatch sets the decoder error state",
            kind="witness",
            expected="sat",
            query=z3.And(prefix_fail.states[-1]["status"] == z3.IntVal(ERROR)),
            detail="checkpoint_manager.cpp:547-558 declared prefix must equal actual-8",
            display=display,
            evidence=lambda _model: "actual=9, declared=99 -> error",
        )
    )
    truncated = concrete_path(
        build_decoder(),
        [
            ("read_prefix", {"actual": 16, "declared": 8}),
            ("decode_tensor", {"name": 8, "shape": 8, "data": 100}),
        ],
    )
    results.append(
        run_check(
            truncated,
            component=DESCRIPTION,
            name="truncated tensor transitions into the error state",
            kind="witness",
            expected="sat",
            query=z3.And(truncated.states[-1]["status"] == z3.IntVal(ERROR)),
            detail="checkpoint_manager.cpp:429-520 bounds every field before consuming it",
            display=display,
            evidence=lambda _model: "payload=8, tensor needs more -> error",
        )
    )
    mismatch = concrete_path(
        build_decoder(),
        [
            ("read_prefix", {"actual": 16, "declared": 8}),
            ("read_field", {"width": 8}),
            ("verify_checksum", {"matches": False}),
        ],
    )
    results.append(
        run_check(
            mismatch,
            component=DESCRIPTION,
            name="checksum mismatch transitions into the error state",
            kind="witness",
            expected="sat",
            query=z3.And(mismatch.states[-1]["status"] == z3.IntVal(ERROR)),
            detail="checkpoint_manager.cpp:576-603 checksum verification",
            display=display,
            evidence=lambda _model: "successful fields + mismatch -> error",
        )
    )
    empty = concrete_path(
        build_decoder(),
        [("read_prefix", {"actual": 8, "declared": 0}), ("verify_checksum", {"matches": True})],
    )
    results.append(
        run_check(
            empty,
            component=DESCRIPTION,
            name="empty payload decodes zero tensors and accepts",
            kind="witness",
            expected="sat",
            query=z3.And(
                empty.states[-1]["status"] == z3.IntVal(OK),
                empty.states[-1]["tensors"] == 0,
                empty.states[-1]["offset"] == 8,
                empty.states[-1]["blob"] == 8,
            ),
            detail="checkpoint_manager.cpp:430-444 empty payload after the 8-byte prefix",
            display=display,
            evidence=lambda _model: "payload=0, checksum match -> OK, tensors=0, offset=8",
        )
    )
    return results
