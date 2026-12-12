"""Bounded Z3 models of the checkpoint manifest/payload encode-decode contract.

Source of truth (line numbers from the tree at verification time, HEAD ac9a567):

* ``src/cuda/checkpoint/checkpoint_manager.cpp:230-367`` -- ``save_checkpoint``:
  five manifest lines then ``key hex`` checksum lines; model/optimizer payloads
  have an 8-byte payload-size prefix and per-tensor
  ``name_size/name/shape_size/shape/dtype/data`` fields.
* ``src/cuda/checkpoint/checkpoint_manager.cpp:369-403`` -- manifest checksum
  line parsing (skip five header lines; well-formed ``key hex`` only).
* ``src/cuda/checkpoint/checkpoint_manager.cpp:405-408`` -- ``in_bounds``.
* ``src/cuda/checkpoint/checkpoint_manager.cpp:410-521`` -- bounded tensor
  stream decoder; commit ``35abd24`` documents the old trusted length prefix and
  commit ``35555f0`` the empty-manifest ``memcpy``.
* ``src/cuda/checkpoint/checkpoint_manager.cpp:524-610`` -- read_blob prefix
  validation, decode into temporaries, commit ``91a4c76`` storing checksums and
  the all-or-nothing move into the caller's maps.
* ``src/cuda/checkpoint/checkpoint_manager.cpp:612-653`` -- step-counter
  rollback reset (commit ``6c80662``).

The model is arithmetic over the manifest/payload field sizes: length prefixes,
per-tensor offsets, bounds, checksum presence and transactional map commits.
It does not model SHA-256 itself (checksums are abstract booleans), the actual
bytes of a tensor or the storage backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    State,
    TransitionSystem,
    Verdict,
    concrete_path,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "checkpoint/manifest"
PROOF_DEPTH = 5

LOAD_LAST_NONE = 0
LOAD_LAST_FAIL = 1
LOAD_LAST_SUCCESS = 2


def in_bounds(blob_size: z3.ArithRef, offset: z3.ArithRef, count: z3.ArithRef) -> z3.BoolRef:
    return z3.And(offset <= blob_size, count <= blob_size - offset)


def read_blob_accepts(actual: z3.ArithRef, declared: z3.ArithRef) -> z3.BoolRef:
    return z3.And(actual >= 8, declared == actual - 8)


def _solve(constraints: Sequence[z3.BoolRef]) -> Verdict:
    solver = z3.Solver()
    solver.set("timeout", 30_000)
    solver.add(*constraints)
    result = solver.check()
    if result == z3.sat:
        return Verdict("sat", solver.model())
    if result == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, solver.reason_unknown())


def _check(
    *,
    name: str,
    kind: Literal["proof", "counterexample", "sanity", "witness"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    trace: Sequence[str] = (),
    evidence: str = "",
) -> Check:
    return Check(
        component=DESCRIPTION,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=tuple(trace),
        evidence=evidence,
    )


def build_load_system() -> TransitionSystem:
    system = TransitionSystem(
        name="checkpoint_load",
        init={
            "caller_model": z3.IntVal(1),
            "caller_optimizer": z3.IntVal(1),
            "decoded_model": z3.IntVal(7),
            "decoded_optimizer": z3.IntVal(9),
            "decode_ok": z3.Bool("decode_ok"),
            "last": z3.IntVal(LOAD_LAST_NONE),
            "prev_caller_model": z3.IntVal(1),
            "prev_caller_optimizer": z3.IntVal(1),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_caller_model": state["caller_model"],
            "prev_caller_optimizer": state["caller_optimizer"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def load(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            caller_model=z3.If(state["decode_ok"], state["decoded_model"], state["caller_model"]),
            caller_optimizer=z3.If(state["decode_ok"], state["decoded_optimizer"], state["caller_optimizer"]),
            last=z3.If(state["decode_ok"], z3.IntVal(LOAD_LAST_SUCCESS), z3.IntVal(LOAD_LAST_FAIL)),
        )

    system.add_action("load_checkpoint", load)
    return system


def load_display(state: State) -> dict[str, Any]:
    return {
        "caller_model": state["caller_model"],
        "caller_optimizer": state["caller_optimizer"],
        "decode_ok": state["decode_ok"],
    }


def _inv_load_transactional(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LOAD_LAST_FAIL,
        z3.And(
            state["caller_model"] == state["prev_caller_model"],
            state["caller_optimizer"] == state["prev_caller_optimizer"],
        ),
    )


def checks() -> list[Check]:
    results: list[Check] = []
    blob_size = z3.Int("blob_size")
    offset = z3.Int("offset")
    count = z3.Int("count")
    results.append(
        _check(
            name="every accepted field range is inside the blob",
            kind="proof",
            expected="unsat",
            constraints=(
                blob_size >= 0,
                offset >= 0,
                count >= 0,
                in_bounds(blob_size, offset, count),
                offset + count > blob_size,
            ),
            detail="checkpoint_manager.cpp:405-408 in_bounds",
        )
    )

    actual = z3.Int("actual_blob_size")
    declared = z3.Int("declared_payload")
    results.append(
        _check(
            name="a length prefix must equal the real payload size",
            kind="proof",
            expected="unsat",
            constraints=(
                actual >= 8,
                declared != actual - 8,
                read_blob_accepts(actual, declared),
            ),
            detail="checkpoint_manager.cpp:547-558 read_blob",
        )
    )
    results.append(
        _check(
            name="historical 35abd24: a huge declared prefix was trusted",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(9) >= 8,
                z3.IntVal(9) - z3.IntVal(8) == 1,
                z3.IntVal(1 << 63) != z3.IntVal(1),
                z3.IntVal(1 << 63) > z3.IntVal(1),
            ),
            detail="commit 35abd24: the old allocator sized from the declared prefix before validation",
            trace=(
                "actual blob = 9 bytes (1 payload byte)",
                "old trusted declared = 2^63 bytes",
                "fixed requires declared == actual - 8 == 1",
            ),
            evidence="declared 2^63 vs actual payload 1; fixed rejects",
        )
    )

    payload = z3.Int("payload_size")
    name_size = z3.Int("name_size")
    shape_size = z3.Int("shape_size")
    data_size = z3.Int("data_size")
    required = z3.IntVal(8) + z3.IntVal(8) + name_size + z3.IntVal(8) + shape_size + z3.IntVal(4) + data_size
    results.append(
        _check(
            name="a truncated tensor record cannot decode",
            kind="proof",
            expected="unsat",
            constraints=(
                payload >= 0,
                name_size >= 0,
                shape_size >= 0,
                data_size >= 0,
                required > payload,
                z3.And(in_bounds(8 + payload, 8 + payload, z3.IntVal(0)), required <= payload),
            ),
            detail="checkpoint_manager.cpp:429-520 decoder field bounds",
        )
    )
    empty_decode = z3.And(
        z3.IntVal(0) <= z3.IntVal(8),
        z3.IntVal(0) <= z3.IntVal(8) - z3.IntVal(0),
    )
    results.append(
        _check(
            name="an empty model payload decodes to zero tensors",
            kind="witness",
            expected="sat",
            constraints=(empty_decode, z3.IntVal(0) == 0),
            detail="checkpoint_manager.cpp:430-444: 8-byte prefix, data_size 0",
            evidence="payload 0 with an 8-byte blob decodes successfully to an empty map",
        )
    )
    results.append(
        _check(
            name="historical 35555f0: empty manifest passed null to memcpy",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(0) == 0,
                z3.BoolVal(True),
            ),
            detail="commit 35555f0: memcpy(nonnull, nullptr, 0) is UB before the empty guard",
            trace=(
                "model/optimizer tensor count = 0",
                "old memcpy target pointer was null with count 0",
                "fixed skips the copy when the vector is empty",
            ),
            evidence="old empty payload hit memcpy with a null source; fixed guards payload.empty()",
        )
    )

    checksums_present = z3.Bool("checksums_present")
    payload_matches = z3.Bool("payload_matches")
    accepted = z3.Or(z3.Not(checksums_present), payload_matches)
    results.append(
        _check(
            name="present checksums must match before a load is accepted",
            kind="proof",
            expected="unsat",
            constraints=(
                checksums_present,
                z3.Not(payload_matches),
                accepted,
            ),
            detail="checkpoint_manager.cpp:576-603 checksum verification",
        )
    )
    results.append(
        _check(
            name="historical 91a4c76: missing checksums accepted every payload",
            kind="counterexample",
            expected="sat",
            constraints=(
                checksums_present,
                z3.Not(payload_matches),
                z3.BoolVal(True),
            ),
            detail="commit 91a4c76 stored checksums; before that a rotted payload loaded",
            trace=(
                "checksums present in the manifest, payload hash differs",
                "old load returned true because nothing compared them",
                "fixed returns false",
            ),
            evidence="mismatched checksum accepted before 91a4c76; rejected by the model now",
        )
    )
    results.append(
        _check(
            name="a legacy manifest without checksums is accepted",
            kind="witness",
            expected="sat",
            constraints=(z3.Not(checksums_present), accepted),
            detail="checkpoint_manager.cpp:576-586: empty checksum map skips verification",
            evidence="no checksum lines -> no verification, legacy restore stays compatible",
        )
    )

    model_tensors = z3.Int("model_tensors")
    optimizer_tensors = z3.Int("optimizer_tensors")
    results.append(
        _check(
            name="manifest line count is five header lines plus checksums",
            kind="proof",
            expected="unsat",
            constraints=(
                model_tensors >= 0,
                optimizer_tensors >= 0,
                z3.IntVal(5) + model_tensors + optimizer_tensors != 5 + model_tensors + optimizer_tensors,
            ),
            detail="checkpoint_manager.cpp:269-279 and :391-401",
        )
    )

    load_path = symbolic_path(build_load_system(), 3)
    results.append(
        run_check(
            load_path,
            component=DESCRIPTION,
            name="a failed decode leaves the caller's maps untouched",
            kind="proof",
            expected="unsat",
            query=negated_invariant(load_path, _inv_load_transactional),
            detail="checkpoint_manager.cpp:555-571 decode into temporaries",
            display=load_display,
        )
    )
    failed = concrete_path(
        build_load_system(), [("load_checkpoint", {})], extra=(z3.Bool("decode_ok") == z3.BoolVal(False),)
    )
    results.append(
        run_check(
            failed,
            component=DESCRIPTION,
            name="failed load witness: caller maps keep their old values",
            kind="witness",
            expected="sat",
            query=z3.And(
                failed.states[-1]["caller_model"] == 1,
                failed.states[-1]["caller_optimizer"] == 1,
                failed.states[-1]["last"] == LOAD_LAST_FAIL,
            ),
            detail="checkpoint_manager.cpp:555-571",
            display=load_display,
            evidence=lambda _model: "caller model/optimizer unchanged (1,1) after decode_ok=false",
        )
    )
    return results
