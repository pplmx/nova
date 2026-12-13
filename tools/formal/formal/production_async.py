"""Bounded models of production error injection/health and PinnedMemory lifecycle.

HEAD ce4762b sources:
- src/cuda/production/error_injection.cu: ErrorInjector once/always/random,
  enable/disable, should_inject counting, reset.
- src/cuda/production/health_metrics.cu: used=total-free snapshot, error count,
  memory pressure CAS limit.
- include/cuda/async/pinned_memory.h: move-only pinned allocation, reset failure
  leaves the object empty, release, destructor free.

Only the PinnedMemory transition system and two health/pressure formulas remain.
The injector/health literal and raw rows were removed by the AUDIT_4 remediation;
PinnedMemory stays transition-based. No CUDA calls occur.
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

DESCRIPTION_INJ = "production/error_injection+health"
DESCRIPTION_PIN = "async/PinnedMemory"
PROOF_DEPTH = 5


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
    kind: Literal["proof", "counterexample", "witness", "sanity", "arithmetic"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    component: str = DESCRIPTION_INJ,
    trace: Sequence[str] = (),
    evidence: str = "",
) -> Check:
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=tuple(trace),
        evidence=evidence,
    )


def build_pinned_system() -> TransitionSystem:
    system = TransitionSystem(
        "pinned_memory",
        {
            "live": z3.BoolVal(False),
            "size": z3.IntVal(0),
            "frees": z3.IntVal(0),
            "last": z3.IntVal(0),
        },
    )

    def reset_ok(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(state, live=z3.BoolVal(True), size=params["count"], last=z3.IntVal(1))

    def reset_fail(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(state, live=z3.BoolVal(False), size=z3.IntVal(0), last=z3.IntVal(2))

    def release(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(state, live=z3.BoolVal(False), size=z3.IntVal(0), last=z3.IntVal(3))

    def destroy(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            live=z3.BoolVal(False),
            size=z3.IntVal(0),
            frees=state["frees"] + z3.If(state["live"], z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(4),
        )

    system.add_action("reset_success", reset_ok, guard=lambda _s, p: p["count"] > 0, params=(("count", z3.IntSort()),))
    system.add_action("reset_failure", reset_fail)
    system.add_action("release", release)
    system.add_action("destructor", destroy)
    return system


def pinned_display(state: State) -> dict[str, Any]:
    return {"live": state["live"], "size": state["size"], "frees": state["frees"]}


def _inv_pinned(state: State, _step: int) -> Any:
    return z3.And(
        z3.Implies(state["live"], state["size"] > 0),
        z3.Implies(z3.Not(state["live"]), state["size"] == 0),
        state["frees"] >= 0,
    )


def _inj_checks() -> list[Check]:
    """Only the two health formulas remain; injector raw/history rows removed."""
    r: list[Check] = []
    total, free = z3.Ints("health_total health_free")
    used = total - free
    r.append(
        _check(
            name="formula: health snapshot used = total - free",
            kind="arithmetic",
            expected="unsat",
            constraints=(free >= 0, free <= total, used < 0, used > total),
            detail="health_metrics.cu:9-41 single snapshot",
        )
    )
    limit, current, incoming = z3.Ints("pressure_limit pressure_used pressure_request")
    accepted = z3.And(incoming >= 0, current >= 0, current <= limit, incoming <= limit - current)
    r.append(
        _check(
            name="formula: memory-pressure CAS never exceeds its limit",
            kind="arithmetic",
            expected="unsat",
            constraints=(accepted, current + incoming > limit),
            detail="error_injection.cu MemoryPressureTest::allocate CAS loop",
        )
    )
    return r


def _pinned_checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_pinned_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION_PIN,
            name="pinned object is either live with size>0 or empty with size 0",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_pinned),
            detail="pinned_memory.h:28-150",
            display=pinned_display,
        )
    )
    failed = concrete_path(build_pinned_system(), [("reset_failure", {})])
    results.append(
        run_check(
            failed,
            component=DESCRIPTION_PIN,
            name="failed reset leaves the object empty (no stale handle)",
            kind="witness",
            expected="sat",
            query=z3.And(failed.states[-1]["live"] == z3.BoolVal(False), failed.states[-1]["size"] == 0),
            detail="pinned_memory.h:96-128 reset allocates first, swaps after success",
            display=pinned_display,
            evidence=lambda _model: "reset failure -> live=false,size=0; no dangling data_",
        )
    )
    release = concrete_path(build_pinned_system(), [("reset_success", {"count": 8}), ("release", {})])
    results.append(
        run_check(
            release,
            component=DESCRIPTION_PIN,
            name="release transfers ownership and empties the wrapper",
            kind="witness",
            expected="sat",
            query=z3.And(release.states[-1]["live"] == z3.BoolVal(False), release.states[-1]["size"] == 0),
            detail="pinned_memory.h:130-136 release",
            display=pinned_display,
            evidence=lambda _model: "reset(8)+release -> empty",
        )
    )
    return results


def checks() -> list[Check]:
    return _inj_checks() + _pinned_checks()
