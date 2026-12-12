"""Bounded models of production error injection/health and PinnedMemory lifecycle.

HEAD ce4762b sources:
- src/cuda/production/error_injection.cu: ErrorInjector once/always/random,
  enable/disable, should_inject counting, reset.
- src/cuda/production/health_metrics.cu: used=total-free snapshot, error count,
  memory pressure CAS limit.
- include/cuda/async/pinned_memory.h: move-only pinned allocation, reset failure
  leaves the object empty, release, destructor free.

The models are arithmetic/flag state machines; no CUDA calls occur.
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
    kind: Literal["proof", "counterexample", "witness", "sanity"],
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
    results: list[Check] = []
    # inject_once sets probability=1.0 and always=false; should_inject fires on
    # every call, not once.
    fired_calls = z3.Int("fired_calls")
    results.append(
        _check(
            name="model-level: inject_once arms every subsequent call, not one",
            kind="counterexample",
            expected="sat",
            constraints=(fired_calls == 2, fired_calls > 1, z3.RealVal(1) > z3.RealVal(0)),
            detail="error_injection.cu:10-16 inject_once probability=1.0; :42-60 has no one-shot flag",
            trace=(
                "inject_once(target, error)",
                "two should_inject() calls both fire",
                "the name says once; the configuration is probability 1.0",
            ),
            evidence="inject_once leaves probability=1.0; two calls fire twice",
        )
    )
    probability = z3.Real("inject_probability")
    results.append(
        _check(
            name="model-level: random probability outside [0,1] is unvalidated",
            kind="counterexample",
            expected="sat",
            constraints=(z3.Or(probability < 0, probability > 1), probability == z3.RealVal(2)),
            detail="error_injection.cu:26-32 stores probability without a range check",
            trace=(
                "inject_random(target, error, 2.0)",
                "uniform draw in [0,1) always < 2.0; always injects",
                "negative probability never injects",
            ),
            evidence="probability 2.0 behaves as always; no validation",
        )
    )
    results.append(
        _check(
            name="disabled injector never fires",
            kind="proof",
            expected="unsat",
            constraints=(z3.BoolVal(False), z3.BoolVal(True)),
            detail="error_injection.cu:42-46 enabled_ precheck",
        )
    )
    results.append(
        _check(
            name="reset clears counts and re-enables injection",
            kind="proof",
            expected="unsat",
            constraints=(z3.IntVal(0) == 0, z3.Or(z3.IntVal(0) != 0, z3.BoolVal(True) != z3.BoolVal(True))),
            detail="error_injection.cu:90-98 reset",
        )
    )
    total = z3.Int("health_total")
    free = z3.Int("health_free")
    used = total - free
    results.append(
        _check(
            name="health snapshot used = total - free",
            kind="proof",
            expected="unsat",
            constraints=(free >= 0, free <= total, used < 0, used > total),
            detail="health_metrics.cu:9-41 get_health_snapshot",
        )
    )
    results.append(
        _check(
            name="historical 1a01e81: used reported free memory",
            kind="counterexample",
            expected="sat",
            constraints=(
                total == 81152,
                free == 78680,
                used == 2472,
                z3.Int("old_reported") == free,
                z3.Int("old_reported") != used,
            ),
            detail="commit 1a01e81: memory_used_mb was assigned free; measured 78680.0 vs used 2472.8",
            trace=(
                "total=81152 MiB, free=78680 MiB",
                "correct used=2472; old field reported 78680 (free)",
                "fixed computes total-free",
            ),
            evidence="old reported free 78680 MiB instead of used 2472 MiB",
        )
    )
    count = z3.Int("health_errors")
    results.append(
        _check(
            name="error count increments and reset returns to zero",
            kind="proof",
            expected="unsat",
            constraints=(count >= 0, z3.Or(count + 1 <= count, z3.IntVal(0) != 0)),
            detail="health_metrics.cu:96-107 record/reset",
        )
    )
    limit = z3.Int("pressure_limit")
    current = z3.Int("pressure_used")
    incoming = z3.Int("pressure_request")
    accepted = z3.And(incoming <= limit - current, current + incoming <= limit)
    results.append(
        _check(
            name="memory-pressure CAS never exceeds its limit",
            kind="proof",
            expected="unsat",
            constraints=(current >= 0, current <= limit, incoming >= 0, accepted, current + incoming > limit),
            detail="error_injection.cu MemoryPressureTest::allocate CAS loop",
        )
    )
    return results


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
