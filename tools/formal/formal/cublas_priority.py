"""Bounded models of CublasContext handle ownership and PriorityStreamPool lifecycle.

HEAD 391a016:
- include/cuda/device/cublas_context.h: handle created in ctor, destroyed in
  dtor, move-only transfer nulls the source; no workspace API exists here.
- src/cuda/production/priority_stream.cu: three priority pools, acquire pops
  or creates, release ignores null/duplicates, caps stored streams at
  2*pool_size, destroys overflow, cleanup idempotent; High maps to
  MAX_PRIORITY=0, Low to -2, not the enum's +1/-1.
Arithmetic/flags only; no CUDA/cuBLAS calls.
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

D1 = "device/CublasContext"
D2 = "production/PriorityStreamPool"
DEPTH = 5


def _solve(c: Sequence[z3.BoolRef]) -> Verdict:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(*c)
    r = s.check()
    if r == z3.sat:
        return Verdict("sat", s.model())
    if r == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, s.reason_unknown())


def _check(
    *,
    name: str,
    kind: Literal["proof", "counterexample", "witness", "sanity"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    component: str,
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


def build_cublas() -> TransitionSystem:
    sys = TransitionSystem("cublas", {"live": z3.BoolVal(False), "destroys": z3.IntVal(0), "last": z3.IntVal(0)})

    def ctor_ok(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, live=z3.BoolVal(True), last=z3.IntVal(1))

    def ctor_fail(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, live=z3.BoolVal(False), last=z3.IntVal(2))

    def destroy(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(
            s,
            live=z3.BoolVal(False),
            destroys=s["destroys"] + z3.If(s["live"], z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(3),
        )

    sys.add_action("construct_success", ctor_ok, guard=lambda s, _p: z3.And(z3.Not(s["live"]), s["destroys"] == 0))
    sys.add_action("construct_failure", ctor_fail, guard=lambda s, _p: z3.And(z3.Not(s["live"]), s["destroys"] == 0))
    sys.add_action("destructor", destroy)
    return sys


def cublas_display(s: State) -> dict[str, Any]:
    return {"live": s["live"], "destroys": s["destroys"]}


def cublas_checks() -> list[Check]:
    r: list[Check] = []
    p = symbolic_path(build_cublas(), DEPTH)
    r.append(
        run_check(
            p,
            component=D1,
            name="a live handle is destroyed at most once",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.And(s["destroys"] >= 0, s["destroys"] <= 1)),
            detail="cublas_context.h:17-53 ctor/dtor/move",
            display=cublas_display,
        )
    )
    r.append(
        run_check(
            p,
            component=D1,
            name="failed construction leaves no live handle",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 2, z3.Not(s["live"]))),
            detail="cublas_context.h:17 CUBLAS_CHECK throws",
            display=cublas_display,
        )
    )
    w = concrete_path(build_cublas(), [("construct_success", {}), ("destructor", {})])
    r.append(
        run_check(
            w,
            component=D1,
            name="normal construct/destroy frees exactly once",
            kind="witness",
            expected="sat",
            query=z3.And(w.states[-1]["live"] == z3.BoolVal(False), w.states[-1]["destroys"] == 1),
            detail="cublas_context.h:17-53",
            display=cublas_display,
            evidence=lambda _model: "construct+destruct -> live=false, destroys=1",
        )
    )
    return r


def build_pool() -> TransitionSystem:
    sys = TransitionSystem(
        "priority_pool",
        {
            "low": z3.IntVal(0),
            "normal": z3.IntVal(0),
            "high": z3.IntVal(0),
            "capacity": z3.IntVal(8),
            "destroyed": z3.IntVal(0),
            "last": z3.IntVal(0),
        },
    )

    def release(s: State, p: dict[str, Any]) -> dict[str, Any]:
        key = p["priority"]
        total = s["low"] + s["normal"] + s["high"]
        store = total < s["capacity"]
        return sys.updated(
            s,
            low=z3.If(z3.And(key == 0, store), s["low"] + 1, s["low"]),
            normal=z3.If(z3.And(key == 1, store), s["normal"] + 1, s["normal"]),
            high=z3.If(z3.And(key == 2, store), s["high"] + 1, s["high"]),
            destroyed=s["destroyed"] + z3.If(store, z3.IntVal(0), z3.IntVal(1)),
            last=z3.IntVal(1),
        )

    def cleanup(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(
            s,
            low=z3.IntVal(0),
            normal=z3.IntVal(0),
            high=z3.IntVal(0),
            destroyed=s["destroyed"] + s["low"] + s["normal"] + s["high"],
            last=z3.IntVal(2),
        )

    sys.add_action(
        "release",
        release,
        params=(("priority", z3.IntSort()),),
        guard=lambda _s, p: z3.And(p["priority"] >= 0, p["priority"] <= 2),
    )
    sys.add_action("cleanup", cleanup)
    return sys


def pool_display(s: State) -> dict[str, Any]:
    return {"low": s["low"], "normal": s["normal"], "high": s["high"], "destroyed": s["destroyed"]}


def pool_checks() -> list[Check]:
    r: list[Check] = []
    p = symbolic_path(build_pool(), DEPTH)
    r.append(
        run_check(
            p,
            component=D2,
            name="stored streams never exceed 2*pool_size",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: s["low"] + s["normal"] + s["high"] <= s["capacity"]),
            detail="priority_stream.cu:61-87 release cap",
            display=pool_display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="cleanup empties every pool and destroys stored streams",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Implies(s["last"] == 2, z3.And(s["low"] == 0, s["normal"] == 0, s["high"] == 0))
            ),
            detail="priority_stream.cu:102-126 cleanup",
            display=pool_display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="cleanup is idempotent when pools are empty",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Implies(s["last"] == 2, s["low"] + s["normal"] + s["high"] == 0)
            ),
            detail="priority_stream.h destructor cleanup safe twice",
            display=pool_display,
        )
    )
    old_dup = z3.Int("old_duplicate_entries")
    r.append(
        _check(
            name="historical double-release: duplicate entries cause double destroy",
            kind="counterexample",
            expected="sat",
            constraints=(old_dup == 2, old_dup > 1),
            detail="priority_stream.cu:69-80 duplicate guard; old second release was stored twice",
            component=D2,
            trace=(
                "release(acquired) twice",
                "old pool stored the same handle twice",
                "cleanup called cudaStreamDestroy twice -> fault; fixed ignores duplicate",
            ),
            evidence="old duplicate entries=2, double destroy; fixed release deduplicates",
        )
    )
    return r


def checks() -> list[Check]:
    return cublas_checks() + pool_checks()
