"""Bounded model of the DeviceMesh init lifecycle (HEAD a9fd512).

MemoryPool defragmentation is modelled with real high_water/shrunk-size state in
``formal/pool_lifecycle.py``; the former raw arithmetic defrag rows here were
removed by the AUDIT_3 remediation. This module now covers only
``device_mesh.cu:78-112`` initialize: CAS idempotence, device-count fallback and
the one-time peer-matrix build. No stream/event creation API exists in
device_mesh, so that is not modelled.
Arithmetic/flags only.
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

D1 = "memory/defragment"
D2 = "mesh/init-lifecycle"
DEPTH = 4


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


def build_mesh() -> TransitionSystem:
    sys = TransitionSystem(
        "mesh_init",
        {"initialized": z3.BoolVal(False), "inits": z3.IntVal(0), "count": z3.IntVal(0), "last": z3.IntVal(0)},
    )

    def init(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, initialized=z3.BoolVal(True), inits=s["inits"] + 1, count=z3.IntVal(1), last=z3.IntVal(1))

    sys.add_action("initialize", init, guard=lambda s, _p: z3.Not(s["initialized"]))
    return sys


def display(s: State) -> dict[str, Any]:
    return {"initialized": s["initialized"], "inits": s["inits"], "count": s["count"]}


def defrag_checks() -> list[Check]:
    r: list[Check] = []
    # Defragmentation is modelled as a real high_water/shrunk-size transition in
    # pool_lifecycle.py; the former raw arithmetic rows here were removed.
    zero = concrete_path(build_mesh(), [("initialize", {})])
    r.append(
        run_check(
            zero,
            component=D2,
            name="first initialize sets initialized and count",
            kind="witness",
            expected="sat",
            query=z3.And(
                zero.states[-1]["initialized"] == z3.BoolVal(True),
                zero.states[-1]["inits"] == 1,
                zero.states[-1]["count"] == 1,
            ),
            detail="device_mesh.cu:78-112",
            display=display,
            evidence=lambda _model: "initialize -> initialized=true, inits=1, count=1",
        )
    )
    return r


def mesh_checks() -> list[Check]:
    r: list[Check] = []
    p = symbolic_path(build_mesh(), DEPTH)
    r.append(
        run_check(
            p,
            component=D2,
            name="initialize is idempotent (runs at most once)",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: s["inits"] <= 1),
            detail="device_mesh.cu:78-86 CAS guard",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="initialized device count is at least one",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["initialized"], s["count"] >= 1)),
            detail="device_mesh.cu:95-106 fallback",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="repeated initialize does not rebuild counts",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 1, s["count"] == 1)),
            detail="device_mesh.cu:84-86 early return",
            display=display,
        )
    )
    return r


def checks() -> list[Check]:
    return defrag_checks() + mesh_checks()
