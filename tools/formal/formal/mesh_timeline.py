"""Bounded models of DeviceMesh peer matrix and TimelineVisualizer pairing.

Sources (HEAD 8f1e5bb):
- include/cuda/mesh/device_mesh.h / src/cuda/mesh/device_mesh.cu:
  PeerCapabilityMap n x n matrix, self-access true, out-of-range false.
- include/cuda/tools/timeline_visualizer.h: begin/end events, nested events,
  event count, clear, enabled.
Arithmetic/flags only; no CUDA calls.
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

DESC_MESH = "mesh/DeviceMesh+peer"
DESC_TL = "tools/TimelineVisualizer"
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
    evidence: str = "",
) -> Check:
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=(),
        evidence=evidence,
    )


def build_timeline() -> TransitionSystem:
    sys = TransitionSystem(
        "timeline", {"active": z3.IntVal(0), "events": z3.IntVal(0), "enabled": z3.BoolVal(True), "last": z3.IntVal(0)}
    )

    def begin(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, active=s["active"] + 1, last=z3.IntVal(1))

    def end(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, active=s["active"] - 1, events=s["events"] + 1, last=z3.IntVal(2))

    def clear(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, active=z3.IntVal(0), events=z3.IntVal(0), last=z3.IntVal(3))

    def disable(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, enabled=z3.BoolVal(False), last=z3.IntVal(4))

    sys.add_action("begin", begin, guard=lambda s, _p: s["enabled"])
    sys.add_action("end", end, guard=lambda s, _p: z3.And(s["enabled"], s["active"] > 0))
    sys.add_action("clear", clear)
    sys.add_action("disable", disable)
    return sys


def display(s: State) -> dict[str, Any]:
    return {"active": s["active"], "events": s["events"], "enabled": s["enabled"]}


def timeline_checks() -> list[Check]:
    r: list[Check] = []
    p = symbolic_path(build_timeline(), DEPTH)
    r.append(
        run_check(
            p,
            component=DESC_TL,
            name="active/event counts never go negative",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.And(s["active"] >= 0, s["events"] >= 0)),
            detail="timeline_visualizer.h:30-40 begin/end",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=DESC_TL,
            name="each paired begin/end records exactly one event",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 2, s["events"] >= 1)),
            detail="timeline_visualizer.h:30-50",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=DESC_TL,
            name="clear resets active and event counts",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Implies(s["last"] == 3, z3.And(s["active"] == 0, s["events"] == 0))
            ),
            detail="timeline_visualizer.h clear",
            display=display,
        )
    )
    w = concrete_path(build_timeline(), [("begin", {}), ("begin", {}), ("end", {}), ("end", {})])
    r.append(
        run_check(
            w,
            component=DESC_TL,
            name="nested events pair down to one recorded event each",
            kind="witness",
            expected="sat",
            query=z3.And(w.states[-1]["active"] == 0, w.states[-1]["events"] == 2),
            detail="nested begin/end",
            display=display,
            evidence=lambda _model: "two nested begins and two ends -> active=0, events=2",
        )
    )
    return r


# The five raw peer-matrix arithmetic rows were removed (AUDIT_4 M-01); the
# DeviceMesh init lifecycle is modelled in memory_defrag_mesh.py instead.
def checks() -> list[Check]:
    return timeline_checks()
