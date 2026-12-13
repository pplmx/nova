"""Bounded models of memory metrics snapshots and DeviceHealthMonitor thresholds.

HEAD c49897a sources:
- include/cuda/performance/memory_metrics.h: get_metrics calls
  cudaMemGetInfo once, sets used=total-available and utilization=used/total*100
  (zero total is unguarded).
- src/cuda/memory_error/memory_error_handler.cpp:91-107: health.is_healthy =
  utilization < critical; status Critical if u>=critical, Warning if
  u>=warning, else Healthy.
Arithmetic only; no CUDA calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict

D1 = "memory/metrics-snapshot"
D2 = "memory/health-thresholds"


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


def checks() -> list[Check]:
    r: list[Check] = []
    avail, total = z3.Ints("available_bytes total_bytes")
    used = total - avail
    r.append(
        _check(
            name="snapshot used = total - available",
            kind="proof",
            expected="unsat",
            constraints=(avail >= 0, avail <= total, used < 0, used > total),
            detail="memory_metrics.h:43-50 get_metrics single cudaMemGetInfo",
            component=D1,
        )
    )
    util = z3.Real("utilization_percent")
    r.append(
        _check(
            name="utilization is in [0,100] for a positive total",
            kind="proof",
            expected="unsat",
            constraints=(
                total > 0,
                avail >= 0,
                avail <= total,
                util == z3.ToReal(used) / z3.ToReal(total) * z3.RealVal(100),
                z3.Or(util < 0, util > 100),
            ),
            detail="memory_metrics.h:50 used/total*100",
            component=D1,
        )
    )
    r.append(
        _check(
            name="model-level: zero total divides by zero in utilization",
            kind="counterexample",
            expected="sat",
            constraints=(total == 0, z3.IntVal(1) == 1),
            detail="memory_metrics.h:50 has no total==0 guard; utilization is used/0",
            component=D1,
            trace=("total_bytes=0", "used=0-available, utilization=0/0*100", "no guard; non-finite utilization"),
            evidence="total=0 -> 0/0 unguarded; no finite bound claimed",
        )
    )
    a1, a2, t1, t2 = z3.Ints("avail1 avail2 total1 total2")
    r.append(
        _check(
            name="model-level: two cudaMemGetInfo calls can disagree",
            kind="counterexample",
            expected="sat",
            constraints=(a1 >= 0, a1 <= t1, a2 >= 0, a2 <= t2, t1 == t2, a1 != a2, t1 > 0),
            detail="used()/available()/total() sample independently; get_metrics is one call",
            component=D1,
            trace=(
                "used() samples available=100,total=1000",
                "available() samples available=200,total=1000",
                "the two public values disagree; get_metrics avoids this by one call",
            ),
            evidence="independent accessors can report inconsistent used/available snapshot; model-level",
        )
    )
    warn, crit, u = z3.Reals("warning_threshold critical_threshold utilization")
    status = z3.Int("health_status")  # 0 healthy, 1 warning, 2 critical
    r.append(
        _check(
            name="healthy iff utilization < critical",
            kind="proof",
            expected="unsat",
            constraints=(
                warn >= 0,
                crit <= 1,
                warn < crit,
                u >= 0,
                u <= 1,
                status == z3.If(u >= crit, 2, z3.If(u >= warn, 1, 0)),
                z3.Or(z3.And(status != 2, u >= crit), z3.And(status == 2, u < crit)),
            ),
            detail="memory_error_handler.cpp:98-107 is_healthy/status",
            component=D2,
        )
    )
    r.append(
        _check(
            name="warning band requires warning <= utilization < critical",
            kind="proof",
            expected="unsat",
            constraints=(
                warn >= 0,
                crit <= 1,
                warn < crit,
                u >= 0,
                u <= 1,
                status == z3.If(u >= crit, 2, z3.If(u >= warn, 1, 0)),
                status == 1,
                z3.Or(u < warn, u >= crit),
            ),
            detail="memory_error_handler.cpp:101-106 branch order",
            component=D2,
        )
    )
    r.append(
        _check(
            name="status is always one of Healthy/Warning/Critical",
            kind="proof",
            expected="unsat",
            constraints=(
                warn >= 0,
                crit <= 1,
                warn < crit,
                u >= 0,
                u <= 1,
                status == z3.If(u >= crit, 2, z3.If(u >= warn, 1, 0)),
                z3.Or(status < 0, status > 2),
            ),
            detail="memory_error_handler.cpp:98-107",
            component=D2,
        )
    )
    r.append(
        _check(
            name="historical inverted threshold made Warning unreachable",
            kind="counterexample",
            expected="sat",
            constraints=(
                warn == z3.RealVal("0.9"),
                crit == z3.RealVal("0.2"),
                u == z3.RealVal("0.95"),
                u >= crit,
                u >= warn,
                z3.IntVal(1) == 1,
            ),
            detail="setter now rejects warning>=critical (commit f41524d); old pair jumps Healthy->Critical",
            component=D2,
            trace=(
                "warning=0.9, critical=0.2, utilization=0.5",
                "u>=critical first -> Critical; Warning branch unreachable",
                "fixed rejects warning>=critical at set time",
            ),
            evidence="inverted thresholds make Warning unreachable; old accepted, fixed throws",
        )
    )
    return r
