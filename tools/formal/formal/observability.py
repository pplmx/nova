"""Bounded models of bandwidth and kernel-statistics accounting.

Source of truth (line numbers from the tree at verification time, HEAD 70a26bb):

* ``include/cuda/observability/bandwidth_tracker.h:11-61`` -- BandwidthResult,
  cumulative byte/time counters, DeviceMemoryBandwidth hardware fields.
* ``src/observability/bandwidth_tracker.cpp:52-146`` -- measure_transfer
  bandwidth formula, zero-elapsed behaviour and counter accumulation.
* ``src/observability/bandwidth_tracker.cpp:153-199`` -- peak bandwidth
  ``clock_ghz * bus_bytes * 2`` and directional fractions.
* ``include/cuda/observability/kernel_stats.h:11-115`` -- KernelStats fields
  and sentinel note.
* ``src/observability/kernel_stats.cpp:11-82`` -- record_kernel/record_launch
  min/max/avg accounting, launch-only and unknown-name sentinel handling;
  accounting.

The kernel-statistics model is a state machine over invocations, total, min,
max and average; the two bandwidth rows are arithmetic/formula constraints.
Definitional sentinel/DDR rows and literal history were removed by the AUDIT_3
remediation. No CUDA events, transfers or occupancy API calls are executed.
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

DESCRIPTION = "observability/bandwidth+kernel_stats"
PROOF_DEPTH = 6

LAST_NONE = 0
LAST_RECORD = 1
LAST_LAUNCH = 2
LAST_RESET = 3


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
    kind: Literal["proof", "counterexample", "sanity", "witness", "arithmetic"],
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


def build_kernel_stats_system() -> TransitionSystem:
    system = TransitionSystem(
        name="kernel_stats",
        init={
            "invocations": z3.IntVal(0),
            "total_us": z3.RealVal(0),
            "min_us": z3.RealVal(0),
            "max_us": z3.RealVal(0),
            "avg_us": z3.RealVal(0),
            "blocks": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
        },
    )

    def record(state: State, params: dict[str, Any]) -> dict[str, Any]:
        elapsed = params["elapsed_us"]
        invocations = state["invocations"]
        first = invocations == 0
        new_total = state["total_us"] + elapsed
        new_avg = z3.If(first, elapsed, new_total / z3.ToReal(invocations + 1))
        return system.updated(
            state,
            invocations=invocations + 1,
            total_us=new_total,
            min_us=z3.If(first, elapsed, z3.If(elapsed < state["min_us"], elapsed, state["min_us"])),
            max_us=z3.If(first, elapsed, z3.If(elapsed > state["max_us"], elapsed, state["max_us"])),
            avg_us=new_avg,
            blocks=state["blocks"] + params["blocks"],
            last=z3.IntVal(LAST_RECORD),
        )

    def launch(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            blocks=state["blocks"] + params["blocks"],
            last=z3.IntVal(LAST_LAUNCH),
        )

    def reset(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            invocations=z3.IntVal(0),
            total_us=z3.RealVal(0),
            min_us=z3.RealVal(0),
            max_us=z3.RealVal(0),
            avg_us=z3.RealVal(0),
            blocks=z3.IntVal(0),
            last=z3.IntVal(LAST_RESET),
        )

    system.add_action(
        "record_kernel",
        record,
        guard=lambda _state, params: z3.And(
            params["elapsed_us"] >= 0,
            params["blocks"] >= 0,
        ),
        params=(("elapsed_us", z3.RealSort()), ("blocks", z3.IntSort())),
    )
    system.add_action(
        "record_launch",
        launch,
        guard=lambda _state, params: params["blocks"] >= 0,
        params=(("blocks", z3.IntSort()),),
    )
    system.add_action("reset", reset)
    return system


def stats_display(state: State) -> dict[str, Any]:
    return {
        "inv": state["invocations"],
        "total": state["total_us"],
        "min": state["min_us"],
        "max": state["max_us"],
        "avg": state["avg_us"],
        "blocks": state["blocks"],
    }


def _inv_stats(state: State, _step: int) -> Any:
    return z3.And(
        state["invocations"] >= 0,
        state["total_us"] >= 0,
        state["min_us"] >= 0,
        state["max_us"] >= 0,
        state["avg_us"] >= 0,
        state["blocks"] >= 0,
        z3.Implies(
            state["invocations"] > 0,
            z3.And(
                state["min_us"] <= state["avg_us"],
                state["avg_us"] <= state["max_us"],
                state["total_us"] == state["avg_us"] * z3.ToReal(state["invocations"]),
            ),
        ),
        z3.Implies(
            state["invocations"] == 0,
            z3.And(state["min_us"] == 0, state["max_us"] == 0, state["avg_us"] == 0),
        ),
    )


def _stats_checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_kernel_stats_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="kernel stats: min <= avg <= max and total = avg * invocations",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_stats),
            detail="kernel_stats.cpp:11-82 accounting",
            display=stats_display,
        )
    )
    witness = concrete_path(
        build_kernel_stats_system(),
        [
            ("record_kernel", {"elapsed_us": 0, "blocks": 4}),
            ("record_kernel", {"elapsed_us": 10, "blocks": 2}),
            ("record_launch", {"blocks": 3}),
        ],
    )
    results.append(
        run_check(
            witness,
            component=DESCRIPTION,
            name="kernel stats witness: zero duration then 10us",
            kind="witness",
            expected="sat",
            query=z3.And(
                witness.states[-1]["invocations"] == 2,
                witness.states[-1]["total_us"] == 10,
                witness.states[-1]["min_us"] == 0,
                witness.states[-1]["max_us"] == 10,
                witness.states[-1]["avg_us"] == 5,
                witness.states[-1]["blocks"] == 9,
            ),
            detail="kernel_stats.cpp:11-70",
            display=stats_display,
            evidence=lambda _model: (
                "two timed records (0,10us) + untimed launch: inv=2,total=10,min=0,max=10,avg=5,blocks=9"
            ),
        )
    )
    return results


def _bandwidth_checks() -> list[Check]:
    results: list[Check] = []
    size_bytes = z3.Int("transfer_bytes")
    elapsed_ms = z3.Real("elapsed_ms")
    bandwidth = z3.ToReal(size_bytes) * z3.RealVal(1000) / (elapsed_ms * z3.RealVal(1e9))
    results.append(
        _check(
            name="formula: non-zero transfer duration gives a non-negative GB/s rate",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                size_bytes >= 0,
                elapsed_ms > 0,
                bandwidth < 0,
            ),
            detail="bandwidth_tracker.cpp:138-142 (size*1000)/(ms*1e9)",
        )
    )
    clock = z3.Real("memory_clock_ghz")
    bus_bits = z3.Real("bus_width_bits")
    peak = clock * (bus_bits / z3.RealVal(8)) * z3.RealVal(2)
    h2d = peak * z3.RealVal("0.9")
    d2d = peak * z3.RealVal("0.95")
    results.append(
        _check(
            name="formula: directional peak estimates are non-negative and d2d >= h2d",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                clock >= 0,
                bus_bits >= 0,
                z3.Or(h2d < 0, d2d < 0, d2d < h2d),
            ),
            detail="bandwidth_tracker.cpp:192-197 0.9 h2d/d2h and 0.95 d2d",
        )
    )
    return results


def checks() -> list[Check]:
    return _stats_checks() + _bandwidth_checks()
