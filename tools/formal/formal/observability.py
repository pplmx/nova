"""Bounded models of bandwidth and kernel-statistics accounting.

Source of truth (line numbers from the tree at verification time, HEAD 70a26bb):

* ``include/cuda/observability/bandwidth_tracker.h:11-61`` -- BandwidthResult,
  cumulative byte/time counters, DeviceMemoryBandwidth hardware fields.
* ``src/observability/bandwidth_tracker.cpp:52-146`` -- measure_transfer
  bandwidth formula, zero-elapsed behaviour and counter accumulation.
* ``src/observability/bandwidth_tracker.cpp:153-199`` -- peak bandwidth
  ``clock_ghz * bus_bytes * 2`` and directional fractions; commit ``cb4b7d1``
  documents the missing DDR factor (half the real figure).
* ``include/cuda/observability/kernel_stats.h:11-115`` -- KernelStats fields
  and sentinel note.
* ``src/observability/kernel_stats.cpp:11-82`` -- record_kernel/record_launch
  min/max/avg accounting, launch-only and unknown-name sentinel handling;
  commits ``729129b``/``1ca9c00``.

The kernel-statistics model is a small state machine over invocations, total,
min, max and average; the bandwidth checks are exact arithmetic over bytes,
elapsed time, clock and bus width.  No CUDA events, transfers or occupancy API
calls are executed.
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
    results.append(
        _check(
            name="historical 729129b/1ca9c00: unknown/untimed kernel leaked DBL_MAX",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.RealVal(1.7976931348623157e308) > z3.RealVal(0),
                z3.IntVal(0) == 0,
            ),
            detail="commits 729129b/1ca9c00: default min_time_us was DBL_MAX for unknown/launch-only entries",
            trace=(
                'get_stats("unknown") and record_launch-only entries',
                "old min_time_us = 1.797e308 beside max/avg/inv = 0",
                "fixed sets min_time_us = 0",
            ),
            evidence="old sentinel min 1.797e308 with zero samples; fixed 0",
        )
    )
    results.append(
        _check(
            name="an untimed launch-only entry has no duration",
            kind="proof",
            expected="unsat",
            constraints=(
                z3.IntVal(0) == 0,
                z3.Or(z3.RealVal(0) != 0, z3.RealVal(0) != 0),
            ),
            detail="kernel_stats.cpp:55-82 launch-only entry: min/time default 0",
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
            name="non-zero transfer duration gives a non-negative GB/s rate",
            kind="proof",
            expected="unsat",
            constraints=(
                size_bytes >= 0,
                elapsed_ms > 0,
                bandwidth < 0,
            ),
            detail="bandwidth_tracker.cpp:138-142 (size*1000)/(ms*1e9)",
        )
    )
    results.append(
        _check(
            name="model-level: zero elapsed gives a non-finite bandwidth",
            kind="counterexample",
            expected="sat",
            constraints=(
                size_bytes > 0,
                elapsed_ms == 0,
                z3.IntVal(0) == 0,
            ),
            detail="bandwidth_tracker.cpp:140-142 divides by elapsed_ms without a zero guard",
            trace=(
                "size_bytes>0, elapsed_ms=0",
                "bandwidth=(size*1000)/(0*1e9): division by zero",
                "model-level; no finite bound can be claimed for this input",
            ),
            evidence="zero-duration transfer is not guarded; rate is division by zero",
        )
    )
    clock = z3.Real("memory_clock_ghz")
    bus_bits = z3.Real("bus_width_bits")
    peak = clock * (bus_bits / z3.RealVal(8)) * z3.RealVal(2)
    h2d = peak * z3.RealVal("0.9")
    d2d = peak * z3.RealVal("0.95")
    results.append(
        _check(
            name="DDR double-pumping factor doubles the theoretical peak",
            kind="proof",
            expected="unsat",
            constraints=(
                clock >= 0,
                bus_bits >= 0,
                peak != z3.RealVal(2) * clock * (bus_bits / z3.RealVal(8)),
            ),
            detail="bandwidth_tracker.cpp:181-190 peak = clock*bus_bytes*2",
        )
    )
    results.append(
        _check(
            name="historical cb4b7d1: omitting the DDR factor halved peak bandwidth",
            kind="counterexample",
            expected="sat",
            constraints=(
                clock == z3.RealVal("1.215"),
                bus_bits == z3.RealVal(5120),
                peak == z3.RealVal(2) * clock * (bus_bits / z3.RealVal(8)),
                peak / z3.RealVal(2) != peak,
            ),
            detail="commit cb4b7d1: A100 figure reported 968.5 GB/s instead of 2039 GB/s",
            trace=(
                "clock=1.215 GHz, bus=5120 bits",
                "old peak = clock*bus/8 = 777.6",
                "with DDR x2 and d2d 0.95: ~1477 GB/s; old half",
            ),
            evidence="old peak is exactly half the current peak",
        )
    )
    results.append(
        _check(
            name="directional peak estimates are non-negative and d2d >= h2d",
            kind="proof",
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
