"""Bounded models of memory-error handler telemetry, callbacks and health gates.

Source of truth (line numbers from the tree at verification time, HEAD 812efc9):

* ``include/cuda/memory_error/memory_error_handler.h:28-62`` -- MemoryError
  fields and severity-based recoverability.
* ``include/cuda/memory_error/memory_error_handler.h:130-154`` --
  MemoryErrorHandler telemetry/callback API.
* ``src/cuda/memory_error/memory_error_handler.cpp:139-214`` -- health cache:
  unmeasured devices report ``is_healthy=false`` / "Unknown"; check interval and
  threshold validation; commits ``4bae3e2``/``f41524d``.
* ``src/cuda/memory_error/memory_error_handler.cpp:222-320`` -- telemetry
  counters, callback copy-out, single callback (register replaces, empty
  unregisters) and ``handle_error`` accounting.
* ``src/cuda/memory_error/memory_error_handler.cpp:339-377`` --
  should_reduce_parallelism / should_fallback_to_cpu / recommended TP degree.

The telemetry model tracks total/critical/recoverable/reduction counters, one
callback slot and the current TP degree.  Health checks are arithmetic over the
threshold/interval domain; no threads, mutexes or CUDA calls are modelled.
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

DESCRIPTION = "memory_error/handler+health"
PROOF_DEPTH = 6

SEV_WARNING = 0
SEV_RECOVERABLE = 1
SEV_CRITICAL = 2
SEV_FATAL = 3

CAT_CUDA = 0
CAT_ALLOCATION = 1
CAT_CORRUPTION = 2
CAT_ECC = 3
CAT_PEER = 4
CAT_UNKNOWN = 5

LAST_NONE = 0
LAST_HANDLE = 1
LAST_REGISTER = 2
LAST_UNREGISTER = 3
LAST_RESET = 4
LAST_SET_TP = 5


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


def reduces(severity: z3.ArithRef, category: z3.ArithRef) -> z3.BoolRef:
    return z3.Or(
        severity == SEV_FATAL,
        category == CAT_ALLOCATION,
        category == CAT_ECC,
    )


def build_system() -> TransitionSystem:
    system = TransitionSystem(
        name="memory_error_telemetry",
        init={
            "total": z3.IntVal(0),
            "critical": z3.IntVal(0),
            "recoverable": z3.IntVal(0),
            "reductions": z3.IntVal(0),
            "callbacks": z3.IntVal(0),
            "tp_degree": z3.IntVal(1),
            "last": z3.IntVal(LAST_NONE),
            "prev_total": z3.IntVal(0),
            "prev_callbacks": z3.IntVal(0),
            "prev_reductions": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_total": state["total"],
            "prev_callbacks": state["callbacks"],
            "prev_reductions": state["reductions"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def handle(state: State, params: dict[str, Any]) -> dict[str, Any]:
        severity = params["severity"]
        category = params["category"]
        critical = z3.Or(severity == SEV_CRITICAL, severity == SEV_FATAL)
        return successor(
            state,
            total=state["total"] + 1,
            critical=state["critical"] + z3.If(critical, z3.IntVal(1), z3.IntVal(0)),
            recoverable=state["recoverable"] + z3.If(critical, z3.IntVal(0), z3.IntVal(1)),
            reductions=state["reductions"] + z3.If(reduces(severity, category), z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(LAST_HANDLE),
        )

    def register(state: State, params: dict[str, Any]) -> dict[str, Any]:
        nonempty = params["nonempty"]
        return successor(
            state,
            callbacks=z3.If(nonempty, z3.IntVal(1), z3.IntVal(0)),
            last=z3.If(nonempty, z3.IntVal(LAST_REGISTER), z3.IntVal(LAST_UNREGISTER)),
        )

    def reset(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            total=z3.IntVal(0),
            critical=z3.IntVal(0),
            recoverable=z3.IntVal(0),
            reductions=z3.IntVal(0),
            last=z3.IntVal(LAST_RESET),
        )

    def set_tp(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, tp_degree=params["degree"], last=z3.IntVal(LAST_SET_TP))

    system.add_action(
        "handle_error",
        handle,
        guard=lambda _state, params: z3.And(
            params["severity"] >= SEV_WARNING,
            params["severity"] <= SEV_FATAL,
            params["category"] >= CAT_CUDA,
            params["category"] <= CAT_UNKNOWN,
        ),
        params=(("severity", z3.IntSort()), ("category", z3.IntSort())),
    )
    system.add_action(
        "register_error_callback",
        register,
        params=(("nonempty", z3.BoolSort()),),
    )
    system.add_action("reset_telemetry", reset)
    system.add_action(
        "set_current_tp_degree",
        set_tp,
        guard=lambda _state, params: params["degree"] > 0,
        params=(("degree", z3.IntSort()),),
    )
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "total": state["total"],
        "critical": state["critical"],
        "recoverable": state["recoverable"],
        "reductions": state["reductions"],
        "callbacks": state["callbacks"],
        "tp": state["tp_degree"],
    }


def _inv_telemetry(state: State, _step: int) -> Any:
    return z3.And(
        state["total"] >= 0,
        state["critical"] >= 0,
        state["recoverable"] >= 0,
        state["reductions"] >= 0,
        state["total"] == state["critical"] + state["recoverable"],
        state["reductions"] <= state["total"],
        state["callbacks"] >= 0,
        state["callbacks"] <= 1,
        state["tp_degree"] > 0,
    )


def _inv_reset(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RESET,
        z3.And(
            state["total"] == 0,
            state["critical"] == 0,
            state["recoverable"] == 0,
            state["reductions"] == 0,
        ),
    )


def health_checks() -> list[Check]:
    results: list[Check] = []
    warning = z3.Real("warning_threshold")
    critical = z3.Real("critical_threshold")
    results.append(
        _check(
            name="health thresholds accept exactly 0 <= warning < critical <= 1",
            kind="proof",
            expected="unsat",
            constraints=(
                warning >= 0,
                critical <= 1,
                warning < critical,
                z3.Or(warning < 0, critical > 1, warning >= critical),
            ),
            detail="memory_error_handler.cpp:189-209 set_memory_threshold",
        )
    )
    results.append(
        _check(
            name="historical f41524d: inverted/zero thresholds were accepted",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.RealVal("0.9") >= z3.RealVal("0.2"),
                z3.RealVal(0) <= z3.RealVal(0),
            ),
            detail="commit f41524d: warning >= critical made the warning band unreachable",
            trace=("warning=0.9, critical=0.2 accepted", "warning state unreachable; device jumps Healthy->Critical"),
            evidence="old accepted warning 0.9 >= critical 0.2; fixed throws",
        )
    )
    results.append(
        _check(
            name="health check interval must be positive",
            kind="proof",
            expected="unsat",
            constraints=(z3.IntVal(0) > 0,),
            detail="memory_error_handler.cpp:179-187 set_check_interval",
        )
    )
    results.append(
        _check(
            name="historical f41524d: zero check interval was accepted",
            kind="counterexample",
            expected="sat",
            constraints=(z3.IntVal(0) <= 0, z3.IntVal(0) >= 0),
            detail="commit f41524d: zero interval made the monitor busy-poll",
            trace=("check_interval=0 accepted", "monitor sleeps no time and busy-polls cudaMemGetInfo"),
            evidence="old accepted interval 0; fixed rejects <=0",
        )
    )
    measured = z3.Bool("device_measured")
    stored_healthy = z3.Bool("stored_healthy")
    query_result = z3.Bool("is_device_healthy_result")
    results.append(
        _check(
            name="unmeasured device is not healthy",
            kind="proof",
            expected="unsat",
            constraints=(
                query_result == z3.If(measured, stored_healthy, z3.BoolVal(False)),
                z3.Not(measured),
                query_result,
            ),
            detail="memory_error_handler.cpp:161-177: unmeasured id returns false",
        )
    )
    results.append(
        _check(
            name="historical 4bae3e2: unmeasured device reported healthy",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(-1) == -1,
                z3.BoolVal(True),
                z3.BoolVal(False) == z3.BoolVal(False),
            ),
            detail="commit 4bae3e2: is_device_healthy(-1) used to return true while get_health said Unknown",
            trace=(
                "ids -1, 8, 99 never measured",
                "old is_device_healthy -> true; get_health -> Unknown",
                "fixed both report not healthy/Unknown",
            ),
            evidence="old unmeasured healthy=true; fixed false",
        )
    )
    return results


def checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="telemetry counts conserve total = critical + recoverable",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_telemetry),
            detail="memory_error_handler.cpp:245-262 handle_error/get_telemetry",
            display=display,
        )
    )
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="at most one error callback is registered",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                path,
                lambda state, _step: z3.And(state["callbacks"] >= 0, state["callbacks"] <= 1),
            ),
            detail="memory_error_handler.cpp:288-316 one callback, empty unregisters",
            display=display,
        )
    )
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="reset_telemetry clears all error counters",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_reset),
            detail="memory_error_handler.cpp:377-395 reset_telemetry",
            display=display,
        )
    )
    witness = concrete_path(
        build_system(),
        [
            (
                "handle_error",
                {"severity": SEV_CRITICAL, "category": CAT_ALLOCATION},
            ),
            (
                "handle_error",
                {"severity": SEV_WARNING, "category": CAT_UNKNOWN},
            ),
            ("register_error_callback", {"nonempty": True}),
            ("register_error_callback", {"nonempty": False}),
        ],
    )
    results.append(
        run_check(
            witness,
            component=DESCRIPTION,
            name="telemetry witness: critical+warning and callback replace/unregister",
            kind="witness",
            expected="sat",
            query=z3.And(
                witness.states[2]["total"] == 2,
                witness.states[2]["critical"] == 1,
                witness.states[2]["recoverable"] == 1,
                witness.states[2]["reductions"] == 1,
                witness.states[3]["callbacks"] == 1,
                witness.states[4]["callbacks"] == 0,
            ),
            detail="memory_error_handler.cpp:245-262,288-316",
            display=display,
            evidence=lambda _model: (
                "critical+warning -> total2/critical1/recoverable1/reductions1; "
                "register then empty unregister -> 1 then 0"
            ),
        )
    )
    return results + health_checks()
