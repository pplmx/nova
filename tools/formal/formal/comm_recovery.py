"""Bounded models of comm circuit breaking, retry delay and error classification.

Source of truth (line numbers from the tree at verification time, HEAD 1439b7c):

* ``include/cuda/comm/comm_error_recovery.h:24-36`` -- severity/category enums
  and ``is_recoverable``.
* ``include/cuda/comm/comm_error_recovery.h:80-131`` -- ``RetryConfig`` and
  ``State::record_success/record_failure/get_retry_delay_ms``; the delay is
  grown, clamped, then jittered downward (commit history in the comment).
* ``include/cuda/comm/comm_error_recovery.h:137-186`` -- ``execute_with_retry``:
  circuit-open precheck, bounded attempts, success reset, failure recorded only
  on exhaustion.
* ``src/cuda/comm/comm_error_recovery.cpp:167-190`` -- ``reset_circuit_breaker``
  and ``is_circuit_open`` window expiry.
* ``src/cuda/comm/comm_error_recovery.cpp:240-405`` -- ErrorClassifier mapping
  and ``CommErrorRecovery::should_retry``.

The circuit-breaker model is a bounded state machine over consecutive failures,
the open flag and a monotonically advancing clock.  The delay model is exact
`Real` arithmetic: grow = base*multiplier^(attempt-1), clamp to `max_delay`, then
subtract jitter in `[0, clamped/2]`.  The old clamp-before-jitter order is
modelled as a counterexample.  Error classification is a pure category/severity
mapping; no NCCL calls or threads are modelled.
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

DESCRIPTION = "comm/CommErrorRecovery+CIRCUIT"
PROOF_DEPTH = 8

SEVERITY_RECOVERABLE = 0
SEVERITY_TRANSIENT = 1
SEVERITY_PERMANENT = 2

CATEGORY_TIMEOUT = 0
CATEGORY_NETWORK = 1
CATEGORY_HARDWARE = 2
CATEGORY_INVALID = 3
CATEGORY_INTERNAL = 4
CATEGORY_UNKNOWN = 5

CIRCUIT_LAST_NONE = 0
CIRCUIT_LAST_FAILURE = 1
CIRCUIT_LAST_SUCCESS = 2
CIRCUIT_LAST_RESET = 3
CIRCUIT_LAST_CHECK = 4
CIRCUIT_LAST_ADVANCE = 5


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


def build_circuit_system() -> TransitionSystem:
    system = TransitionSystem(
        name="comm_circuit_breaker",
        init={
            "failures": z3.IntVal(0),
            "open": z3.BoolVal(False),
            "now": z3.IntVal(0),
            "opened_at": z3.IntVal(0),
            "window": z3.IntVal(60),
            "threshold": z3.IntVal(5),
            "last": z3.IntVal(CIRCUIT_LAST_NONE),
            "prev_failures": z3.IntVal(0),
            "prev_open": z3.BoolVal(False),
            "prev_now": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_failures": state["failures"],
            "prev_open": state["open"],
            "prev_now": state["now"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def failure(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        failures = state["failures"] + 1
        opens = failures >= state["threshold"]
        return successor(
            state,
            failures=failures,
            open=z3.If(opens, z3.BoolVal(True), state["open"]),
            opened_at=z3.If(opens, state["now"], state["opened_at"]),
            last=z3.IntVal(CIRCUIT_LAST_FAILURE),
        )

    def success(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, failures=z3.IntVal(0), last=z3.IntVal(CIRCUIT_LAST_SUCCESS))

    def reset(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            failures=z3.IntVal(0),
            open=z3.BoolVal(False),
            last=z3.IntVal(CIRCUIT_LAST_RESET),
        )

    def advance(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, now=state["now"] + params["delta"], last=z3.IntVal(CIRCUIT_LAST_ADVANCE))

    def check_open(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        expired = z3.And(
            state["open"],
            state["now"] - state["opened_at"] > state["window"],
        )
        return successor(
            state,
            open=z3.If(expired, z3.BoolVal(False), state["open"]),
            failures=z3.If(expired, z3.IntVal(0), state["failures"]),
            last=z3.IntVal(CIRCUIT_LAST_CHECK),
        )

    system.add_action("record_failure", failure)
    system.add_action("record_success", success)
    system.add_action("reset_circuit_breaker", reset)
    system.add_action(
        "advance_clock",
        advance,
        params=(("delta", z3.IntSort()),),
        guard=lambda _state, params: params["delta"] >= 0,
    )
    system.add_action("check_circuit", check_open)
    return system


def circuit_display(state: State) -> dict[str, Any]:
    return {
        "failures": state["failures"],
        "open": state["open"],
        "now": state["now"],
        "opened_at": state["opened_at"],
    }


def _inv_circuit(state: State, _step: int) -> Any:
    return z3.And(
        state["failures"] >= 0,
        z3.Implies(state["open"], state["opened_at"] <= state["now"]),
    )


def _inv_reset(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == CIRCUIT_LAST_RESET,
        z3.And(state["failures"] == 0, state["open"] == z3.BoolVal(False)),
    )


def _inv_expiry(state: State, _step: int) -> Any:
    expired = z3.And(
        state["prev_open"],
        state["prev_now"] - state["opened_at"] > state["window"],
    )
    return z3.Implies(
        z3.And(state["last"] == CIRCUIT_LAST_CHECK, expired),
        z3.And(state["failures"] == 0, state["open"] == z3.BoolVal(False)),
    )


def _circuit_checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_circuit_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="circuit failure count stays non-negative and open time is valid",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_circuit),
            detail="comm_error_recovery.h:96-104 record_failure",
            display=circuit_display,
        )
    )
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="reset closes the circuit and clears failures",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_reset),
            detail="comm_error_recovery.cpp:167-171",
            display=circuit_display,
        )
    )
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="window expiry closes the circuit and clears failures",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_expiry),
            detail="comm_error_recovery.cpp:173-190",
            display=circuit_display,
        )
    )
    open_run = concrete_path(
        build_circuit_system(),
        [("record_failure", {})] * 5,
    )
    results.append(
        run_check(
            open_run,
            component=DESCRIPTION,
            name="five consecutive failures open the circuit",
            kind="witness",
            expected="sat",
            query=z3.And(
                open_run.states[-1]["failures"] == 5,
                open_run.states[-1]["open"] == z3.BoolVal(True),
                open_run.states[-1]["opened_at"] == 0,
            ),
            detail="comm_error_recovery.h:98-104 threshold 5",
            display=circuit_display,
            evidence=lambda _model: "failures=5 -> circuit open at t=0",
        )
    )
    expiry_run = concrete_path(
        build_circuit_system(),
        [("record_failure", {})] * 5 + [("advance_clock", {"delta": 61}), ("check_circuit", {})],
    )
    results.append(
        run_check(
            expiry_run,
            component=DESCRIPTION,
            name="an open circuit expires after the 60s window",
            kind="witness",
            expected="sat",
            query=z3.And(
                expiry_run.states[-1]["open"] == z3.BoolVal(False),
                expiry_run.states[-1]["failures"] == 0,
            ),
            detail="comm_error_recovery.cpp:181-189",
            display=circuit_display,
            evidence=lambda _model: "5 failures, advance 61s > 60s window -> closed/failures=0",
        )
    )
    return results


# ---------------------------------------------------------------------------
# Retry delay bounds and the old clamp-before-jitter order.
# ---------------------------------------------------------------------------


def _delay_checks() -> list[Check]:
    results: list[Check] = []
    attempt = z3.Int("attempt")
    base = z3.Real("base_delay_ms")
    multiplier = z3.Real("backoff_multiplier")
    ceiling = z3.Real("max_delay_ms")
    grow = base * (multiplier ** (attempt - 1))
    clamped = z3.If(grow <= ceiling, grow, ceiling)
    jitter_max = z3.If(clamped >= 0, clamped / z3.RealVal(2), z3.RealVal(0))
    jitter = z3.Real("jitter")
    current_delay = clamped - jitter
    results.append(
        _check(
            name="current retry delay never exceeds max_delay",
            kind="proof",
            expected="unsat",
            constraints=(
                attempt >= 1,
                base >= 0,
                multiplier >= 1,
                ceiling >= 0,
                jitter >= 0,
                jitter <= jitter_max,
                current_delay > ceiling,
            ),
            detail="comm_error_recovery.h:106-130 grow -> clamp -> subtract jitter",
        )
    )
    results.append(
        _check(
            name="current retry delay is never negative",
            kind="proof",
            expected="unsat",
            constraints=(
                attempt >= 1,
                base >= 0,
                multiplier >= 1,
                ceiling >= 0,
                jitter >= 0,
                jitter <= jitter_max,
                current_delay < 0,
            ),
            detail="comm_error_recovery.h:124-126 jitter spread is at most half",
        )
    )
    # Old order: clamp first, then add jitter upward by up to half the delay.
    old_jitter = z3.Real("old_jitter")
    old_clamped = z3.If(grow <= ceiling, grow, ceiling)
    old_delay = old_clamped + old_jitter
    results.append(
        _check(
            name="historical delay bug: clamp-before-jitter exceeds max_delay",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.RealVal(500) == ceiling,
                z3.RealVal(400) == base,
                z3.RealVal(2) == multiplier,
                z3.IntVal(6) == attempt,
                old_clamped == z3.RealVal(500),
                old_jitter <= old_clamped / z3.RealVal(2),
                old_jitter > 0,
                old_delay > ceiling,
            ),
            detail="comm_error_recovery.h:110-116 documents the old order and 1.5x max_delay",
            trace=(
                "max_delay=500ms, base=400ms, attempt=6",
                "old clamp gives 500ms, then adds up to 250ms jitter",
                "old delay can reach 750ms > 500ms max",
            ),
            evidence="old delay up to 750ms for a 500ms max; current order returns <=500ms",
        )
    )
    return results


# ---------------------------------------------------------------------------
# Error classification and should_retry.
# ---------------------------------------------------------------------------


def _severity(category: z3.ArithRef, intermittent: z3.BoolRef) -> z3.ArithRef:
    permanent = z3.Or(category == CATEGORY_INVALID, category == CATEGORY_INTERNAL)
    timeout = z3.If(
        intermittent,
        z3.IntVal(SEVERITY_TRANSIENT),
        z3.IntVal(SEVERITY_RECOVERABLE),
    )
    return z3.If(
        permanent,
        z3.IntVal(SEVERITY_PERMANENT),
        z3.If(
            category == CATEGORY_TIMEOUT,
            timeout,
            z3.If(category == CATEGORY_NETWORK, z3.IntVal(SEVERITY_TRANSIENT), z3.IntVal(SEVERITY_RECOVERABLE)),
        ),
    )


def _is_recoverable(severity: z3.ArithRef) -> z3.BoolRef:
    return z3.Or(severity == SEVERITY_RECOVERABLE, severity == SEVERITY_TRANSIENT)


def _classification_checks() -> list[Check]:
    results: list[Check] = []
    category = z3.Int("error_category")
    intermittent = z3.Bool("timeout_is_intermittent")
    severity = _severity(category, intermittent)
    results.append(
        _check(
            name="InvalidArgument and InternalError are permanent",
            kind="proof",
            expected="unsat",
            constraints=(
                z3.Or(category == CATEGORY_INVALID, category == CATEGORY_INTERNAL),
                severity != SEVERITY_PERMANENT,
            ),
            detail="comm_error_recovery.cpp:277-280 is_permanent_error",
        )
    )
    results.append(
        _check(
            name="permanent errors are never retried",
            kind="proof",
            expected="unsat",
            constraints=(
                severity == SEVERITY_PERMANENT,
                _is_recoverable(severity),
            ),
            detail="comm_error_recovery.cpp:222-233 should_retry + :36",
        )
    )
    results.append(
        _check(
            name="network errors are transient and recoverable",
            kind="proof",
            expected="unsat",
            constraints=(
                category == CATEGORY_NETWORK,
                severity != SEVERITY_TRANSIENT,
            ),
            detail="comm_error_recovery.cpp:266-280",
        )
    )
    results.append(
        _check(
            name="timeout severity depends on the intermittent detail",
            kind="proof",
            expected="unsat",
            constraints=(
                category == CATEGORY_TIMEOUT,
                z3.Not(
                    z3.And(
                        z3.Implies(intermittent, severity == SEVERITY_TRANSIENT),
                        z3.Implies(z3.Not(intermittent), severity == SEVERITY_RECOVERABLE),
                    )
                ),
            ),
            detail="comm_error_recovery.cpp:265-275",
        )
    )
    return results


def checks() -> list[Check]:
    return _circuit_checks() + _delay_checks() + _classification_checks()
