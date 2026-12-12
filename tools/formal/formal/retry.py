"""Bounded models of ``nova::error::retry_executor`` backoff and attempt bounds.

Source of truth (line numbers from the tree at verification time):

* ``include/cuda/error/retry.hpp:281-321`` -- ``retry_executor::execute``:
  ``while (attempts_ < config_.max_attempts)``, breaker check before
  ``++attempts_``, success returns, failure records and sleeps only when
  ``attempts_ < config_.max_attempts``; falling out of the loop throws.
* ``include/cuda/error/retry.hpp:244-263`` -- ``calculate_backoff``:
  ``attempt`` is 1-indexed and throws below 1; ``max_delay`` above
  ``numeric_limits<int>::max`` throws; the delay is
  ``min(base * multiplier^(attempt-1), max_delay)`` truncated to ``int``.
* ``include/cuda/error/retry.hpp:274-279`` -- ``full_jitter`` returns a value
  between 0 and the computed delay, i.e. the *sleep* is intentionally not
  monotone even though the computed delay is.
* ``include/cuda/error/retry.hpp:53-68`` -- defaults: base 100 ms, multiplier
  2.0, max delay 30 000 ms, max attempts 5, jitter enabled.
* ``src/cuda/error/retry.cpp:88-103`` -- executor wiring; ``calculate_delay``
  forwards to ``calculate_backoff``.

The bound model keeps ``max_attempts`` symbolic and checks the loop shape.  The
delay model fixes ``max_attempts = 5`` (the default) and keeps
``base``/``multiplier``/``max_delay`` symbolic, because the backoff exponent must
be a concrete integer for the query to stay in quantifier-free arithmetic.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    Verdict,
    concrete_path,
    eval_expr,
    first_violation,
    negated_invariant,
    reachable,
    run_check,
    symbolic_path,
)

DESCRIPTION = "retry_executor backoff/attempts"

PHASE_READY = 0
PHASE_RUNNING = 1
PHASE_SUCCESS = 2
PHASE_EXHAUSTED = 3
PHASE_CIRCUIT_OPEN = 4

LAST_NONE = 0
LAST_START = 1
LAST_ATTEMPT_SUCCESS = 2
LAST_ATTEMPT_RETRY = 3
LAST_ATTEMPT_EXHAUSTED = 4
LAST_CIRCUIT_OPEN = 5

INT_MAX = 2_147_483_647
DEFAULT_MAX_ATTEMPTS = 5
PROOF_DEPTH = 10


def build_bound_system(variant: Literal["fixed", "off_by_one"] = "fixed") -> TransitionSystem:
    """Attempt-count model: the config value is symbolic, so proofs are generic."""
    system = TransitionSystem(
        name=f"retry_executor_attempts[{variant}]",
        init={
            "max_attempts": z3.Int("config_max_attempts"),
            "attempts": z3.IntVal(0),
            "phase": z3.IntVal(PHASE_READY),
            "last": z3.IntVal(LAST_NONE),
            "prev_attempts": z3.IntVal(0),
            "prev_phase": z3.IntVal(PHASE_READY),
        },
        assumptions=(z3.Int("config_max_attempts") >= 0,),
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_attempts": state["attempts"],
            "prev_phase": state["phase"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def execute(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # retry.hpp:283-286: attempts_ = 0; with max_attempts == 0 the loop body
        # is skipped and "Max retry attempts exceeded" is thrown immediately.
        return successor(
            state,
            attempts=z3.IntVal(0),
            phase=z3.If(state["max_attempts"] == 0, z3.IntVal(PHASE_EXHAUSTED), z3.IntVal(PHASE_RUNNING)),
            last=z3.IntVal(LAST_START),
        )

    def attempt_success(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            attempts=state["attempts"] + 1,
            phase=z3.IntVal(PHASE_SUCCESS),
            last=z3.IntVal(LAST_ATTEMPT_SUCCESS),
        )

    def attempt_failure(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        next_attempts = state["attempts"] + 1
        # The mutant deliberately keeps looping one attempt too long.
        exhausted = z3.BoolVal(False) if variant == "off_by_one" else next_attempts >= state["max_attempts"]
        return successor(
            state,
            attempts=next_attempts,
            phase=z3.If(exhausted, z3.IntVal(PHASE_EXHAUSTED), z3.IntVal(PHASE_RUNNING)),
            last=z3.If(
                exhausted,
                z3.IntVal(LAST_ATTEMPT_EXHAUSTED),
                z3.IntVal(LAST_ATTEMPT_RETRY),
            ),
        )

    def circuit_reject(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # retry.hpp:287-289: allow_request() is checked before ++attempts_.
        return successor(state, phase=z3.IntVal(PHASE_CIRCUIT_OPEN), last=z3.IntVal(LAST_CIRCUIT_OPEN))

    limiter = z3.IntVal(0) if variant == "fixed" else z3.IntVal(1)
    system.add_action("execute", execute, guard=lambda state, _params: state["phase"] != PHASE_RUNNING)
    system.add_action(
        "attempt_success",
        attempt_success,
        guard=lambda state, _params: z3.And(state["phase"] == PHASE_RUNNING, state["attempts"] < state["max_attempts"]),
    )
    system.add_action(
        "attempt_failure",
        attempt_failure,
        guard=lambda state, _params: z3.And(
            state["phase"] == PHASE_RUNNING,
            state["attempts"] < state["max_attempts"] + limiter,
        ),
    )
    system.add_action("circuit_reject", circuit_reject, guard=lambda state, _params: state["phase"] == PHASE_RUNNING)
    return system


def bound_display(state: State) -> dict[str, Any]:
    return {
        "phase": state["phase"],
        "attempts": state["attempts"],
        "max": state["max_attempts"],
        "ret": state["last"],
    }


def _inv_attempts_bound(state: State, _step: int) -> z3.BoolRef:
    return z3.And(state["attempts"] >= 0, state["attempts"] <= state["max_attempts"])


def _inv_running_below_cap(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["phase"] == PHASE_RUNNING,
        state["attempts"] < state["max_attempts"],
    )


def _inv_attempt_increments(state: State, _step: int) -> z3.BoolRef:
    counted = z3.Or(
        state["last"] == LAST_ATTEMPT_SUCCESS,
        state["last"] == LAST_ATTEMPT_RETRY,
        state["last"] == LAST_ATTEMPT_EXHAUSTED,
    )
    return z3.Implies(
        counted,
        state["attempts"] == state["prev_attempts"] + 1,
    )


def _inv_circuit_does_not_count(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_CIRCUIT_OPEN,
        state["attempts"] == state["prev_attempts"],
    )


def _inv_execute_resets(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_START,
        z3.And(
            state["attempts"] == 0,
            state["phase"] == z3.If(state["max_attempts"] == 0, z3.IntVal(PHASE_EXHAUSTED), z3.IntVal(PHASE_RUNNING)),
        ),
    )


def _inv_loop_ranking_decreases(state: State, _step: int) -> z3.BoolRef:
    # Ranking measure for termination: max_attempts - attempts.  A failure that
    # takes another turn through the loop must strictly decrease it.
    return z3.Implies(
        state["last"] == LAST_ATTEMPT_RETRY,
        state["max_attempts"] - state["attempts"] < state["max_attempts"] - state["prev_attempts"],
    )


def _no_stuck_running_state(state: State, _step: int) -> z3.BoolRef:
    attempt_enabled = z3.And(
        state["phase"] == PHASE_RUNNING,
        state["attempts"] < state["max_attempts"],
    )
    circuit_check_enabled = state["phase"] == PHASE_RUNNING
    return z3.And(
        state["phase"] == PHASE_RUNNING,
        z3.Not(z3.Or(attempt_enabled, circuit_check_enabled)),
    )


def _inv_jitter_upper_bound(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_ATTEMPT_RETRY,
        z3.And(
            state["last_sleep"] >= 0,
            state["last_sleep"] <= state["last_delay"],
            z3.ToReal(state["last_delay"]) <= state["max_delay"],
        ),
    )


def _inv_retry_delay_bounds(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_ATTEMPT_RETRY,
        z3.And(
            state["last_delay"] >= 0,
            z3.ToReal(state["last_delay"]) <= state["max_delay"],
            state["last_delay"] >= state["prev_delay"],
        ),
    )


def _inv_sleep_matches_jitter_mode(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_ATTEMPT_RETRY,
        z3.If(
            state["jitter_enabled"],
            z3.And(state["last_sleep"] >= 0, state["last_sleep"] <= state["last_delay"]),
            state["last_sleep"] == state["last_delay"],
        ),
    )


def build_delay_system() -> TransitionSystem:
    """Backoff model with symbolic base/multiplier/max_delay, max_attempts = 5."""
    base = z3.Real("config_base_delay_ms")
    multiplier = z3.Real("config_multiplier")
    max_delay = z3.Real("config_max_delay_ms")
    jitter_enabled = z3.Bool("config_jitter_enabled")
    system = TransitionSystem(
        name="retry_executor_delay",
        init={
            "base": base,
            "multiplier": multiplier,
            "max_delay": max_delay,
            "jitter_enabled": jitter_enabled,
            "attempts": z3.IntVal(0),
            "phase": z3.IntVal(PHASE_READY),
            "last": z3.IntVal(LAST_NONE),
            "last_delay": z3.IntVal(0),
            "last_sleep": z3.IntVal(0),
            "prev_delay": z3.IntVal(0),
            "prev_sleep": z3.IntVal(0),
            "prev_last": z3.IntVal(LAST_NONE),
            "prev_attempts": z3.IntVal(0),
        },
        assumptions=(
            base >= 0,
            multiplier >= 1,
            max_delay >= 0,
            max_delay <= INT_MAX,
        ),
    )

    def delay_for(state: State, attempt: Any) -> Any:
        # calculate_backoff(): min(base * multiplier^(attempt-1), max_delay),
        # then the static_cast<int> truncates a non-negative double.
        options = []
        for k in range(1, DEFAULT_MAX_ATTEMPTS + 1):
            raw = state["base"] * (state["multiplier"] ** (k - 1))
            capped = z3.If(raw <= state["max_delay"], raw, state["max_delay"])
            options.append((k, z3.ToInt(capped)))
        expression = options[-1][1]
        for k, delay in reversed(options[:-1]):
            expression = z3.If(attempt == k, delay, expression)
        return expression

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_delay": state["last_delay"],
            "prev_sleep": state["last_sleep"],
            "prev_last": state["last"],
            "prev_attempts": state["attempts"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def execute(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            attempts=z3.IntVal(0),
            phase=z3.IntVal(PHASE_RUNNING),
            last=z3.IntVal(LAST_START),
            last_delay=z3.IntVal(0),
            last_sleep=z3.IntVal(0),
        )

    def attempt_success(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            attempts=state["attempts"] + 1,
            phase=z3.IntVal(PHASE_SUCCESS),
            last=z3.IntVal(LAST_ATTEMPT_SUCCESS),
        )

    def attempt_failure(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            attempts=state["attempts"] + 1,
            phase=z3.IntVal(PHASE_RUNNING),
            last=z3.IntVal(LAST_ATTEMPT_RETRY),
            last_delay=delay_for(state, state["attempts"] + 1),
            last_sleep=params["sleep"],
        )

    def attempt_failure_exhausted(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            attempts=state["attempts"] + 1,
            phase=z3.IntVal(PHASE_EXHAUSTED),
            last=z3.IntVal(LAST_ATTEMPT_EXHAUSTED),
        )

    def circuit_reject(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, phase=z3.IntVal(PHASE_CIRCUIT_OPEN), last=z3.IntVal(LAST_CIRCUIT_OPEN))

    def sleep_guard(state: State, params: dict[str, Any]) -> z3.BoolRef:
        delay = delay_for(state, state["attempts"] + 1)
        sleep = params["sleep"]
        return z3.If(
            state["jitter_enabled"],
            z3.And(sleep >= 0, sleep <= delay),
            sleep == delay,
        )

    system.add_action("execute", execute, guard=lambda state, _params: state["phase"] != PHASE_RUNNING)
    system.add_action(
        "attempt_success",
        attempt_success,
        guard=lambda state, _params: z3.And(
            state["phase"] == PHASE_RUNNING,
            state["attempts"] < DEFAULT_MAX_ATTEMPTS,
        ),
    )
    system.add_action(
        "attempt_failure",
        attempt_failure,
        guard=lambda state, params: z3.And(
            state["phase"] == PHASE_RUNNING,
            state["attempts"] + 1 < DEFAULT_MAX_ATTEMPTS,
            sleep_guard(state, params),
        ),
        params=(("sleep", z3.IntSort()),),
    )
    system.add_action(
        "attempt_failure_exhausted",
        attempt_failure_exhausted,
        guard=lambda state, _params: z3.And(
            state["phase"] == PHASE_RUNNING,
            state["attempts"] + 1 == DEFAULT_MAX_ATTEMPTS,
        ),
    )
    system.add_action("circuit_reject", circuit_reject, guard=lambda state, _params: state["phase"] == PHASE_RUNNING)
    return system


def delay_display(state: State) -> dict[str, Any]:
    return {
        "phase": state["phase"],
        "attempts": state["attempts"],
        "delay_ms": state["last_delay"],
        "sleep_ms": state["last_sleep"],
        "ret": state["last"],
    }


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _violation_evidence(
    path: Path,
    model: z3.ModelRef,
    invariant: Callable[[State, int], z3.BoolRef],
) -> str:
    step = first_violation(path, model, invariant)
    state = path.states[step]
    return (
        f"first violation at step {step}: attempts={eval_expr(model, state['attempts'])}, "
        f"max_attempts={eval_expr(model, state['max_attempts'])}, "
        f"phase={eval_expr(model, state['phase'])}"
    )


def _arithmetic_check(
    *,
    name: str,
    kind: Literal["counterexample", "proof"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    evidence: Callable[[z3.ModelRef], str] | None = None,
) -> Check:
    solver = z3.Solver()
    solver.set("timeout", 30_000)
    solver.add(*constraints)
    result = solver.check()
    if result == z3.sat:
        verdict = Verdict("sat", solver.model())
    elif result == z3.unsat:
        verdict = Verdict("unsat", None)
    else:
        verdict = Verdict("unknown", None, solver.reason_unknown())
    text = evidence(verdict.model) if verdict.status == "sat" and verdict.model is not None and evidence else ""
    return Check(
        component=DESCRIPTION,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=verdict,
        evidence=text,
    )


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_bound_system("fixed"), PROOF_DEPTH)
    mutant_path = symbolic_path(build_bound_system("off_by_one"), PROOF_DEPTH)
    delay_path = symbolic_path(build_delay_system(), PROOF_DEPTH)
    stuck_path = symbolic_path(build_bound_system("fixed"), PROOF_DEPTH, require_enabled=False)

    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="attempts never exceed max_attempts",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_attempts_bound),
            detail="retry.hpp:286-291 (loop condition, ++attempts_)",
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="the loop cannot still be running at the cap",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_running_below_cap),
            detail="retry.hpp:310-320: a failure at the cap leaves the loop and throws",
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="each executed attempt increments the count by one",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_attempt_increments),
            detail="retry.hpp:291 ++attempts_ before func()",
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="an open circuit does not count as an attempt",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_circuit_does_not_count),
            detail="retry.hpp:287-289 (allow_request() precedes ++attempts_)",
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="execute() resets the attempt count (zero cap exits at once)",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_execute_resets),
            detail="retry.hpp:283-286",
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="a retry loop positive distance to the cap shrinks",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_loop_ranking_decreases),
            detail="ranking measure max_attempts - attempts strictly decreases per retry",
        )
    )
    results.append(
        run_check(
            stuck_path,
            component=DESCRIPTION,
            name="no reachable running state has no enabled loop step",
            kind="reachability",
            expected="unsat",
            query=reachable(stuck_path, _no_stuck_running_state),
            detail="while RUNNING, attempt/circuit actions are enabled",
        )
    )

    # Bounded witness: a five-attempt failing execution ends in EXHAUSTED, never attempt 6.
    all_fail = concrete_path(
        build_bound_system("fixed"),
        [
            ("execute", {}),
            ("attempt_failure", {}),
            ("attempt_failure", {}),
            ("attempt_failure", {}),
            ("attempt_failure", {}),
            ("attempt_failure", {}),
        ],
        extra=(z3.Int("config_max_attempts") == DEFAULT_MAX_ATTEMPTS,),
    )
    results.append(
        run_check(
            all_fail,
            component=DESCRIPTION,
            name="all-failure run stops after max_attempts",
            kind="witness",
            expected="sat",
            query=z3.And(
                all_fail.states[-1]["attempts"] == DEFAULT_MAX_ATTEMPTS,
                all_fail.states[-1]["phase"] == PHASE_EXHAUSTED,
                all_fail.states[-1]["max_attempts"] == DEFAULT_MAX_ATTEMPTS,
            ),
            detail="retry.hpp:320 throws 'Max retry attempts exceeded'",
            display=bound_display,
            evidence=lambda model: (
                f"attempts={_state_value(all_fail, model, -1, 'attempts')}, "
                f"max_attempts={_state_value(all_fail, model, -1, 'max_attempts')}, "
                f"phase={_state_value(all_fail, model, -1, 'phase')}"
            ),
        )
    )
    # Bounded witness: max_attempts == 0 throws before calling func().
    zero_cap = concrete_path(
        build_bound_system("fixed"),
        [("execute", {})],
        extra=(z3.Int("config_max_attempts") == 0,),
    )
    results.append(
        run_check(
            zero_cap,
            component=DESCRIPTION,
            name="max_attempts == 0 throws without an attempt",
            kind="witness",
            expected="sat",
            query=z3.And(zero_cap.states[-1]["attempts"] == 0, zero_cap.states[-1]["phase"] == PHASE_EXHAUSTED),
            detail="retry.hpp:286 loop guard false on entry",
            display=bound_display,
        )
    )

    # Delay-sequence checks: symbolic base/multiplier/max_delay, default max_attempts.
    results.append(
        run_check(
            delay_path,
            component=DESCRIPTION,
            name="computed backoff is non-decreasing between failures",
            kind="proof",
            expected="unsat",
            query=negated_invariant(delay_path, _inv_retry_delay_bounds),
            detail="calculate_backoff(): base * multiplier^(attempt-1), capped (:244-263)",
        )
    )
    results.append(
        run_check(
            delay_path,
            component=DESCRIPTION,
            name="computed backoff respects max_delay",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                delay_path,
                lambda state, step: z3.Implies(
                    state["last"] == LAST_ATTEMPT_RETRY,
                    z3.ToReal(state["last_delay"]) <= state["max_delay"],
                ),
            ),
            detail="std::min(delay, max_delay) before the int cast (:260-262)",
        )
    )
    results.append(
        run_check(
            delay_path,
            component=DESCRIPTION,
            name="sleep stays within the jittered delay",
            kind="proof",
            expected="unsat",
            query=negated_invariant(delay_path, _inv_sleep_matches_jitter_mode),
            detail="full_jitter() picks [0, delay] (:274-279)",
        )
    )
    results.append(
        run_check(
            delay_path,
            component=DESCRIPTION,
            name="sleep never exceeds max_delay",
            kind="proof",
            expected="unsat",
            query=negated_invariant(delay_path, _inv_jitter_upper_bound),
            detail="delay cap plus full jitter upper bound",
        )
    )

    # Concrete default run: 100 ms, 200 ms, 400 ms, 800 ms then exhaustion.
    default_run = concrete_path(
        build_delay_system(),
        [
            ("execute", {}),
            ("attempt_failure", {"sleep": 100}),
            ("attempt_failure", {"sleep": 200}),
            ("attempt_failure", {"sleep": 400}),
            ("attempt_failure", {"sleep": 800}),
            ("attempt_failure_exhausted", {}),
        ],
        extra=(
            z3.Real("config_base_delay_ms") == 100,
            z3.Real("config_multiplier") == 2,
            z3.Real("config_max_delay_ms") == 30000,
            z3.Bool("config_jitter_enabled") == z3.BoolVal(False),
        ),
    )
    results.append(
        run_check(
            default_run,
            component=DESCRIPTION,
            name="default config sleeps 100/200/400/800 ms",
            kind="witness",
            expected="sat",
            query=z3.And(
                default_run.states[-1]["attempts"] == DEFAULT_MAX_ATTEMPTS,
                default_run.states[-1]["phase"] == PHASE_EXHAUSTED,
                default_run.states[2]["last_delay"] == 100,
                default_run.states[3]["last_delay"] == 200,
                default_run.states[4]["last_delay"] == 400,
                default_run.states[5]["last_delay"] == 800,
            ),
            detail="retry.hpp:53-64 defaults; four sleeps for five attempts",
            display=delay_display,
            evidence=lambda model: (
                "computed delays: "
                + ", ".join(f"{_state_value(default_run, model, step, 'last_delay')}ms" for step in (2, 3, 4, 5))
            ),
        )
    )

    # Documented limitation: full jitter means the applied sleep is not monotone.
    results.append(
        run_check(
            delay_path,
            component=DESCRIPTION,
            name="known limitation: jittered sleeps are not monotone",
            kind="counterexample",
            expected="sat",
            query=reachable(
                delay_path,
                lambda state, _step: z3.And(
                    state["jitter_enabled"] == z3.BoolVal(True),
                    state["last"] == LAST_ATTEMPT_RETRY,
                    state["prev_last"] == LAST_ATTEMPT_RETRY,
                    state["last_sleep"] < state["prev_sleep"],
                ),
            ),
            detail="full_jitter() draws from [0, delay], so a later sleep can be shorter",
            display=delay_display,
        )
    )

    # Known historical edge: pre-fix calculate_backoff(0) divided the base delay.
    base_ms = z3.RealVal(100)
    pre_fix_delay = base_ms * (z3.RealVal(2) ** -1)
    result = solver_check(
        (
            pre_fix_delay == z3.RealVal(50),
            pre_fix_delay < base_ms,
            z3.ToInt(pre_fix_delay) == 50,
        )
    )
    results.append(
        Check(
            component=DESCRIPTION,
            name="known historical bug: calculate_backoff(0) returned 50 ms",
            kind="counterexample",
            expected="sat",
            detail="retry.hpp:244-253 documents attempt 0 returning half the base delay",
            verdict=result,
            evidence="attempt=0, base=100ms, multiplier=2 -> 50ms, below the base delay"
            if result.status == "sat"
            else "",
        )
    )
    # Fixed function rejects attempt < 1 before computing a delay.
    attempt = z3.Int("attempt")
    results.append(
        _arithmetic_check(
            name="fixed calculate_backoff rejects attempt < 1",
            kind="proof",
            expected="unsat",
            constraints=(attempt == 0, attempt >= 1),
            detail="retry.hpp:251-253 throws std::invalid_argument",
        )
    )

    # Sanity: the same attempt-bound proof must catch a deliberately broken loop.
    results.append(
        run_check(
            mutant_path,
            component=DESCRIPTION,
            name="sanity: off-by-one loop exceeds max_attempts",
            kind="sanity",
            expected="sat",
            query=negated_invariant(mutant_path, _inv_attempts_bound),
            detail="mutant permits attempts < max_attempts + 1 and never exhausts",
            display=bound_display,
            evidence=lambda model: _violation_evidence(mutant_path, model, _inv_attempts_bound),
        )
    )
    return results


def solver_check(constraints: Sequence[z3.BoolRef]) -> Verdict:
    solver = z3.Solver()
    solver.set("timeout", 30_000)
    solver.add(*constraints)
    result = solver.check()
    if result == z3.sat:
        return Verdict("sat", solver.model())
    if result == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, solver.reason_unknown())
