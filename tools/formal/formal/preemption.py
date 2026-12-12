"""Bounded model of ``nova::preemption::ShutdownCoordinator::extend_timeout``.

Source of truth (all line numbers are from the tree at verification time):

* ``include/cuda/preemption/preemption_handler.h:104-112`` -- the contract:
  a non-positive extension is refused (returns false, budget unchanged); the
  shutdown budget is observed through ``get_remaining_timeout()`` and counts
  down as the shutdown proceeds.
* ``src/cuda/preemption/preemption_handler.cpp:518-529`` --
  ``get_remaining_timeout()`` returns the configured budget while idle and
  ``max(stored_budget - whole_seconds_elapsed, 0)`` while a shutdown is active.
* ``src/cuda/preemption/preemption_handler.cpp:531-552`` -- fixed
  ``extend_timeout()``: ``count() <= 0`` returns false without touching the
  budget; otherwise it stores ``timeout_remaining + count()``.
* ``src/cuda/preemption/preemption_handler.cpp:372-395`` --
  ``request_shutdown()`` returns early while a shutdown is in progress and
  otherwise resets ``timeout_remaining`` to ``config.shutdown_timeout``.
* ``src/cuda/preemption/preemption_handler.cpp:346-370`` --
  ``shutdown()`` refuses to reset while a shutdown is mid-flight.
* git commit ``2032309`` ("extend_timeout accepted a negative argument and
  shrank the budget") documents the pre-fix body (sum unconditionally, return
  true) and the measured trace reproduced below: 5 s configured, +10 s
  extension, 1 s elapsed -> 14 s remaining, then ``extend_timeout(1s - 14s)``
  dropped the remaining time to 1 s.

Abstraction: the shutdown worker runs (begin -> checkpoint -> finalize) as an
atomic ``worker`` action that advances the phase.  Callbacks, real threads and
mutexes are not modelled; the phase is only used to check progress/deadlock
freedom and to mirror the ``shutdown()`` guard.  Time advances in whole seconds,
matching the ``duration_cast<std::chrono::seconds>`` truncation in
``get_remaining_timeout()``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    clamped_zero,
    concrete_path,
    eval_expr,
    first_violation,
    format_value,
    negated_invariant,
    reachable,
    run_check,
    symbolic_path,
)

Variant = Literal["fixed", "pre_fix", "off_by_one"]

# ShutdownPhase values, in declaration order (preemption_handler.h:13).
PHASE_IDLE = 0
PHASE_SIGNALING = 1
PHASE_CHECKPOINTING = 2
PHASE_FINALIZING = 3
PHASE_COMPLETE = 4

# Ghost tag: which action produced the current state.
LAST_NONE = 0
LAST_INIT = 1
LAST_REQUEST_EFFECTIVE = 2
LAST_REQUEST_IGNORED = 3
LAST_EXTEND = 4
LAST_TICK = 5
LAST_WORKER = 6
LAST_SHUTDOWN = 7
LAST_SHUTDOWN_IGNORED = 8

DEFAULT_SHUTDOWN_TIMEOUT_S = 30
PROOF_DEPTH = 8

DESCRIPTION = "ShutdownCoordinator::extend_timeout"


def raw_budget(state: State) -> Any:
    """Stored budget minus elapsed seconds; may be negative after expiry."""
    return state["budget"] - state["elapsed"]


def remaining_timeout(state: State) -> Any:
    """``get_remaining_timeout()`` (preemption_handler.cpp:518-529)."""
    return z3.If(state["active"], clamped_zero(raw_budget(state)), state["cfg"])


def build_system(variant: Variant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"shutdown_coordinator[{variant}]",
        init={
            "cfg": z3.IntVal(DEFAULT_SHUTDOWN_TIMEOUT_S),
            "budget": z3.IntVal(DEFAULT_SHUTDOWN_TIMEOUT_S),
            "elapsed": z3.IntVal(0),
            "active": z3.BoolVal(False),
            "phase": z3.IntVal(PHASE_IDLE),
            "last": z3.IntVal(LAST_NONE),
            "last_dt": z3.IntVal(0),
            "last_ret": z3.BoolVal(False),
            "prev_budget": z3.IntVal(DEFAULT_SHUTDOWN_TIMEOUT_S),
            "prev_elapsed": z3.IntVal(0),
            "prev_raw": z3.IntVal(DEFAULT_SHUTDOWN_TIMEOUT_S),
            "prev_remaining": z3.IntVal(DEFAULT_SHUTDOWN_TIMEOUT_S),
            "prev_active": z3.BoolVal(False),
            "prev_phase": z3.IntVal(PHASE_IDLE),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts: dict[str, Any] = {
            "prev_budget": state["budget"],
            "prev_elapsed": state["elapsed"],
            "prev_raw": raw_budget(state),
            "prev_remaining": remaining_timeout(state),
            "prev_active": state["active"],
            "prev_phase": state["phase"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def initialize(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # preemption_handler.cpp:341-344: config copied, timeout_remaining = config.
        # elapsed is deliberately left alone: initialize() does not touch
        # shutdown_start, so a call made mid-round does not restart the clock.
        return successor(
            state,
            cfg=params["cfg_in"],
            budget=params["cfg_in"],
            last=z3.IntVal(LAST_INIT),
            last_dt=z3.IntVal(0),
            last_ret=z3.BoolVal(True),
        )

    def request_shutdown(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # preemption_handler.cpp:372-395: early return while in progress, else
        # reset the budget/start time and mark the shutdown in progress.
        effective = z3.Not(state["active"])
        return successor(
            state,
            budget=z3.If(effective, state["cfg"], state["budget"]),
            elapsed=z3.If(effective, z3.IntVal(0), state["elapsed"]),
            active=z3.BoolVal(True),
            last=z3.If(effective, z3.IntVal(LAST_REQUEST_EFFECTIVE), z3.IntVal(LAST_REQUEST_IGNORED)),
            last_dt=z3.IntVal(0),
            last_ret=effective,
        )

    def extend(state: State, params: dict[str, Any]) -> dict[str, Any]:
        additional = params["dt"]
        positive = additional > 0
        if variant == "fixed":
            # preemption_handler.cpp:547-551.
            budget = z3.If(positive, state["budget"] + additional, state["budget"])
            result = positive
        elif variant == "off_by_one":
            # Deliberately broken mutant used by the harness self-check.
            budget = z3.If(positive, state["budget"] + additional + 1, state["budget"])
            result = positive
        else:
            # Pre-fix commit 2032309: unconditional sum and unconditional true.
            budget = state["budget"] + additional
            result = z3.BoolVal(True)
        return successor(
            state,
            budget=budget,
            last=z3.IntVal(LAST_EXTEND),
            last_dt=additional,
            last_ret=result,
        )

    def tick(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # get_remaining_timeout() reads steady_clock now - shutdown_start.
        return successor(
            state,
            elapsed=state["elapsed"] + params["delta"],
            last=z3.IntVal(LAST_TICK),
            last_dt=z3.IntVal(0),
            last_ret=z3.BoolVal(True),
        )

    def worker(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # begin_graceful_shutdown -> checkpoint_coordinated -> finalize_shutdown.
        return successor(
            state,
            phase=state["phase"] + 1,
            last=z3.IntVal(LAST_WORKER),
            last_dt=z3.IntVal(0),
            last_ret=z3.BoolVal(True),
        )

    def shutdown(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # preemption_handler.cpp:353-369: refuse mid-flight, else reset flags/phase.
        can_reset = z3.Not(z3.And(state["active"], state["phase"] != PHASE_COMPLETE))
        return successor(
            state,
            active=z3.If(can_reset, z3.BoolVal(False), state["active"]),
            phase=z3.If(can_reset, z3.IntVal(PHASE_IDLE), state["phase"]),
            last=z3.If(can_reset, z3.IntVal(LAST_SHUTDOWN), z3.IntVal(LAST_SHUTDOWN_IGNORED)),
            last_dt=z3.IntVal(0),
            last_ret=can_reset,
        )

    system.add_action(
        "initialize",
        initialize,
        guard=lambda _state, params: params["cfg_in"] >= 0,
        params=(("cfg_in", z3.IntSort()),),
    )
    system.add_action("request_shutdown", request_shutdown)
    system.add_action("extend_timeout", extend, params=(("dt", z3.IntSort()),))
    system.add_action(
        "tick",
        tick,
        guard=lambda state, params: z3.And(state["active"], params["delta"] >= 1),
        params=(("delta", z3.IntSort()),),
    )
    system.add_action(
        "worker_step",
        worker,
        guard=lambda state, _params: z3.And(state["active"], state["phase"] < PHASE_COMPLETE),
    )
    system.add_action("shutdown", shutdown)
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "active": state["active"],
        "phase": state["phase"],
        "budget": state["budget"],
        "elapsed": state["elapsed"],
        "remaining": remaining_timeout(state),
        "ret": state["last_ret"],
        "dt": state["last_dt"],
    }


def _inv_nonpositive_refused(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == LAST_EXTEND, state["last_dt"] <= 0),
        z3.And(
            state["last_ret"] == z3.BoolVal(False),
            state["budget"] == state["prev_budget"],
            state["elapsed"] == state["prev_elapsed"],
            remaining_timeout(state) == state["prev_remaining"],
        ),
    )


def _inv_positive_exact_active(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == LAST_EXTEND, state["last_dt"] > 0, state["prev_active"] == z3.BoolVal(True)),
        z3.And(
            state["last_ret"] == z3.BoolVal(True),
            state["budget"] == state["prev_budget"] + state["last_dt"],
            remaining_timeout(state) == clamped_zero(state["prev_raw"] + state["last_dt"]),
        ),
    )


def _inv_budget_stable_except_reset_or_extend(state: State, _step: int) -> z3.BoolRef:
    resets = z3.Or(
        state["last"] == LAST_INIT,
        state["last"] == LAST_REQUEST_EFFECTIVE,
        state["last"] == LAST_EXTEND,
    )
    return z3.Implies(z3.Not(resets), state["budget"] == state["prev_budget"])


def _inv_tick_non_increasing(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_TICK,
        remaining_timeout(state) <= state["prev_remaining"],
    )


def _inv_request_effective_resets(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_REQUEST_EFFECTIVE,
        z3.And(state["budget"] == state["cfg"], state["elapsed"] == 0, state["active"] == z3.BoolVal(True)),
    )


def _inv_request_ignored_noop(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_REQUEST_IGNORED,
        z3.And(
            state["budget"] == state["prev_budget"],
            state["elapsed"] == state["prev_elapsed"],
            state["active"] == state["prev_active"],
            state["phase"] == state["prev_phase"],
        ),
    )


def _inv_shutdown_ignored_noop(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == LAST_SHUTDOWN_IGNORED,
        z3.And(
            state["budget"] == state["prev_budget"],
            state["elapsed"] == state["prev_elapsed"],
            state["active"] == state["prev_active"],
            state["phase"] == state["prev_phase"],
        ),
    )


def _inv_budget_non_negative(state: State, _step: int) -> z3.BoolRef:
    return z3.And(state["budget"] >= 0, state["cfg"] >= 0, remaining_timeout(state) >= 0)


def _inv_phase_in_range(state: State, _step: int) -> z3.BoolRef:
    return z3.And(state["phase"] >= PHASE_IDLE, state["phase"] <= PHASE_COMPLETE)


def _no_stuck_active_round(state: State, _step: int) -> z3.BoolRef:
    worker_enabled = z3.And(state["active"], state["phase"] < PHASE_COMPLETE)
    return z3.And(
        state["active"] == z3.BoolVal(True),
        state["phase"] != PHASE_COMPLETE,
        z3.Not(worker_enabled),
    )


def _proof(
    path: Path,
    *,
    name: str,
    invariant: Callable[[State, int], z3.BoolRef],
    detail: str,
) -> Check:
    return run_check(
        path,
        component=DESCRIPTION,
        name=name,
        kind="proof",
        expected="unsat",
        query=negated_invariant(path, invariant),
        detail=detail,
    )


def _counterexample(
    path: Path,
    *,
    name: str,
    kind: Literal["counterexample", "sanity", "witness"],
    query: z3.BoolRef,
    detail: str,
    evidence: Callable[[z3.ModelRef], str] | None = None,
) -> Check:
    return run_check(
        path,
        component=DESCRIPTION,
        name=name,
        kind=kind,
        expected="sat",
        query=query,
        detail=detail,
        display=display,
        evidence=evidence,
    )


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_system("fixed"), PROOF_DEPTH)
    prefix_path = symbolic_path(build_system("pre_fix"), PROOF_DEPTH)
    mutant_path = symbolic_path(build_system("off_by_one"), PROOF_DEPTH)

    results.append(
        _proof(
            fixed_path,
            name="non-positive extension is refused and changes nothing",
            invariant=_inv_nonpositive_refused,
            detail="preemption_handler.cpp:547-549 (returns false before the store)",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="positive extension while active adds exactly dt",
            invariant=_inv_positive_exact_active,
            detail="preemption_handler.cpp:550-551 + get_remaining_timeout() at :518-529",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="only a reset or extend_timeout changes the budget",
            invariant=_inv_budget_stable_except_reset_or_extend,
            detail="tick/worker/shutdown leave timeout_remaining alone (:346-370, :511-529)",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="budget and remaining time are non-negative",
            invariant=_inv_budget_non_negative,
            detail="initialize() accepts cfg>=0; positive-only extension keeps the budget non-negative",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="elapsed time only decreases remaining time",
            invariant=_inv_tick_non_increasing,
            detail="get_remaining_timeout() subtracts elapsed whole seconds (:526-528)",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="effective request_shutdown resets budget to config",
            invariant=_inv_request_effective_resets,
            detail="preemption_handler.cpp:379-381",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="request_shutdown during a round is ignored",
            invariant=_inv_request_ignored_noop,
            detail="preemption_handler.cpp:373-375",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="shutdown() during a live round does not reset state",
            invariant=_inv_shutdown_ignored_noop,
            detail="preemption_handler.cpp:353-355",
        )
    )
    results.append(
        _proof(
            fixed_path,
            name="phase stays in the declared ShutdownPhase range",
            invariant=_inv_phase_in_range,
            detail="preemption_handler.h:13",
        )
    )
    stuck_path = symbolic_path(build_system("fixed"), PROOF_DEPTH, require_enabled=False)
    results.append(
        run_check(
            stuck_path,
            component=DESCRIPTION,
            name="no active round is stuck before Complete",
            kind="reachability",
            expected="unsat",
            query=reachable(stuck_path, _no_stuck_active_round),
            detail="the worker action (begin/checkpoint/finalize) is always enabled until Complete",
        )
    )

    # Bounded liveness witness: request_shutdown then four worker steps reaches Complete.
    progress = concrete_path(
        build_system("fixed"),
        [
            ("initialize", {"cfg_in": 5}),
            ("request_shutdown", {}),
            ("worker_step", {}),
            ("worker_step", {}),
            ("worker_step", {}),
            ("worker_step", {}),
        ],
    )
    results.append(
        _counterexample(
            progress,
            name="a requested shutdown reaches Complete",
            kind="witness",
            query=z3.And(
                progress.states[-1]["phase"] == PHASE_COMPLETE,
                progress.states[-1]["active"] == z3.BoolVal(True),
            ),
            detail="request_shutdown -> begin -> checkpoint -> finalize",
            evidence=lambda model: (
                f"phase={state_value(progress, model, -1, 'phase')}, "
                f"active={state_value(progress, model, -1, 'active')}"
            ),
        )
    )

    # Known historical defect: pre-fix implementation accepted a negative extension.
    pre_fix_run = concrete_path(
        build_system("pre_fix"),
        [
            ("initialize", {"cfg_in": 5}),
            ("request_shutdown", {}),
            ("extend_timeout", {"dt": 10}),
            ("tick", {"delta": 1}),
            ("extend_timeout", {"dt": -13}),
        ],
    )
    results.append(
        _counterexample(
            pre_fix_run,
            name="pre-fix: extend_timeout(1s - 14s) shrinks 14s to 1s",
            kind="counterexample",
            query=z3.And(
                pre_fix_run.states[-1]["budget"] == 2,
                pre_fix_run.states[-1]["elapsed"] == 1,
                pre_fix_run.states[-1]["last_ret"] == z3.BoolVal(True),
                pre_fix_run.states[-1]["last_dt"] == -13,
            ),
            detail="commit 2032309 message: 5s config + 10s extension, 1s elapsed",
            evidence=lambda model: _preemption_evidence(pre_fix_run, model),
        )
    )
    # The same negative extension under the fixed model is refused.
    fixed_replay = concrete_path(
        build_system("fixed"),
        [
            ("initialize", {"cfg_in": 5}),
            ("request_shutdown", {}),
            ("extend_timeout", {"dt": 10}),
            ("tick", {"delta": 1}),
            ("extend_timeout", {"dt": -13}),
        ],
    )
    results.append(
        _counterexample(
            fixed_replay,
            name="fixed replay: the same call is refused and leaves 14s",
            kind="counterexample",
            query=z3.And(
                fixed_replay.states[-1]["budget"] == 15,
                fixed_replay.states[-1]["elapsed"] == 1,
                fixed_replay.states[-1]["last_ret"] == z3.BoolVal(False),
                fixed_replay.states[-1]["last_dt"] == -13,
            ),
            detail="preemption_handler.cpp:547-549",
            evidence=lambda model: _preemption_evidence(fixed_replay, model),
        )
    )

    # Direct wording of the historical defect: a stored 14 s budget cut to 1 s.
    direct_pre_fix = concrete_path(
        build_system("pre_fix"),
        [
            ("initialize", {"cfg_in": 14}),
            ("request_shutdown", {}),
            ("extend_timeout", {"dt": -13}),
        ],
    )
    results.append(
        _counterexample(
            direct_pre_fix,
            name="pre-fix: stored budget 14s shrinks to 1s",
            kind="counterexample",
            query=z3.And(
                direct_pre_fix.states[-1]["prev_budget"] == 14,
                direct_pre_fix.states[-1]["budget"] == 1,
                direct_pre_fix.states[-1]["last_ret"] == z3.BoolVal(True),
            ),
            detail="commit 2032309 pre-fix body applied extend_timeout(-13s)",
            evidence=lambda model: (
                f"stored budget 14s -> {state_value(direct_pre_fix, model, -1, 'budget')}s, "
                f"remaining 14s -> {eval_remaining(direct_pre_fix.states[-1], model)}s, "
                f"extend(-13s) returned "
                f"{format_value(state_value(direct_pre_fix, model, -1, 'last_ret'))}"
            ),
        )
    )

    # Sanity: the same proof query must detect the pre-fix implementation.
    results.append(
        run_check(
            prefix_path,
            component=DESCRIPTION,
            name="sanity: pre-fix model violates the refusal property",
            kind="sanity",
            expected="sat",
            query=negated_invariant(prefix_path, _inv_nonpositive_refused),
            detail="query identical to the first proof above, run on the pre-fix body",
            display=display,
            evidence=lambda model: _violation_evidence(prefix_path, model, _inv_nonpositive_refused),
        )
    )
    # Sanity: a deliberately off-by-one implementation must be caught.
    results.append(
        run_check(
            mutant_path,
            component=DESCRIPTION,
            name="sanity: off-by-one model violates exact extension",
            kind="sanity",
            expected="sat",
            query=negated_invariant(mutant_path, _inv_positive_exact_active),
            detail="mutant adds dt+1; the exact-extension proof must reject it",
            display=display,
            evidence=lambda model: _violation_evidence(mutant_path, model, _inv_positive_exact_active),
        )
    )
    return results


def state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _preemption_evidence(path: Path, model: z3.ModelRef) -> str:
    budget_before = state_value(path, model, 3, "budget")
    budget_after = state_value(path, model, -1, "budget")
    elapsed_after = state_value(path, model, -1, "elapsed")
    remaining_before = eval_remaining(path.states[4], model)
    remaining_after = eval_remaining(path.states[-1], model)
    returned = format_value(state_value(path, model, -1, "last_ret"))
    dt = state_value(path, model, -1, "last_dt")
    return (
        f"stored budget {budget_before}s -> {budget_after}s, "
        f"remaining {remaining_before}s -> {remaining_after}s, "
        f"extend({dt}s) returned {returned}, elapsed={elapsed_after}s"
    )


def _violation_evidence(
    path: Path,
    model: z3.ModelRef,
    invariant: Callable[[State, int], z3.BoolRef],
) -> str:
    step = first_violation(path, model, invariant)
    state = path.states[step]
    budget = eval_expr(model, state["budget"])
    previous = eval_expr(model, state["prev_budget"])
    dt = eval_expr(model, state["last_dt"])
    returned = format_value(eval_expr(model, state["last_ret"]))
    remaining = eval_expr(model, remaining_timeout(state))
    return (
        f"first violation at step {step}: budget {previous}s -> {budget}s, "
        f"extend({dt}s) returned {returned}, remaining={remaining}s"
    )


def eval_remaining(state: State, model: z3.ModelRef) -> int:
    return int(eval_expr(model, remaining_timeout(state)))
