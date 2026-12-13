"""Bounded models of ``nova::error::timeout_context`` and ``timeout_manager``.

Source of truth (line numbers from the tree at verification time):

* ``src/cuda/error/timeout_context.cpp:5-24`` -- the context constructor copies
  the parent's remaining time when the requested timeout is zero or longer
  than what the parent has left, then registers with ``start_operation``.  The
  comment documents the pre-fix behaviour: only a zero timeout consulted the
  parent, so ``parent(50 ms)`` + ``child(&parent, 5000 ms)`` reported 4999 ms
  remaining and kept counting after the parent expired.
* ``src/cuda/error/timeout_context.cpp:26-40`` -- ``~timeout_context`` calls
  ``end_operation``; ``remaining()``/``is_expired()`` forward to the manager.
* ``include/cuda/error/timeout_context.hpp:35-37,76-83`` -- effective deadline
  is ``min(parent_deadline, start + timeout)``; remaining is clamped at zero
  and ``is_expired`` is the query that distinguishes "expired" from "just
  under a millisecond left".
* ``src/cuda/error/timeout.cpp:24-45`` -- ``start_operation`` refuses at
  ``max_concurrent_`` and returns 0 without inserting; ids come from
  ``next_id_++`` starting at 1.
* ``src/cuda/error/timeout.cpp:79-104`` -- ``end_operation`` erases the id;
  ``get_remaining`` clamps at zero on ``now >= deadline``; ``is_expired`` is
  strict (``now > deadline``).
* ``src/cuda/error/timeout.cpp:152-155`` -- ``active_count`` is the size of the
  operation map.
* ``src/cuda/error/timeout.cpp:181-209`` -- the watchdog collects
  un-notified, un-cancelled expired operations under the lock, marks
  ``notified`` before releasing it, and then invokes the callback.  The
  ``operation_context::notified`` comment (timeout.hpp:196-206) is the reason
  one operation must not be reported twice.

Abstraction: the clock advances in whole milliseconds (matching the
``duration_cast<milliseconds>`` truncation).  The operation map is reduced to a
count plus ``started_ok``/``ended`` ghost counters; the model tracks one live
operation for the remaining/expired/notified properties and a separate counter
system for capacity.  Parent/child lifetimes are modelled with one parent and
one child; a child is only started while the parent is tracked (a refused
parent id 0 therefore is not modelled, see README limitations).
"""

from __future__ import annotations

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
    int_min,
    negated_invariant,
    reachable,
    run_check,
    symbolic_path,
)

DESCRIPTION = "timeout_context/timeout_manager"
PROOF_DEPTH = 10

# Ghost tag: which action produced the current state.
OP_LAST_NONE = 0
OP_LAST_START = 1
OP_LAST_TICK = 2
OP_LAST_END = 3
OP_LAST_NOTIFY = 4

ACCOUNT_LAST_NONE = 0
ACCOUNT_LAST_START = 1
ACCOUNT_LAST_END_TRACKED = 2
ACCOUNT_LAST_END_UNKNOWN = 3

PROP_LAST_NONE = 0
PROP_LAST_PARENT_START = 1
PROP_LAST_CHILD_START = 2
PROP_LAST_TICK = 3
PROP_LAST_END_PARENT = 4
PROP_LAST_END_CHILD = 5


def operation_remaining(state: State) -> Any:
    """``timeout_manager::get_remaining`` for the single tracked operation."""
    return z3.If(state["tracked"], clamped_zero(state["deadline"] - state["now"]), z3.IntVal(0))


def operation_expired(state: State) -> z3.BoolRef:
    """``timeout_manager::is_expired``: strict comparison, false when untracked."""
    return z3.And(state["tracked"], state["now"] > state["deadline"])


# ---------------------------------------------------------------------------
# One operation: remaining time, expiry monotonicity, watchdog notification.
# ---------------------------------------------------------------------------


def build_operation_system() -> TransitionSystem:
    system = TransitionSystem(
        name="timeout_operation",
        init={
            "now": z3.IntVal(0),
            "tracked": z3.BoolVal(False),
            "deadline": z3.IntVal(0),
            "notified": z3.BoolVal(False),
            "notifications": z3.IntVal(0),
            "last": z3.IntVal(OP_LAST_NONE),
            "last_timeout": z3.IntVal(0),
            "prev_tracked": z3.BoolVal(False),
            "prev_remaining": z3.IntVal(0),
            "prev_expired": z3.BoolVal(False),
            "prev_notified": z3.BoolVal(False),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_tracked": state["tracked"],
            "prev_remaining": operation_remaining(state),
            "prev_expired": operation_expired(state),
            "prev_notified": state["notified"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def start(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # timeout.cpp:24-45: deadline = now + timeout, inserted into the map.
        return successor(
            state,
            deadline=state["now"] + params["timeout"],
            tracked=z3.BoolVal(True),
            notified=z3.BoolVal(False),
            notifications=z3.IntVal(0),
            last=z3.IntVal(OP_LAST_START),
            last_timeout=params["timeout"],
        )

    def tick(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, now=state["now"] + params["delta"], last=z3.IntVal(OP_LAST_TICK))

    def end(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, tracked=z3.BoolVal(False), last=z3.IntVal(OP_LAST_END))

    def notify(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # timeout.cpp:191-208: only expired, non-cancelled, un-notified ops are reported.
        return successor(
            state,
            notified=z3.BoolVal(True),
            notifications=state["notifications"] + 1,
            last=z3.IntVal(OP_LAST_NOTIFY),
        )

    system.add_action(
        "start",
        start,
        guard=lambda state, params: z3.And(
            state["tracked"] == z3.BoolVal(False),
            params["timeout"] >= 0,
        ),
        params=(("timeout", z3.IntSort()),),
    )
    system.add_action(
        "tick",
        tick,
        guard=lambda state, params: z3.And(state["tracked"], params["delta"] >= 1),
        params=(("delta", z3.IntSort()),),
    )
    system.add_action("end", end, guard=lambda state, _params: state["tracked"])
    system.add_action(
        "notify",
        notify,
        guard=lambda state, _params: z3.And(
            state["tracked"],
            state["now"] > state["deadline"],
            state["notified"] == z3.BoolVal(False),
        ),
    )
    return system


def operation_display(state: State) -> dict[str, Any]:
    return {
        "now": state["now"],
        "tracked": state["tracked"],
        "deadline": state["deadline"],
        "remaining": operation_remaining(state),
        "expired": operation_expired(state),
        "notified": state["notified"],
        "calls": state["notifications"],
    }


def _op_tick_non_increasing(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == OP_LAST_TICK,
        operation_remaining(state) <= state["prev_remaining"],
    )


def _op_expired_monotone(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == OP_LAST_TICK, state["prev_tracked"], state["prev_expired"]),
        operation_expired(state),
    )


def _op_expired_has_zero_remaining(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(operation_expired(state), operation_remaining(state) == 0)


def _op_start_exact(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == OP_LAST_START,
        z3.And(
            operation_remaining(state) == state["last_timeout"],
            operation_expired(state) == z3.BoolVal(False),
            state["notified"] == z3.BoolVal(False),
            state["notifications"] == 0,
        ),
    )


def _op_notification_count(state: State, _step: int) -> z3.BoolRef:
    return z3.And(
        state["notifications"] >= 0,
        state["notifications"] <= 1,
        z3.Implies(state["last"] == OP_LAST_NOTIFY, state["notified"] == z3.BoolVal(True)),
    )


def _op_notify_only_when_expired(state: State, _step: int) -> z3.BoolRef:
    # The watchdog only reports operations whose deadline has passed.
    return z3.Implies(
        state["last"] == OP_LAST_NOTIFY,
        z3.And(state["tracked"], state["now"] > state["deadline"]),
    )


# ---------------------------------------------------------------------------
# Manager capacity: active count never negative, bounded, and zero when balanced.
# ---------------------------------------------------------------------------


def build_accounting_system(variant: Literal["fixed", "refusal_increments"] = "fixed") -> TransitionSystem:
    max_concurrent = z3.Int("config_max_concurrent")
    system = TransitionSystem(
        name=f"timeout_manager_accounting[{variant}]",
        init={
            "max_concurrent": max_concurrent,
            "count": z3.IntVal(0),
            "next_id": z3.IntVal(1),
            "last": z3.IntVal(ACCOUNT_LAST_NONE),
            "last_ret": z3.IntVal(0),
            "starts_ok": z3.IntVal(0),
            "ends_done": z3.IntVal(0),
            "prev_count": z3.IntVal(0),
            "prev_next_id": z3.IntVal(1),
            "prev_starts_ok": z3.IntVal(0),
            "prev_ends_done": z3.IntVal(0),
        },
        assumptions=(max_concurrent >= 0,),
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_count": state["count"],
            "prev_next_id": state["next_id"],
            "prev_starts_ok": state["starts_ok"],
            "prev_ends_done": state["ends_done"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def start(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        accepted = state["count"] < state["max_concurrent"]
        started = z3.If(accepted, state["count"] + 1, state["count"])
        if variant == "refusal_increments":
            started = state["count"] + 1  # deliberately broken mutant
        return successor(
            state,
            count=started,
            next_id=z3.If(accepted, state["next_id"] + 1, state["next_id"]),
            last_ret=z3.If(accepted, state["next_id"], z3.IntVal(0)),
            starts_ok=z3.If(accepted, state["starts_ok"] + 1, state["starts_ok"]),
            last=z3.IntVal(ACCOUNT_LAST_START),
        )

    def end_tracked(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            count=state["count"] - 1,
            ends_done=state["ends_done"] + 1,
            last=z3.IntVal(ACCOUNT_LAST_END_TRACKED),
        )

    def end_unknown(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(ACCOUNT_LAST_END_UNKNOWN))

    system.add_action("start_operation", start)
    system.add_action("end_operation", end_tracked, guard=lambda state, _params: state["count"] > 0)
    system.add_action("end_unknown_id", end_unknown)
    return system


def accounting_display(state: State) -> dict[str, Any]:
    return {
        "count": state["count"],
        "next_id": state["next_id"],
        "max": state["max_concurrent"],
        "starts_ok": state["starts_ok"],
        "ends_done": state["ends_done"],
        "ret": state["last_ret"],
    }


def _acc_count_bounds(state: State, _step: int) -> z3.BoolRef:
    return z3.And(
        state["count"] >= 0,
        state["count"] <= state["max_concurrent"],
    )


def _acc_count_accounting(state: State, _step: int) -> z3.BoolRef:
    return state["count"] == state["starts_ok"] - state["ends_done"]


def _acc_id_positive(state: State, _step: int) -> z3.BoolRef:
    return z3.And(
        state["next_id"] >= 1,
        z3.Implies(state["last"] == ACCOUNT_LAST_START, state["next_id"] >= 1),
    )


def _acc_refused_unchanged(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == ACCOUNT_LAST_START, state["last_ret"] == 0),
        z3.And(
            state["count"] == state["prev_count"],
            state["next_id"] == state["prev_next_id"],
            state["starts_ok"] == state["prev_starts_ok"],
            state["prev_count"] == state["max_concurrent"],
        ),
    )


def _acc_accepted(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == ACCOUNT_LAST_START, state["last_ret"] > 0),
        z3.And(
            state["count"] == state["prev_count"] + 1,
            state["last_ret"] == state["prev_next_id"],
            state["next_id"] == state["prev_next_id"] + 1,
            state["last_ret"] >= 1,
        ),
    )


def _acc_unknown_end_noop(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == ACCOUNT_LAST_END_UNKNOWN,
        z3.And(
            state["count"] == state["prev_count"],
            state["ends_done"] == state["prev_ends_done"],
        ),
    )


def _acc_unbalanced(state: State, _step: int) -> z3.BoolRef:
    # After equally many successful starts and tracked ends the count must be 0.
    return z3.And(state["starts_ok"] == state["ends_done"], state["count"] != 0)


# ---------------------------------------------------------------------------
# Parent deadline propagation into child contexts.
# ---------------------------------------------------------------------------


def parent_remaining(state: State) -> Any:
    return z3.If(
        state["parent_tracked"],
        clamped_zero(state["parent_deadline"] - state["now"]),
        z3.IntVal(0),
    )


def child_remaining(state: State) -> Any:
    return z3.If(
        state["child_tracked"],
        clamped_zero(state["child_deadline"] - state["now"]),
        z3.IntVal(0),
    )


def build_parent_child_system(variant: Literal["fixed", "pre_fix"] = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"timeout_parent_child[{variant}]",
        init={
            "now": z3.IntVal(0),
            "parent_tracked": z3.BoolVal(False),
            "parent_deadline": z3.IntVal(0),
            "child_tracked": z3.BoolVal(False),
            "child_deadline": z3.IntVal(0),
            "last": z3.IntVal(PROP_LAST_NONE),
            "last_timeout": z3.IntVal(0),
            "prev_parent_remaining": z3.IntVal(0),
            "prev_child_remaining": z3.IntVal(0),
            "prev_parent_tracked": z3.BoolVal(False),
            "prev_child_tracked": z3.BoolVal(False),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_parent_remaining": parent_remaining(state),
            "prev_child_remaining": child_remaining(state),
            "prev_parent_tracked": state["parent_tracked"],
            "prev_child_tracked": state["child_tracked"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def parent_start(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            parent_deadline=state["now"] + params["timeout"],
            parent_tracked=z3.BoolVal(True),
            last=z3.IntVal(PROP_LAST_PARENT_START),
            last_timeout=params["timeout"],
        )

    def child_start(state: State, params: dict[str, Any]) -> dict[str, Any]:
        timeout = params["timeout"]
        available = parent_remaining(state)
        if variant == "fixed":
            # timeout_context.cpp:16-22: min(parent_remaining, timeout), except that
            # a zero timeout means "all the parent has left".
            allowed = z3.If(timeout == 0, available, int_min(timeout, available))
        else:
            # Pre-fix body: the parent was consulted only for a zero timeout.
            allowed = z3.If(timeout == 0, available, timeout)
        return successor(
            state,
            child_deadline=state["now"] + allowed,
            child_tracked=z3.BoolVal(True),
            last=z3.IntVal(PROP_LAST_CHILD_START),
            last_timeout=timeout,
        )

    def tick(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, now=state["now"] + params["delta"], last=z3.IntVal(PROP_LAST_TICK))

    def end_parent(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, parent_tracked=z3.BoolVal(False), last=z3.IntVal(PROP_LAST_END_PARENT))

    def end_child(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, child_tracked=z3.BoolVal(False), last=z3.IntVal(PROP_LAST_END_CHILD))

    system.add_action(
        "parent_start",
        parent_start,
        # One parent slot per model: a new parent context may only be created
        # after the previous child is gone (in C++ the parent must outlive the
        # child context because the child stores a raw parent pointer).
        guard=lambda state, params: z3.And(
            state["parent_tracked"] == z3.BoolVal(False),
            state["child_tracked"] == z3.BoolVal(False),
            params["timeout"] >= 0,
        ),
        params=(("timeout", z3.IntSort()),),
    )
    system.add_action(
        "child_start",
        child_start,
        guard=lambda state, params: z3.And(
            state["child_tracked"] == z3.BoolVal(False),
            state["parent_tracked"],
            params["timeout"] >= 0,
        ),
        params=(("timeout", z3.IntSort()),),
    )
    system.add_action(
        "tick",
        tick,
        guard=lambda state, params: z3.And(
            z3.Or(state["parent_tracked"], state["child_tracked"]),
            params["delta"] >= 1,
        ),
        params=(("delta", z3.IntSort()),),
    )
    system.add_action("end_parent", end_parent, guard=lambda state, _params: state["parent_tracked"])
    system.add_action("end_child", end_child, guard=lambda state, _params: state["child_tracked"])
    return system


def propagation_display(state: State) -> dict[str, Any]:
    return {
        "now": state["now"],
        "parent_rem": parent_remaining(state),
        "parent_tracked": state["parent_tracked"],
        "child_rem": child_remaining(state),
        "child_tracked": state["child_tracked"],
    }


def _prop_child_within_parent(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["child_tracked"], state["parent_tracked"]),
        child_remaining(state) <= parent_remaining(state),
    )


def _prop_zero_timeout_inherits(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["last"] == PROP_LAST_CHILD_START, state["last_timeout"] == 0),
        child_remaining(state) == parent_remaining(state),
    )


def _prop_tick_non_increasing(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        state["last"] == PROP_LAST_TICK,
        z3.And(
            z3.Implies(state["prev_child_tracked"], child_remaining(state) <= state["prev_child_remaining"]),
            z3.Implies(state["prev_parent_tracked"], parent_remaining(state) <= state["prev_parent_remaining"]),
        ),
    )


def _prop_child_dead_when_parent_expired(state: State, _step: int) -> z3.BoolRef:
    return z3.Implies(
        z3.And(state["child_tracked"], state["parent_tracked"], parent_remaining(state) == 0),
        child_remaining(state) == 0,
    )


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def _remaining_value(path: Path, model: z3.ModelRef, index: int, which: Literal["parent", "child"]) -> int:
    state = path.states[index]
    expression = parent_remaining(state) if which == "parent" else child_remaining(state)
    return int(eval_expr(model, expression))


def checks() -> list[Check]:
    results: list[Check] = []
    op_path = symbolic_path(build_operation_system(), PROOF_DEPTH)
    acc_path = symbolic_path(build_accounting_system("fixed"), PROOF_DEPTH)
    acc_mutant_path = symbolic_path(build_accounting_system("refusal_increments"), PROOF_DEPTH)
    prop_path = symbolic_path(build_parent_child_system("fixed"), PROOF_DEPTH)
    prop_prefix_path = symbolic_path(build_parent_child_system("pre_fix"), PROOF_DEPTH)

    # --- One operation: remaining time, expiry, watchdog notification. ---
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="remaining time never increases as the clock advances",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_tick_non_increasing),
            detail="timeout.cpp:84-95 (deadline - now, clamped)",
        )
    )
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="expired is monotone while the operation stays tracked",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_expired_monotone),
            detail="timeout.cpp:97-104 (now > deadline, fixed deadline)",
        )
    )
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="an expired operation reports zero remaining",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_expired_has_zero_remaining),
            detail="timeout.cpp:91-94 clamp; timeout_context.hpp:76-83",
        )
    )
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="start (timeout >= 0) sets deadline and reports the requested timeout",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_start_exact),
            detail="timeout.cpp:31-42 (deadline = now + timeout)",
        )
    )
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="the watchdog reports an operation at most once",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_notification_count),
            detail="timeout.cpp:191-208 + timeout.hpp:196-206 (notified flag)",
        )
    )
    results.append(
        run_check(
            op_path,
            component=DESCRIPTION,
            name="the watchdog reports only expired operations",
            kind="proof",
            expected="unsat",
            query=negated_invariant(op_path, _op_notify_only_when_expired),
            detail="timeout.cpp:191-208 collects only now > deadline",
        )
    )

    # Boundary semantics: at now == deadline, remaining is 0 but is_expired is still false.
    boundary = concrete_path(
        build_operation_system(),
        [("start", {"timeout": 10}), ("tick", {"delta": 10})],
    )
    boundary_state = boundary.states[-1]
    results.append(
        run_check(
            boundary,
            component=DESCRIPTION,
            name="documented boundary: remaining 0 but not expired",
            kind="witness",
            expected="sat",
            query=z3.And(
                boundary_state["now"] == boundary_state["deadline"],
                operation_remaining(boundary_state) == 0,
                operation_expired(boundary_state) == z3.BoolVal(False),
            ),
            detail="timeout.cpp:91 uses >= for remaining, :103 uses > for expired",
            display=operation_display,
            evidence=lambda model: (
                f"now={_state_value(boundary, model, -1, 'now')}ms, "
                f"deadline={_state_value(boundary, model, -1, 'deadline')}ms, "
                f"remaining=0ms, expired=false"
            ),
        )
    )

    # Watchdog witness: expiry is reported once, not once per tick.
    notify_run = concrete_path(
        build_operation_system(),
        [("start", {"timeout": 10}), ("tick", {"delta": 11}), ("notify", {})],
    )
    results.append(
        run_check(
            notify_run,
            component=DESCRIPTION,
            name="a watchdog pass reports the expired operation once",
            kind="witness",
            expected="sat",
            query=z3.And(
                notify_run.states[-1]["notifications"] == 1,
                operation_expired(notify_run.states[-1]) == z3.BoolVal(True),
                notify_run.states[-1]["notified"] == z3.BoolVal(True),
            ),
            detail="timeout.cpp:181-209",
            display=operation_display,
            evidence=lambda model: (
                f"notifications={_state_value(notify_run, model, -1, 'notifications')}, "
                f"expired={eval_expr(model, operation_expired(notify_run.states[-1]))}"
            ),
        )
    )

    # --- Capacity accounting. ---
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="active count is non-negative and at most max_concurrent",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_count_bounds),
            detail="timeout.cpp:27-29 refuses at the cap; :79-82 erases",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="count equals accepted starts minus tracked ends",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_count_accounting),
            detail="timeout.cpp:24-45,79-82,152-155",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="next_id stays positive and is returned on acceptance",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_id_positive),
            detail="timeout.cpp:31,347 (next_id_ starts at 1, post-increment)",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="a refused start leaves count and id untouched",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_refused_unchanged),
            detail="timeout.cpp:27-29 returns 0 without inserting",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="an accepted start increments count and returns the old id",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_accepted),
            detail="timeout.cpp:31-44",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="ending an unknown id is a no-op",
            kind="proof",
            expected="unsat",
            query=negated_invariant(acc_path, _acc_unknown_end_noop),
            detail="timeout.cpp:79-82 erase of a missing key",
        )
    )
    results.append(
        run_check(
            acc_path,
            component=DESCRIPTION,
            name="balanced start/end pairs return the count to zero",
            kind="reachability",
            expected="unsat",
            query=reachable(acc_path, _acc_unbalanced),
            detail="active_count() is the map size (:152-155)",
        )
    )

    balanced_run = concrete_path(
        build_accounting_system("fixed"),
        [
            ("start_operation", {}),
            ("start_operation", {}),
            ("start_operation", {}),
            ("end_operation", {}),
            ("end_operation", {}),
            ("end_operation", {}),
        ],
        extra=(z3.Int("config_max_concurrent") == 10000,),
    )
    results.append(
        run_check(
            balanced_run,
            component=DESCRIPTION,
            name="three start/end pairs leave active_count() == 0",
            kind="witness",
            expected="sat",
            query=z3.And(
                balanced_run.states[-1]["count"] == 0,
                balanced_run.states[-1]["starts_ok"] == 3,
                balanced_run.states[-1]["ends_done"] == 3,
            ),
            detail="default max_concurrent_operations = 10000 (timeout.hpp:169)",
            display=accounting_display,
            evidence=lambda model: (
                f"count={_state_value(balanced_run, model, -1, 'count')}, "
                f"starts={_state_value(balanced_run, model, -1, 'starts_ok')}, "
                f"ends={_state_value(balanced_run, model, -1, 'ends_done')}"
            ),
        )
    )

    refused_run = concrete_path(
        build_accounting_system("fixed"),
        [
            ("start_operation", {}),
            ("start_operation", {}),
            ("end_operation", {}),
            ("end_unknown_id", {}),
        ],
        extra=(z3.Int("config_max_concurrent") == 1,),
    )
    results.append(
        run_check(
            refused_run,
            component=DESCRIPTION,
            name="refusal at the cap does not grow the active count",
            kind="witness",
            expected="sat",
            query=z3.And(
                refused_run.states[2]["last_ret"] == 0,
                refused_run.states[2]["count"] == 1,
                refused_run.states[-1]["count"] == 0,
                refused_run.states[-1]["starts_ok"] == 1,
                refused_run.states[-1]["ends_done"] == 1,
            ),
            detail="max_concurrent_operations == 1: one accepted, one refused, then end",
            display=accounting_display,
            evidence=lambda model: (
                f"refused_start_returned={_state_value(refused_run, model, 2, 'last_ret')}, "
                f"final_count={_state_value(refused_run, model, -1, 'count')}"
            ),
        )
    )

    # --- Parent deadline propagation. ---
    results.append(
        run_check(
            prop_path,
            component=DESCRIPTION,
            name="child remaining time never exceeds parent remaining time",
            kind="proof",
            expected="unsat",
            query=negated_invariant(prop_path, _prop_child_within_parent),
            detail="timeout_context.cpp:16-22 takes min(parent_remaining, timeout)",
        )
    )
    results.append(
        run_check(
            prop_path,
            component=DESCRIPTION,
            name="a zero child timeout inherits the parent's remaining time",
            kind="proof",
            expected="unsat",
            query=negated_invariant(prop_path, _prop_zero_timeout_inherits),
            detail="timeout_context.cpp:19",
        )
    )
    results.append(
        run_check(
            prop_path,
            component=DESCRIPTION,
            name="parent and child remaining times only decrease",
            kind="proof",
            expected="unsat",
            query=negated_invariant(prop_path, _prop_tick_non_increasing),
            detail="fixed deadlines, one shared clock",
        )
    )
    results.append(
        run_check(
            prop_path,
            component=DESCRIPTION,
            name="an expired parent forces the child to expire too",
            kind="proof",
            expected="unsat",
            query=negated_invariant(prop_path, _prop_child_dead_when_parent_expired),
            detail="timeout_context.hpp:35-37, effective deadline is the minimum",
        )
    )

    # Known historical defect: 5000 ms child outlived a 50 ms parent.
    pre_fix_run = concrete_path(
        build_parent_child_system("pre_fix"),
        [
            ("parent_start", {"timeout": 50}),
            ("child_start", {"timeout": 5000}),
            ("tick", {"delta": 1}),
            ("tick", {"delta": 50}),
        ],
    )
    results.append(
        run_check(
            pre_fix_run,
            component=DESCRIPTION,
            name="pre-fix: child(5000ms) outlives parent(50ms)",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                pre_fix_run.states[3]["child_deadline"] == 5000,
                pre_fix_run.states[3]["now"] == 1,
                pre_fix_run.states[-1]["now"] == 51,
            ),
            detail="timeout_context.cpp:7-11 documents 4999ms reported after the parent had 49ms",
            display=propagation_display,
            evidence=lambda model: (
                f"t=1ms: child={_remaining_value(pre_fix_run, model, 3, 'child')}ms vs "
                f"parent={_remaining_value(pre_fix_run, model, 3, 'parent')}ms; "
                f"t=51ms: child={_remaining_value(pre_fix_run, model, -1, 'child')}ms vs "
                f"parent={_remaining_value(pre_fix_run, model, -1, 'parent')}ms"
            ),
        )
    )
    fixed_run = concrete_path(
        build_parent_child_system("fixed"),
        [
            ("parent_start", {"timeout": 50}),
            ("child_start", {"timeout": 5000}),
            ("tick", {"delta": 1}),
            ("tick", {"delta": 50}),
        ],
    )
    results.append(
        run_check(
            fixed_run,
            component=DESCRIPTION,
            name="fixed replay: child is capped at the parent's 50ms",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                fixed_run.states[2]["child_deadline"] == 50,
                fixed_run.states[3]["now"] == 1,
                fixed_run.states[-1]["now"] == 51,
            ),
            detail="timeout_context.cpp:16-23",
            display=propagation_display,
            evidence=lambda model: (
                f"child_deadline={_state_value(fixed_run, model, 2, 'child_deadline')}ms; "
                f"t=1ms: child={_remaining_value(fixed_run, model, 3, 'child')}ms vs "
                f"parent={_remaining_value(fixed_run, model, 3, 'parent')}ms; "
                f"t=51ms: both={_remaining_value(fixed_run, model, -1, 'child')}ms"
            ),
        )
    )
    inherit_run = concrete_path(
        build_parent_child_system("fixed"),
        [
            ("parent_start", {"timeout": 50}),
            ("tick", {"delta": 1}),
            ("child_start", {"timeout": 0}),
        ],
    )
    results.append(
        run_check(
            inherit_run,
            component=DESCRIPTION,
            name="fixed: zero-timeout child inherits 49ms from a 50ms parent",
            kind="witness",
            expected="sat",
            query=z3.And(
                inherit_run.states[-1]["child_deadline"] == 50,
                inherit_run.states[-1]["now"] == 1,
            ),
            detail="timeout_context.cpp:17-21",
            display=propagation_display,
            evidence=lambda model: (
                f"child={_remaining_value(inherit_run, model, -1, 'child')}ms, "
                f"parent={_remaining_value(inherit_run, model, -1, 'parent')}ms"
            ),
        )
    )

    # --- Mutants: the harness must report SAT on deliberately broken models. ---
    results.append(
        run_check(
            acc_mutant_path,
            component=DESCRIPTION,
            name="sanity: refusal-incrementing model breaks the count bound",
            kind="sanity",
            expected="sat",
            query=negated_invariant(acc_mutant_path, _acc_count_bounds),
            detail="mutant increments the count even when start_operation() refused",
            display=accounting_display,
        )
    )
    results.append(
        run_check(
            prop_prefix_path,
            component=DESCRIPTION,
            name="sanity: pre-fix model breaks parent propagation",
            kind="sanity",
            expected="sat",
            query=negated_invariant(prop_prefix_path, _prop_child_within_parent),
            detail="the propagation proof must reject the pre-fix constructor",
            display=propagation_display,
            evidence=lambda model: _prop_violation_evidence(prop_prefix_path, model),
        )
    )
    return results


def _prop_violation_evidence(path: Path, model: z3.ModelRef) -> str:
    step = first_violation(path, model, _prop_child_within_parent)
    return (
        f"first violation at step {step}: child={_remaining_value(path, model, step, 'child')}ms, "
        f"parent={_remaining_value(path, model, step, 'parent')}ms, "
        f"child_timeout={_state_value(path, model, step, 'last_timeout')}ms"
    )
