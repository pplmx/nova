"""Bounded models of ``cuda::observability::TimelineExporter`` begin/end state.

Source of truth (line numbers from the tree at verification time, HEAD 3a3186e):

* ``include/cuda/observability/timeline.h:47-70`` -- ``TimelineEvent`` /
  ``ChromeTraceEvent`` with ``ph`` and ``dur``.
* ``include/cuda/observability/timeline.h:80-140`` -- exporter state:
  ``events_``, ``event_stack_``, ``pid_``, ``clear()`` resetting the process id.
* ``src/observability/timeline.cpp:27-39`` -- ``begin_event`` appends a ``B``
  record and pushes its index.
* ``src/observability/timeline.cpp:41-63`` -- ``end_event`` pops the last index,
  sets ``dur`` and converts that same record to ``X``.  Commit ``185ce21``
  documents the old body, which wrote ``ph = 'E'`` over the begin record.
* ``src/observability/timeline.cpp:65-77`` -- ``record_event`` appends a
  complete ``X`` record.
* ``src/observability/timeline.cpp:79-121`` -- export writes every record in
  insertion order and always writes ``dur`` (commit ``4b75ac7`` fixed the old
  ``dur > 0`` guard).
* ``include/cuda/observability/timeline.h:93-101`` -- ``clear()`` restores the
  process id to ``getpid()`` (commit ``4ee4dd6`` documented the leaked
  override).

Abstraction: the vector is represented by counts of the three record kinds
(B, X, E); the stack is represented by ``open`` (its size).  Begin appends B,
record appends X, end converts the top B to X (or to E in the historical
variant) and pops it; an end with an empty stack is the code's early return.
Export is a snapshot of the count and of whether every record's duration field
would be written (the old exporter omitted it for zero durations).
"""

from __future__ import annotations

from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    concrete_path,
    eval_expr,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "observability/Timeline"
PROOF_DEPTH = 6

LAST_NONE = 0
LAST_BEGIN = 1
LAST_END = 2
LAST_RECORD = 3
LAST_EXPORT = 4
LAST_CLEAR = 5
LAST_SET_PID = 6

Variant = Literal["fixed", "old_end", "old_export", "old_clear"]


def build_system(variant: Variant = "fixed", *, old_clear: bool = False) -> TransitionSystem:
    pid = z3.Int("timeline_real_pid")
    system = TransitionSystem(
        name=f"timeline[{variant}]",
        init={
            "events": z3.IntVal(0),
            "open": z3.IntVal(0),
            "b_ph": z3.IntVal(0),
            "x_ph": z3.IntVal(0),
            "e_ph": z3.IntVal(0),
            "zero_dur": z3.IntVal(0),
            "exported": z3.IntVal(0),
            "export_dur_ok": z3.BoolVal(True),
            "pid_current": pid,
            "pid_real": pid,
            "last": z3.IntVal(LAST_NONE),
            "prev_events": z3.IntVal(0),
            "prev_open": z3.IntVal(0),
            "prev_b": z3.IntVal(0),
            "prev_x": z3.IntVal(0),
            "prev_e": z3.IntVal(0),
        },
        assumptions=(pid > 0,),
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_events": state["events"],
            "prev_open": state["open"],
            "prev_b": state["b_ph"],
            "prev_x": state["x_ph"],
            "prev_e": state["e_ph"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def begin(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            events=state["events"] + 1,
            open=state["open"] + 1,
            b_ph=state["b_ph"] + 1,
            last=z3.IntVal(LAST_BEGIN),
        )

    def end(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        has_open = state["open"] > 0
        becomes_x = variant != "old_end"
        return successor(
            state,
            open=z3.If(has_open, state["open"] - 1, state["open"]),
            b_ph=z3.If(has_open, state["b_ph"] - 1, state["b_ph"]),
            x_ph=z3.If(z3.And(has_open, becomes_x), state["x_ph"] + 1, state["x_ph"]),
            e_ph=z3.If(z3.And(has_open, z3.Not(becomes_x)), state["e_ph"] + 1, state["e_ph"]),
            last=z3.IntVal(LAST_END),
        )

    def record(state: State, params: dict[str, Any]) -> dict[str, Any]:
        duration = params["duration"]
        return successor(
            state,
            events=state["events"] + 1,
            x_ph=state["x_ph"] + 1,
            zero_dur=z3.If(duration == 0, state["zero_dur"] + 1, state["zero_dur"]),
            last=z3.IntVal(LAST_RECORD),
        )

    def export(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        dur_ok = z3.BoolVal(True) if variant != "old_export" else state["zero_dur"] == 0
        return successor(
            state,
            exported=state["events"],
            export_dur_ok=dur_ok,
            last=z3.IntVal(LAST_EXPORT),
        )

    def clear(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        reset_pid = not (variant == "old_clear" or old_clear)
        return successor(
            state,
            events=z3.IntVal(0),
            open=z3.IntVal(0),
            b_ph=z3.IntVal(0),
            x_ph=z3.IntVal(0),
            e_ph=z3.IntVal(0),
            zero_dur=z3.IntVal(0),
            exported=z3.IntVal(0),
            pid_current=z3.If(reset_pid, state["pid_real"], state["pid_current"]),
            last=z3.IntVal(LAST_CLEAR),
        )

    def set_pid(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, pid_current=params["pid"], last=z3.IntVal(LAST_SET_PID))

    system.add_action("begin_event", begin)
    system.add_action("end_event", end)
    system.add_action(
        "record_event",
        record,
        params=(("duration", z3.IntSort()),),
        guard=lambda _state, params: params["duration"] >= 0,
    )
    system.add_action("export", export)
    system.add_action("clear", clear)
    system.add_action(
        "set_process_id",
        set_pid,
        params=(("pid", z3.IntSort()),),
        guard=lambda _state, params: params["pid"] >= 0,
    )
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "events": state["events"],
        "open": state["open"],
        "B": state["b_ph"],
        "X": state["x_ph"],
        "E": state["e_ph"],
        "exported": state["exported"],
        "dur_ok": state["export_dur_ok"],
        "pid": state["pid_current"],
    }


def _inv_accounting(state: State, _step: int) -> Any:
    return z3.And(
        state["events"] >= 0,
        state["open"] >= 0,
        state["b_ph"] >= 0,
        state["x_ph"] >= 0,
        state["e_ph"] >= 0,
        state["open"] == state["b_ph"],
        state["events"] == state["b_ph"] + state["x_ph"] + state["e_ph"],
    )


def _inv_fixed_complete_events(state: State, _step: int) -> Any:
    return state["e_ph"] == 0


def _inv_end_step(state: State, _step: int) -> Any:
    had_open = state["prev_open"] > 0
    return z3.Implies(
        state["last"] == LAST_END,
        z3.And(
            state["events"] == state["prev_events"],
            z3.If(
                had_open,
                z3.And(
                    state["open"] == state["prev_open"] - 1,
                    state["b_ph"] == state["prev_b"] - 1,
                    state["x_ph"] == state["prev_x"] + 1,
                ),
                z3.And(
                    state["open"] == state["prev_open"],
                    state["b_ph"] == state["prev_b"],
                    state["x_ph"] == state["prev_x"],
                ),
            ),
        ),
    )


def _inv_export_snapshot(state: State, _step: int) -> Any:
    return z3.And(
        state["exported"] <= state["events"],
        z3.Implies(
            state["last"] == LAST_EXPORT,
            z3.And(
                state["exported"] == state["events"],
                state["export_dur_ok"],
            ),
        ),
    )


def _inv_clear_resets(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_CLEAR,
        z3.And(
            state["events"] == 0,
            state["open"] == 0,
            state["b_ph"] == 0,
            state["x_ph"] == 0,
            state["e_ph"] == 0,
            state["pid_current"] == state["pid_real"],
        ),
    )


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_system("fixed"), PROOF_DEPTH)
    old_clear_path = symbolic_path(build_system("old_clear"), PROOF_DEPTH)

    for name, invariant, detail in [
        ("record kinds and the open stack agree", _inv_accounting, "timeline.cpp:27-77"),
        ("fixed exporter emits no E records", _inv_fixed_complete_events, "timeline.cpp:53-61"),
        ("end_event closes exactly the top open record", _inv_end_step, "timeline.cpp:41-63"),
        ("export is a complete snapshot and keeps zero durations", _inv_export_snapshot, "timeline.cpp:79-121"),
        ("clear resets the stack and the process id", _inv_clear_resets, "timeline.h:93-101"),
    ]:
        results.append(
            run_check(
                fixed_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(fixed_path, invariant),
                detail=detail,
                display=display,
            )
        )

    # Witness: two nested pairs become two complete X records.
    nested = concrete_path(
        build_system("fixed"),
        [("begin_event", {}), ("begin_event", {}), ("end_event", {}), ("end_event", {})],
    )
    results.append(
        run_check(
            nested,
            component=DESCRIPTION,
            name="nested begin/end pairs become complete records",
            kind="witness",
            expected="sat",
            query=z3.And(
                nested.states[-1]["events"] == 2,
                nested.states[-1]["open"] == 0,
                nested.states[-1]["x_ph"] == 2,
                nested.states[-1]["e_ph"] == 0,
            ),
            detail="timeline.cpp:41-63",
            display=display,
            evidence=lambda model: (
                f"events={_state_value(nested, model, -1, 'events')}, "
                f"open={_state_value(nested, model, -1, 'open')}, "
                f"X={_state_value(nested, model, -1, 'x_ph')}"
            ),
        )
    )

    # Historical 185ce21: end overwrote the begin record with E.
    old_end_run = concrete_path(
        build_system("old_end"),
        [("begin_event", {}), ("begin_event", {}), ("end_event", {}), ("end_event", {})],
    )
    results.append(
        run_check(
            old_end_run,
            component=DESCRIPTION,
            name="historical 185ce21: every record is an unpaired E",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_end_run.states[-1]["events"] == 2,
                old_end_run.states[-1]["e_ph"] == 2,
                old_end_run.states[-1]["x_ph"] == 0,
                old_end_run.states[-1]["b_ph"] == 0,
            ),
            detail="timeline.cpp:41-63 before commit 185ce21 wrote ph='E' over B",
            display=display,
            evidence=lambda model: (
                f"events={_state_value(old_end_run, model, -1, 'events')}, "
                f"B={_state_value(old_end_run, model, -1, 'b_ph')}, "
                f"E={_state_value(old_end_run, model, -1, 'e_ph')}, "
                f"X={_state_value(old_end_run, model, -1, 'x_ph')}"
            ),
        )
    )

    # Historical 4b75ac7: zero-duration export omitted "dur".
    zero_run = concrete_path(
        build_system("old_export"),
        [("record_event", {"duration": 0}), ("export", {})],
    )
    results.append(
        run_check(
            zero_run,
            component=DESCRIPTION,
            name="historical 4b75ac7: zero-duration export omits dur",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                zero_run.states[-1]["zero_dur"] == 1,
                zero_run.states[-1]["export_dur_ok"] == z3.BoolVal(False),
            ),
            detail="timeline.cpp:79-121 before commit 4b75ac7 guarded dur with dur > 0",
            display=display,
            evidence=lambda model: (
                f"zero_dur={_state_value(zero_run, model, -1, 'zero_dur')}, "
                f"export_dur_ok={_state_value(zero_run, model, -1, 'export_dur_ok')}"
            ),
        )
    )

    # Repeated end at the bottom of the stack is a no-op.
    repeated = concrete_path(
        build_system("fixed"),
        [("begin_event", {}), ("end_event", {}), ("end_event", {})],
    )
    results.append(
        run_check(
            repeated,
            component=DESCRIPTION,
            name="repeated end with an empty stack is a no-op",
            kind="witness",
            expected="sat",
            query=z3.And(
                repeated.states[-1]["events"] == 1,
                repeated.states[-1]["open"] == 0,
                repeated.states[-1]["x_ph"] == 1,
            ),
            detail="timeline.cpp:41-44 early return when event_stack_ is empty",
            display=display,
            evidence=lambda model: (
                f"events={_state_value(repeated, model, -1, 'events')}, X={_state_value(repeated, model, -1, 'x_ph')}"
            ),
        )
    )

    # Clear restores the process id; the old exporter kept the override.
    clear_run = concrete_path(
        build_system("fixed"),
        [("set_process_id", {"pid": 7}), ("begin_event", {}), ("clear", {})],
    )
    results.append(
        run_check(
            clear_run,
            component=DESCRIPTION,
            name="clear restores the real process id",
            kind="witness",
            expected="sat",
            query=z3.And(
                clear_run.states[-1]["events"] == 0,
                clear_run.states[-1]["pid_current"] == clear_run.states[-1]["pid_real"],
            ),
            detail="timeline.h:93-101",
            display=display,
            evidence=lambda model: (
                f"pid={_state_value(clear_run, model, -1, 'pid_current')}, "
                f"events={_state_value(clear_run, model, -1, 'events')}"
            ),
        )
    )
    old_clear_run = concrete_path(
        build_system("old_clear"),
        [("set_process_id", {"pid": 7}), ("clear", {})],
    )
    results.append(
        run_check(
            old_clear_run,
            component=DESCRIPTION,
            name="sanity: old clear keeps the overridden pid",
            kind="sanity",
            expected="sat",
            query=z3.And(
                old_clear_run.states[-1]["pid_current"] == 7,
                old_clear_run.states[-1]["pid_real"] != 7,
            ),
            detail="commit 4ee4dd6: clear() must reset pid_ to getpid()",
            display=display,
        )
    )
    # The fixed clear proof must reject the old behaviour.
    results.append(
        run_check(
            old_clear_path,
            component=DESCRIPTION,
            name="sanity: old clear violates the reset invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_clear_path, _inv_clear_resets),
            detail="same clear-reset proof run against the old clear()",
            display=display,
        )
    )
    return results
