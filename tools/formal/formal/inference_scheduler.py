"""Bounded models of the inference Scheduler sequence/batch state machine.

Source of truth (line numbers from the tree at verification time, HEAD 397d5ea):

* ``include/cuda/inference/scheduler.h:15`` -- ``SequenceState`` enum
  (``Waiting``, ``Running``, ``Finished``, ``Evicted``).
* ``include/cuda/inference/scheduler.h:50-79`` -- ``SequenceManager``:
  ``states_``, ``sequence_lengths_``, ``num_active_``, ``num_finished_``.
* ``include/cuda/inference/scheduler.h:122-169`` -- add/update/complete/remove:
  add increments active; complete only Running -> Finished; remove decrements
  the counter matching the state and erases the entry.
* ``include/cuda/inference/scheduler.h:246-251`` -- ``add_request`` creates the
  sequence, the BlockManager entry and queues it in ``pending_requests_``.
* ``include/cuda/inference/scheduler.h:253-260, 315-321`` -- ``get_batch`` /
  ``step`` dispatch to continuous or static recomposition.
* ``include/cuda/inference/scheduler.h:262-300`` -- ``on_token_generated``:
  reads the BlockManager's ``num_tokens``, appends one token, updates the
  SequenceManager length from the BlockManager, and completes at ``max_tokens``.
  Commit ``30dac2e`` documents the pre-fix body, which recomputed
  ``current + 1`` every call and could never finish a sequence.
* ``include/cuda/inference/scheduler.h:302-313`` -- completion removes the id
  from ``active_batch_`` and, for continuous batching, recomposes.
* ``include/cuda/inference/scheduler.h:331-386`` -- prune/compose: continuous
  fills every free slot; static only composes a cohort when the batch is empty.
  Commit ``7f300e6`` documents the old static branch that did nothing, so
  requests stayed pending forever.
* ``include/cuda/inference/scheduler.h:388-390`` -- ``should_preempt`` is
  ``active_batch_.size() >= max_batch_size``.

Abstraction: three sequence ids, a maximum batch of 2, and ``SequenceState``
collapsed to ``None`` / ``Running`` / ``Finished`` (``Waiting`` is never stored
by ``states_``; ``Evicted`` is only the answer for an unseen id).  A real
``get_sequence``/BlockManager check is modelled by the separate token system.
The pending queue is a set, so which admissible ids a batch takes is
nondeterministic instead of FIFO; the safety invariants are independent of the
order.  The compose action fills a slot only from a Running pending id and
respects the capacity/slot count; the static mode refuses to touch a non-empty
batch exactly like the code.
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
    concrete_path,
    eval_expr,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESCRIPTION = "inference/Scheduler"
SEQ_SLOTS = 3
MAX_BATCH = 2
PROOF_DEPTH = 6

ST_NONE = 0
ST_RUNNING = 1
ST_FINISHED = 2
ST_EVICTED = 3  # never stored; get_state() returns it for an unknown id

LAST_NONE = 0
LAST_ADD = 1
LAST_COMPLETE = 2
LAST_FREE = 3
LAST_COMPOSE = 4
LAST_OLD_STATIC_NOOP = 5

TOKEN_NONE = 0
TOKEN_START = 1
TOKEN_APPEND = 2
TOKEN_COMPLETE = 3
TOKEN_OLD_APPEND = 4

BatchVariant = Literal["continuous", "static", "old_static"]
TokenVariant = Literal["fixed", "old"]


def state_at(state: State, field: str, index: Any) -> Any:
    return z3.If(
        index == 0,
        state[f"{field}0"],
        z3.If(index == 1, state[f"{field}1"], state[f"{field}2"]),
    )


def running_at(state: State, index: Any) -> Any:
    return z3.If(
        index == 0,
        state["state0"] == ST_RUNNING,
        z3.If(index == 1, state["state1"] == ST_RUNNING, state["state2"] == ST_RUNNING),
    )


def batch_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"batch{slot}"], z3.IntVal(1), z3.IntVal(0)) for slot in range(SEQ_SLOTS)])


def pending_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"pending{slot}"], z3.IntVal(1), z3.IntVal(0)) for slot in range(SEQ_SLOTS)])


def running_count(state: State) -> Any:
    return z3.Sum([z3.If(state[f"state{slot}"] == ST_RUNNING, z3.IntVal(1), z3.IntVal(0)) for slot in range(SEQ_SLOTS)])


def finished_count(state: State) -> Any:
    return z3.Sum(
        [z3.If(state[f"state{slot}"] == ST_FINISHED, z3.IntVal(1), z3.IntVal(0)) for slot in range(SEQ_SLOTS)]
    )


def _batch_successor(system: TransitionSystem, state: State, **updates: Any) -> dict[str, Any]:
    ghosts = {
        "prev_next_id": state["next_id"],
        "prev_batch_count": batch_count(state),
        "prev_pending_count": pending_count(state),
    }
    return system.updated(state, **{**ghosts, **updates})


def build_batch_system(variant: BatchVariant = "continuous") -> TransitionSystem:
    system = TransitionSystem(
        name=f"scheduler_batches[{variant}]",
        init={
            "exists0": z3.BoolVal(False),
            "exists1": z3.BoolVal(False),
            "exists2": z3.BoolVal(False),
            "state0": z3.IntVal(ST_NONE),
            "state1": z3.IntVal(ST_NONE),
            "state2": z3.IntVal(ST_NONE),
            "batch0": z3.BoolVal(False),
            "batch1": z3.BoolVal(False),
            "batch2": z3.BoolVal(False),
            "pending0": z3.BoolVal(False),
            "pending1": z3.BoolVal(False),
            "pending2": z3.BoolVal(False),
            "num_active": z3.IntVal(0),
            "num_finished": z3.IntVal(0),
            "next_id": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
            "last_id": z3.IntVal(-1),
            "prev_next_id": z3.IntVal(0),
            "prev_batch_count": z3.IntVal(0),
            "prev_pending_count": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        return _batch_successor(system, state, **updates)

    def add_request(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        seq = state["next_id"]
        updates: dict[str, Any] = {"next_id": seq + 1, "last": z3.IntVal(LAST_ADD), "last_id": seq}
        for slot in range(SEQ_SLOTS):
            selected = seq == slot
            updates[f"exists{slot}"] = z3.If(selected, z3.BoolVal(True), state[f"exists{slot}"])
            updates[f"state{slot}"] = z3.If(selected, z3.IntVal(ST_RUNNING), state[f"state{slot}"])
            updates[f"pending{slot}"] = z3.If(selected, z3.BoolVal(True), state[f"pending{slot}"])
        updates["num_active"] = state["num_active"] + 1
        return successor(state, **updates)

    def complete(seq: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            return successor(
                state,
                **{
                    f"state{seq}": z3.IntVal(ST_FINISHED),
                    f"batch{seq}": z3.BoolVal(False),
                    f"pending{seq}": z3.BoolVal(False),
                    "num_active": state["num_active"] - 1,
                    "num_finished": state["num_finished"] + 1,
                    "last": z3.IntVal(LAST_COMPLETE),
                    "last_id": z3.IntVal(seq),
                },
            )

        return action

    def free(seq: int) -> Callable[[State, dict[str, Any]], dict[str, Any]]:
        def action(state: State, _params: dict[str, Any]) -> dict[str, Any]:
            was_running = state[f"state{seq}"] == ST_RUNNING
            was_finished = state[f"state{seq}"] == ST_FINISHED
            return successor(
                state,
                **{
                    f"exists{seq}": z3.BoolVal(False),
                    f"state{seq}": z3.IntVal(ST_NONE),
                    f"batch{seq}": z3.BoolVal(False),
                    f"pending{seq}": z3.BoolVal(False),
                    "num_active": state["num_active"] - z3.If(was_running, z3.IntVal(1), z3.IntVal(0)),
                    "num_finished": state["num_finished"] - z3.If(was_finished, z3.IntVal(1), z3.IntVal(0)),
                    "last": z3.IntVal(LAST_FREE),
                    "last_id": z3.IntVal(seq),
                },
            )

        return action

    def compose_fixed(state: State, params: dict[str, Any]) -> dict[str, Any]:
        takes = [params[f"take{slot}"] for slot in range(SEQ_SLOTS)]
        updates: dict[str, Any] = {"last": z3.IntVal(LAST_COMPOSE), "last_id": z3.IntVal(-1)}
        for slot in range(SEQ_SLOTS):
            updates[f"batch{slot}"] = z3.If(takes[slot], z3.BoolVal(True), state[f"batch{slot}"])
            updates[f"pending{slot}"] = z3.If(takes[slot], z3.BoolVal(False), state[f"pending{slot}"])
        return successor(state, **updates)

    def compose_old_static(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_OLD_STATIC_NOOP), last_id=z3.IntVal(-1))

    def compose_guard(state: State, params: dict[str, Any]) -> Any:
        takes = [params[f"take{slot}"] for slot in range(SEQ_SLOTS)]
        count_take = z3.Sum([z3.If(take, z3.IntVal(1), z3.IntVal(0)) for take in takes])
        if variant == "static":
            available = z3.IntVal(MAX_BATCH)
            cohort_free = batch_count(state) == 0
        else:
            available = z3.IntVal(MAX_BATCH) - batch_count(state)
            cohort_free = z3.BoolVal(True)
        each_admissible = z3.And(
            *[
                z3.Implies(
                    takes[slot],
                    z3.And(state[f"pending{slot}"], state[f"state{slot}"] == ST_RUNNING),
                )
                for slot in range(SEQ_SLOTS)
            ]
        )
        all_running_taken = z3.And(
            *[
                z3.Implies(
                    z3.And(state[f"pending{slot}"], state[f"state{slot}"] == ST_RUNNING),
                    takes[slot],
                )
                for slot in range(SEQ_SLOTS)
            ]
        )
        return z3.And(
            cohort_free,
            each_admissible,
            count_take <= available,
            z3.Or(count_take == available, all_running_taken),
        )

    system.add_action(
        "add_request",
        add_request,
        guard=lambda state, _params: z3.And(state["next_id"] >= 0, state["next_id"] < SEQ_SLOTS),
    )
    for seq in range(SEQ_SLOTS):
        system.add_action(
            f"complete{seq}",
            complete(seq),
            guard=lambda state, _params, seq=seq: z3.And(
                state[f"exists{seq}"],
                state[f"state{seq}"] == ST_RUNNING,
            ),
        )
        system.add_action(
            f"free{seq}",
            free(seq),
            guard=lambda state, _params, seq=seq: state[f"exists{seq}"],
        )
    if variant == "old_static":
        system.add_action("compose", compose_old_static)
    else:
        system.add_action(
            "compose",
            compose_fixed,
            guard=compose_guard,
            params=tuple((f"take{slot}", z3.BoolSort()) for slot in range(SEQ_SLOTS)),
        )
    return system


def batch_display(state: State) -> dict[str, Any]:
    return {
        "active": state["num_active"],
        "finished": state["num_finished"],
        "batch": batch_count(state),
        "pending": pending_count(state),
        "next": state["next_id"],
        "states": z3.If(state["state0"] == ST_RUNNING, z3.IntVal(1), z3.IntVal(0))
        + z3.If(state["state1"] == ST_RUNNING, z3.IntVal(2), z3.IntVal(0))
        + z3.If(state["state2"] == ST_RUNNING, z3.IntVal(4), z3.IntVal(0)),
    }


def _inv_counters(state: State, _step: int) -> Any:
    return z3.And(
        state["num_active"] >= 0,
        state["num_finished"] >= 0,
        state["num_active"] == running_count(state),
        state["num_finished"] == finished_count(state),
        state["num_active"] + state["num_finished"] <= SEQ_SLOTS,
    )


def _inv_states(state: State, _step: int) -> Any:
    clauses = []
    for slot in range(SEQ_SLOTS):
        state_value = state[f"state{slot}"]
        exists = state[f"exists{slot}"]
        clauses.append(
            z3.And(
                state_value >= ST_NONE,
                state_value <= ST_FINISHED,
                z3.Implies(
                    z3.Not(exists),
                    z3.And(state_value == ST_NONE, z3.Not(state[f"batch{slot}"]), z3.Not(state[f"pending{slot}"])),
                ),
                z3.Implies(exists, state_value != ST_NONE),
                z3.Implies(state[f"batch{slot}"], state_value == ST_RUNNING),
                z3.Implies(state[f"pending{slot}"], state_value == ST_RUNNING),
                z3.Implies(
                    state_value == ST_FINISHED, z3.And(z3.Not(state[f"batch{slot}"]), z3.Not(state[f"pending{slot}"]))
                ),
            )
        )
    return z3.And(*clauses)


def _inv_sets(state: State, _step: int) -> Any:
    clauses = []
    for slot in range(SEQ_SLOTS):
        clauses.append(z3.Not(z3.And(state[f"batch{slot}"], state[f"pending{slot}"])))
        clauses.append(z3.Implies(state[f"exists{slot}"], state["next_id"] > slot))
    return z3.And(*clauses)


def _inv_capacity(state: State, _step: int) -> Any:
    return z3.And(
        batch_count(state) <= MAX_BATCH,
        batch_count(state) >= 0,
    )


def _inv_complete_effect(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_COMPLETE,
        z3.And(
            state_at(state, "state", state["last_id"]) == ST_FINISHED,
            z3.Not(state_at(state, "batch", state["last_id"])),
        ),
    )


def _inv_free_effect(state: State, _step: int) -> Any:
    seq = state["last_id"]
    return z3.Implies(
        state["last"] == LAST_FREE,
        z3.And(
            state_at(state, "exists", seq) == z3.BoolVal(False),
            state_at(state, "state", seq) == ST_NONE,
            z3.Not(state_at(state, "batch", seq)),
            z3.Not(state_at(state, "pending", seq)),
        ),
    )


def _inv_static_no_admit_nonempty_batch(state: State, _step: int) -> Any:
    # Static batching may only grow a batch from empty; a compose with a
    # non-empty cohort is a no-op in the code, so the model's action is
    # disabled. This checks the reachable-state consequence.
    return z3.Implies(
        state["last"] == LAST_COMPOSE,
        z3.Or(state["prev_batch_count"] == 0, batch_count(state) == state["prev_batch_count"]),
    )


def _batch_checks() -> list[Check]:
    results: list[Check] = []
    continuous_path = symbolic_path(build_batch_system("continuous"), PROOF_DEPTH)
    static_path = symbolic_path(build_batch_system("static"), PROOF_DEPTH)
    old_static_path = symbolic_path(build_batch_system("old_static"), PROOF_DEPTH)

    for path, label in ((continuous_path, "continuous"), (static_path, "static")):
        for name, invariant, detail in [
            ("sequence counters equal the state sets", _inv_counters, "scheduler.h:122-169,217-225"),
            ("no sequence state skips or is referenced after free", _inv_states, "scheduler.h:15,143-169"),
            ("batch and pending sets are disjoint and bounded", _inv_sets, "scheduler.h:348-386"),
            ("active batch never exceeds max_batch_size", _inv_capacity, "scheduler.h:351-362,388-390"),
            ("completion moves the id out of the batch", _inv_complete_effect, "scheduler.h:302-313"),
            ("free removes every scheduler reference", _inv_free_effect, "scheduler.h:154-169"),
        ]:
            results.append(
                run_check(
                    path,
                    component=DESCRIPTION,
                    name=f"{label}: {name}",
                    kind="proof",
                    expected="unsat",
                    query=negated_invariant(path, invariant),
                    detail=detail,
                    display=batch_display,
                )
            )
    results.append(
        run_check(
            static_path,
            component=DESCRIPTION,
            name="static: compose does not grow a non-empty cohort",
            kind="proof",
            expected="unsat",
            query=negated_invariant(static_path, _inv_static_no_admit_nonempty_batch),
            detail="scheduler.h:372-383",
            display=batch_display,
        )
    )

    # Static historical bug: the old branch did nothing, so pending never drained.
    old_static_run = concrete_path(
        build_batch_system("old_static"),
        [("add_request", {}), ("add_request", {}), ("compose", {})],
    )
    results.append(
        run_check(
            old_static_run,
            component=DESCRIPTION,
            name="historical static bug: batch stays empty and pending grows",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_static_run.states[-1]["batch0"] == z3.BoolVal(False),
                old_static_run.states[-1]["batch1"] == z3.BoolVal(False),
                old_static_run.states[-1]["pending0"] == z3.BoolVal(True),
                old_static_run.states[-1]["pending1"] == z3.BoolVal(True),
                old_static_run.states[-1]["last"] == LAST_OLD_STATIC_NOOP,
            ),
            detail="commit 7f300e6: enable_continuous_batching=false left every request pending",
            display=batch_display,
            evidence=lambda model: (
                f"batch={eval_expr(model, batch_count(old_static_run.states[-1]))}, "
                f"pending={eval_expr(model, pending_count(old_static_run.states[-1]))}"
            ),
        )
    )
    fixed_static_run = concrete_path(
        build_batch_system("static"),
        [
            ("add_request", {}),
            ("add_request", {}),
            (
                "compose",
                {"take0": True, "take1": True, "take2": False},
            ),
        ],
    )
    results.append(
        run_check(
            fixed_static_run,
            component=DESCRIPTION,
            name="fixed static batching admits its first cohort",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_static_run.states[-1]["batch0"] == z3.BoolVal(True),
                fixed_static_run.states[-1]["batch1"] == z3.BoolVal(True),
                fixed_static_run.states[-1]["pending0"] == z3.BoolVal(False),
                fixed_static_run.states[-1]["pending1"] == z3.BoolVal(False),
            ),
            detail="scheduler.h:365-386",
            display=batch_display,
            evidence=lambda model: (
                f"batch={eval_expr(model, batch_count(fixed_static_run.states[-1]))}, "
                f"pending={eval_expr(model, pending_count(fixed_static_run.states[-1]))}"
            ),
        )
    )

    # Continuous mode refills a freed slot from pending.
    continuous_run = concrete_path(
        build_batch_system("continuous"),
        [
            ("add_request", {}),
            ("add_request", {}),
            ("add_request", {}),
            ("compose", {"take0": True, "take1": True, "take2": False}),
            ("complete0", {}),
            ("compose", {"take0": False, "take1": False, "take2": True}),
        ],
    )
    results.append(
        run_check(
            continuous_run,
            component=DESCRIPTION,
            name="continuous batching refills a completed slot",
            kind="witness",
            expected="sat",
            query=z3.And(
                continuous_run.states[-1]["batch2"] == z3.BoolVal(True),
                continuous_run.states[-1]["state2"] == ST_RUNNING,
                continuous_run.states[-1]["num_active"] == 2,
                continuous_run.states[-1]["num_finished"] == 1,
                batch_count(continuous_run.states[-1]) == 2,
            ),
            detail="scheduler.h:348-362",
            display=batch_display,
            evidence=lambda model: (
                f"active={_state_value(continuous_run, model, -1, 'num_active')}, "
                f"finished={_state_value(continuous_run, model, -1, 'num_finished')}, "
                f"batch={eval_expr(model, batch_count(continuous_run.states[-1]))}"
            ),
        )
    )

    # Sanity: the old static model must be rejected by the fixed static proof.
    results.append(
        run_check(
            old_static_path,
            component=DESCRIPTION,
            name="sanity: old static path leaves requests pending",
            kind="sanity",
            expected="sat",
            query=negated_invariant(
                old_static_path,
                lambda state, _step: z3.Implies(
                    state["last"] == LAST_OLD_STATIC_NOOP,
                    pending_count(state) == 0,
                ),
            ),
            detail="the fixed static path must drain the pending set into the batch",
            display=batch_display,
        )
    )
    return results


# ---------------------------------------------------------------------------
# Token/decode progression: Scheduler::on_token_generated vs BlockManager.
# ---------------------------------------------------------------------------


def build_token_system(variant: TokenVariant = "fixed") -> TransitionSystem:
    max_tokens = z3.Int("decode_max_tokens")
    system = TransitionSystem(
        name=f"scheduler_decode[{variant}]",
        init={
            "max_tokens": max_tokens,
            "actual": z3.IntVal(0),
            "reported": z3.IntVal(0),
            "status": z3.IntVal(TOKEN_NONE),
            "last": z3.IntVal(TOKEN_NONE),
            "prev_actual": z3.IntVal(0),
            "prev_reported": z3.IntVal(0),
        },
        assumptions=(max_tokens >= 1,),
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {"prev_actual": state["actual"], "prev_reported": state["reported"]}
        return system.updated(state, **{**ghosts, **updates})

    def start(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            actual=z3.IntVal(0),
            reported=z3.IntVal(0),
            status=z3.IntVal(TOKEN_START),
            last=z3.IntVal(TOKEN_START),
        )

    def on_token(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        if variant == "old":
            # Pre-fix: actual never advanced; the reported value was actual+1 on
            # every call and the stale actual was compared with max_tokens.
            return successor(
                state,
                reported=state["actual"] + 1,
                status=z3.If(
                    state["actual"] >= state["max_tokens"],
                    z3.IntVal(TOKEN_COMPLETE),
                    z3.IntVal(TOKEN_START),
                ),
                last=z3.IntVal(TOKEN_OLD_APPEND),
            )
        complete_now = state["actual"] >= state["max_tokens"]
        after_append = state["actual"] + 1
        completes = z3.Or(complete_now, after_append >= state["max_tokens"])
        return successor(
            state,
            actual=z3.If(complete_now, state["actual"], after_append),
            reported=z3.If(
                complete_now,
                state["reported"],
                z3.If(after_append >= state["max_tokens"], after_append, state["actual"] + 1),
            ),
            status=z3.If(completes, z3.IntVal(TOKEN_COMPLETE), z3.IntVal(TOKEN_START)),
            last=z3.If(complete_now, z3.IntVal(TOKEN_COMPLETE), z3.IntVal(TOKEN_APPEND)),
        )

    system.add_action(
        "start",
        start,
        guard=lambda state, _params: state["status"] == TOKEN_NONE,
    )
    system.add_action(
        "on_token",
        on_token,
        guard=lambda state, _params: state["status"] == TOKEN_START,
    )
    return system


def token_display(state: State) -> dict[str, Any]:
    return {
        "actual": state["actual"],
        "reported": state["reported"],
        "max": state["max_tokens"],
        "status": state["status"],
    }


def _inv_token_fixed(state: State, _step: int) -> Any:
    return z3.And(
        state["actual"] >= 0,
        state["actual"] <= state["max_tokens"],
        state["reported"] == state["actual"],
        z3.Implies(
            state["status"] == TOKEN_COMPLETE,
            state["actual"] == state["max_tokens"],
        ),
        z3.Implies(
            state["actual"] == state["max_tokens"],
            state["status"] == TOKEN_COMPLETE,
        ),
    )


def _inv_token_old(state: State, _step: int) -> Any:
    return z3.And(
        state["actual"] >= 0,
        state["actual"] <= state["max_tokens"],
        z3.Implies(state["status"] == TOKEN_COMPLETE, state["actual"] == state["max_tokens"]),
    )


def _inv_token_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == TOKEN_APPEND,
        z3.And(
            state["actual"] == state["prev_actual"] + 1,
            state["actual"] <= state["max_tokens"],
            state["reported"] == state["actual"],
        ),
    )


def _token_checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_token_system("fixed"), 4)
    old_path = symbolic_path(build_token_system("old"), 4)

    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="decode: reported length equals the BlockManager token count",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_token_fixed),
            detail="scheduler.h:262-299 + block_manager.cpp:99-124",
            display=token_display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="decode: each token advances by exactly one and stops at max",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_token_step),
            detail="scheduler.h:287-299",
            display=token_display,
        )
    )
    results.append(
        run_check(
            old_path,
            component=DESCRIPTION,
            name="sanity: old token path never reaches completion",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_path, _inv_token_fixed),
            detail="the fixed reported==actual proof must reject the pre-fix body",
            display=token_display,
        )
    )

    # Historical bug 30dac2e: on_token_generated never advanced num_tokens.
    old_run = concrete_path(
        build_token_system("old"),
        [("start", {}), ("on_token", {}), ("on_token", {}), ("on_token", {})],
        extra=(z3.Int("decode_max_tokens") == 3,),
    )
    results.append(
        run_check(
            old_run,
            component=DESCRIPTION,
            name="historical token bug: 3 calls leave count 0, never finished",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["actual"] == 0,
                old_run.states[-1]["reported"] == 1,
                old_run.states[-1]["status"] == TOKEN_START,
                old_run.states[-1]["max_tokens"] == 3,
            ),
            detail="commit 30dac2e: measured active=1, finished=0 after max_tokens calls",
            display=token_display,
            evidence=lambda model: (
                f"actual={_state_value(old_run, model, -1, 'actual')}, "
                f"reported={_state_value(old_run, model, -1, 'reported')}, "
                f"status={_state_value(old_run, model, -1, 'status')}"
            ),
        )
    )

    fixed_run = concrete_path(
        build_token_system("fixed"),
        [("start", {}), ("on_token", {}), ("on_token", {}), ("on_token", {})],
        extra=(z3.Int("decode_max_tokens") == 3,),
    )
    results.append(
        run_check(
            fixed_run,
            component=DESCRIPTION,
            name="fixed decode: 3 tokens finish the sequence",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_run.states[-1]["actual"] == 3,
                fixed_run.states[-1]["reported"] == 3,
                fixed_run.states[-1]["status"] == TOKEN_COMPLETE,
            ),
            detail="scheduler.h:287-299",
            display=token_display,
            evidence=lambda model: (
                f"actual={_state_value(fixed_run, model, -1, 'actual')}, "
                f"reported={_state_value(fixed_run, model, -1, 'reported')}, "
                f"status={_state_value(fixed_run, model, -1, 'status')}"
            ),
        )
    )
    return results


def _state_value(path: Path, model: z3.ModelRef, index: int, name: str) -> bool | int | str:
    return eval_expr(model, path.states[index][name])


def checks() -> list[Check]:
    return _batch_checks() + _token_checks()
