"""Bounded transition models of MemoryOptimizer accumulation and compression.

Sources at verification time:
- src/cuda/memory_opt/memory_optimizer.cpp:134-207 GradientAccumulator:
  constructor rejects max_steps<1; add_gradient sums every microbatch and
  records the last step (it no longer resets on a step change); ready is
  ``has_gradients && current_step >= max_steps-1``; reset clears.
- memory_optimizer.cpp:39-131 CheckpointCompressor: disabled/below-threshold
  copies verbatim, too-small output returns 0, and the cumulative ratio is
  total_original_bytes/total_compressed_bytes, 1.0 when no bytes.

These are real TransitionSystems: every proof is an invariant over reachable
states, not a comparison of a definition with its own negation. The historical
step-reset replay is a concrete path through the old transition variant.

The `ready` field is the result of the last check_ready transition, not a
continuously maintained flag; treating it as a standing invariant requires
recomputing it (AUDIT_SIGNOFF.md, R-03).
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
    negated_invariant,
    run_check,
    symbolic_path,
)

D1 = "memory_opt/GradientAccumulator"
D2 = "memory_opt/CheckpointCompressor"
ACC_DEPTH = 8
COMP_DEPTH = 6
MAX_STEPS = 2

LAST_NONE = 0
LAST_ADD = 1
LAST_RESET = 2
LAST_READY = 3

C_LAST_NONE = 0
C_LAST_COPY = 1
C_LAST_CODEC = 2
C_LAST_REFUSE = 3

Variant = Literal["fixed", "old_reset"]


def build_accumulator(variant: Variant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"gradient_accumulator[{variant}]",
        init={
            "step": z3.IntVal(-1),
            "count": z3.IntVal(0),
            "sum": z3.IntVal(0),
            "has": z3.BoolVal(False),
            "max_steps": z3.IntVal(MAX_STEPS),
            "ready": z3.BoolVal(False),
            "last_value": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
            "prev_step": z3.IntVal(-1),
            "prev_count": z3.IntVal(0),
            "prev_sum": z3.IntVal(0),
            "prev_has": z3.BoolVal(False),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_step": state["step"],
            "prev_count": state["count"],
            "prev_sum": state["sum"],
            "prev_has": state["has"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def add(state: State, params: dict[str, Any]) -> dict[str, Any]:
        value = params["value"]
        step = params["step"]
        resets = z3.And(variant == "old_reset", state["step"] != step, state["count"] > 0)
        return successor(
            state,
            step=step,
            count=z3.If(resets, z3.IntVal(1), state["count"] + 1),
            sum=z3.If(resets, value, state["sum"] + value),
            has=z3.BoolVal(True),
            last_value=value,
            last=z3.IntVal(LAST_ADD),
        )

    def check_ready(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            ready=z3.And(state["has"], state["step"] >= state["max_steps"] - 1),
            last=z3.IntVal(LAST_READY),
        )

    def reset(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            step=z3.IntVal(0),
            count=z3.IntVal(0),
            sum=z3.IntVal(0),
            has=z3.BoolVal(False),
            ready=z3.BoolVal(False),
            last_value=z3.IntVal(0),
            last=z3.IntVal(LAST_RESET),
        )

    system.add_action(
        "add_gradient",
        add,
        params=(("step", z3.IntSort()), ("value", z3.IntSort())),
    )
    system.add_action("check_ready", check_ready)
    system.add_action("reset", reset)
    return system


def acc_display(state: State) -> dict[str, Any]:
    return {"step": state["step"], "count": state["count"], "sum": state["sum"], "has": state["has"]}


def _inv_add_sums(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_ADD,
        z3.And(
            state["count"] == state["prev_count"] + 1,
            state["sum"] == state["prev_sum"] + state["last_value"],
            state["has"] == z3.BoolVal(True),
        ),
    )


def _inv_step_change_keeps_sum(state: State, _step: int) -> Any:
    return z3.Implies(
        z3.And(state["last"] == LAST_ADD, state["step"] != state["prev_step"]),
        state["sum"] == state["prev_sum"] + state["last_value"],
    )


def _inv_reset_clears(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RESET,
        z3.And(
            state["step"] == 0,
            state["count"] == 0,
            state["sum"] == 0,
            state["has"] == z3.BoolVal(False),
            state["ready"] == z3.BoolVal(False),
        ),
    )


def build_compressor() -> TransitionSystem:
    system = TransitionSystem(
        name="checkpoint_compressor",
        init={
            "orig": z3.IntVal(0),
            "comp": z3.IntVal(0),
            "ratio": z3.RealVal(1),
            "written": z3.IntVal(0),
            "last_size": z3.IntVal(0),
            "last": z3.IntVal(C_LAST_NONE),
            "prev_orig": z3.IntVal(0),
            "prev_comp": z3.IntVal(0),
            "prev_ratio": z3.RealVal(1),
            "last_compressed": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_orig": state["orig"],
            "prev_comp": state["comp"],
            "prev_ratio": state["ratio"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def finish(state: State, orig: Any, comp: Any, written: Any, last: int, record: bool) -> dict[str, Any]:
        new_orig = state["orig"] + orig
        new_comp = state["comp"] + comp
        return successor(
            state,
            orig=new_orig,
            comp=new_comp,
            ratio=z3.If(
                record,
                z3.If(new_comp > 0, z3.ToReal(new_orig) / z3.ToReal(new_comp), z3.RealVal(1)),
                state["ratio"],
            ),
            written=written,
            last_size=orig,
            last_compressed=comp,
            last=z3.IntVal(last),
        )

    def copy(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return finish(state, params["size"], params["size"], params["size"], C_LAST_COPY, True)

    def codec(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return finish(state, params["size"], params["compressed"], params["compressed"], C_LAST_CODEC, True)

    def refuse(state: State, params: dict[str, Any]) -> dict[str, Any]:
        # Source increments total_original_bytes before the capacity test but
        # returns before record(), so the cumulative ratio is unchanged.
        return finish(state, params["size"], z3.IntVal(0), z3.IntVal(0), C_LAST_REFUSE, False)

    system.add_action(
        "compress_copy",
        copy,
        guard=lambda _state, params: z3.And(params["size"] >= 0, params["size"] <= params["capacity"]),
        params=(("size", z3.IntSort()), ("capacity", z3.IntSort())),
    )
    system.add_action(
        "compress_codec",
        codec,
        guard=lambda _state, params: z3.And(
            params["size"] >= 0,
            params["compressed"] >= 0,
            params["compressed"] <= params["capacity"],
        ),
        params=(("size", z3.IntSort()), ("compressed", z3.IntSort()), ("capacity", z3.IntSort())),
    )
    system.add_action(
        "compress_refuse",
        refuse,
        guard=lambda _state, params: params["size"] > params["capacity"],
        params=(("size", z3.IntSort()), ("capacity", z3.IntSort())),
    )
    return system


def comp_display(state: State) -> dict[str, Any]:
    return {"orig": state["orig"], "comp": state["comp"], "ratio": state["ratio"], "written": state["written"]}


def _inv_copy_written(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == C_LAST_COPY,
        z3.And(state["written"] == state["last_size"], state["orig"] == state["prev_orig"] + state["last_size"]),
    )


def _inv_codec_written(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == C_LAST_CODEC,
        z3.And(
            state["written"] == state["last_compressed"],
            state["orig"] == state["prev_orig"] + state["last_size"],
        ),
    )


def _inv_refuse(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == C_LAST_REFUSE,
        z3.And(
            state["written"] == 0,
            state["orig"] == state["prev_orig"] + state["last_size"],
            state["comp"] == state["prev_comp"],
            state["ratio"] == state["prev_ratio"],
        ),
    )


def _constructor_failure_check() -> Check:
    """Model the C++ throw as an explicit error transition, not a guard query."""
    system = TransitionSystem(
        "gradient_constructor",
        {
            "constructed": z3.BoolVal(False),
            "error": z3.BoolVal(False),
            "max_steps": z3.IntVal(0),
            "last": z3.IntVal(0),
        },
    )

    def construct(state: State, params: dict[str, Any]) -> dict[str, Any]:
        valid = params["max_steps"] >= 1
        return system.updated(
            state,
            constructed=valid,
            error=z3.Not(valid),
            max_steps=params["max_steps"],
            last=z3.If(valid, z3.IntVal(1), z3.IntVal(2)),
        )

    system.add_action("construct", construct, params=(("max_steps", z3.IntSort()),))
    path = concrete_path(system, [("construct", {"max_steps": 0})])
    return run_check(
        path,
        component=D1,
        name="constructor throw path: max_steps=0 sets error and constructs no object",
        kind="witness",
        expected="sat",
        query=z3.And(path.states[-1]["error"] == z3.BoolVal(True), path.states[-1]["constructed"] == z3.BoolVal(False)),
        detail="memory_optimizer.cpp:144-146 throws before an accumulator exists",
    )


def _proof(
    path: Path,
    *,
    component: str,
    name: str,
    invariant: Callable[[State, int], Any],
    detail: str,
    display: Callable[[State], dict[str, Any]],
) -> Check:
    return run_check(
        path,
        component=component,
        name=name,
        kind="proof",
        expected="unsat",
        query=negated_invariant(path, invariant),
        detail=detail,
        display=display,
    )


def checks() -> list[Check]:
    results: list[Check] = []
    fixed = symbolic_path(build_accumulator("fixed"), ACC_DEPTH)
    old = concrete_path(
        build_accumulator("old_reset"),
        [
            ("add_gradient", {"step": 0, "value": 1}),
            ("add_gradient", {"step": 1, "value": 2}),
            ("add_gradient", {"step": 2, "value": 3}),
            ("add_gradient", {"step": 3, "value": 4}),
        ],
    )
    results.append(_constructor_failure_check())
    results.append(
        _proof(
            fixed,
            component=D1,
            name="every add increments count and adds its value to the sum",
            invariant=_inv_add_sums,
            detail="memory_optimizer.cpp:151-192 sums every microbatch",
            display=acc_display,
        )
    )
    results.append(
        _proof(
            fixed,
            component=D1,
            name="changing step does not reset the accumulated sum",
            invariant=_inv_step_change_keeps_sum,
            detail="memory_optimizer.cpp:152-167 records step instead of resetting",
            display=acc_display,
        )
    )
    results.append(
        _proof(
            fixed,
            component=D1,
            name="reset clears step/count/sum/has_gradients",
            invariant=_inv_reset_clears,
            detail="memory_optimizer.cpp:193-207 reset",
            display=acc_display,
        )
    )
    results.append(
        run_check(
            old,
            component=D1,
            name="historical: step-change reset kept only the last gradient",
            kind="counterexample",
            expected="sat",
            query=z3.And(old.states[-1]["sum"] == 4, old.states[-1]["count"] == 1),
            detail="pre-fix add_gradient reset whenever step differed; 1+2+3+4 returned 4",
            display=acc_display,
            evidence=lambda _model: "old variant after 1,2,3,4 -> sum=4,count=1; fixed sums to 10",
        )
    )
    ready_run = concrete_path(
        build_accumulator("fixed"),
        [
            ("add_gradient", {"step": 0, "value": 1}),
            ("add_gradient", {"step": 1, "value": 2}),
            ("check_ready", {}),
        ],
    )
    results.append(
        run_check(
            ready_run,
            component=D1,
            name="readiness witness: two adds at max_steps=2 are ready",
            kind="witness",
            expected="sat",
            query=z3.And(
                ready_run.states[-1]["ready"] == z3.BoolVal(True),
                ready_run.states[-1]["max_steps"] == MAX_STEPS,
                ready_run.states[-1]["sum"] == 3,
            ),
            detail="memory_optimizer.cpp:199-201 is_ready_to_apply() after two adds",
            display=acc_display,
            evidence=lambda _model: "check_ready returned true at max_steps=2 after two adds",
        )
    )

    compressor = symbolic_path(build_compressor(), COMP_DEPTH)
    results.append(
        _proof(
            compressor,
            component=D2,
            name="copy writes exactly input bytes and updates cumulative original bytes",
            invariant=_inv_copy_written,
            detail="memory_optimizer.cpp:54-60 verbatim copy path",
            display=comp_display,
        )
    )
    results.append(
        _proof(
            compressor,
            component=D2,
            name="codec writes its reported size and updates cumulative original bytes",
            invariant=_inv_codec_written,
            detail="memory_optimizer.cpp:66-105 codec path (no compressed<=input bound)",
            display=comp_display,
        )
    )
    results.append(
        _proof(
            compressor,
            component=D2,
            name="refused compression writes nothing and still counts original bytes",
            invariant=_inv_refuse,
            detail="memory_optimizer.cpp:66-74 output too small returns 0",
            display=comp_display,
        )
    )
    ratio_run = concrete_path(
        build_compressor(),
        [
            ("compress_copy", {"size": 4, "capacity": 8}),
            ("compress_codec", {"size": 4, "compressed": 2, "capacity": 8}),
        ],
    )
    results.append(
        run_check(
            ratio_run,
            component=D2,
            name="ratio witness: cumulative 8 original / 6 compressed = 4/3",
            kind="witness",
            expected="sat",
            query=z3.And(
                ratio_run.states[-1]["orig"] == 8,
                ratio_run.states[-1]["comp"] == 6,
                ratio_run.states[-1]["ratio"] == z3.RealVal("4/3"),
            ),
            detail="memory_optimizer.cpp:46 cumulative total_original/total_compressed",
            display=comp_display,
            evidence=lambda _model: "orig=8, comp=6, ratio=4/3",
        )
    )
    refusal_ratio_run = concrete_path(
        build_compressor(),
        [
            ("compress_copy", {"size": 4, "capacity": 8}),
            ("compress_refuse", {"size": 6, "capacity": 5}),
        ],
    )
    results.append(
        run_check(
            refusal_ratio_run,
            component=D2,
            name="refusal keeps the previous ratio (source does not call record)",
            kind="witness",
            expected="sat",
            query=z3.And(
                refusal_ratio_run.states[-1]["ratio"] == z3.RealVal(1),
                refusal_ratio_run.states[-1]["comp"] == 4,
                refusal_ratio_run.states[-1]["orig"] == 10,
            ),
            detail="memory_optimizer.cpp:43-47 record() is the only ratio writer; refusal returns before it",
            display=comp_display,
            evidence=lambda _model: "copy(4) then refuse(6): orig=10, comp=4, ratio stays 1",
        )
    )
    return results
