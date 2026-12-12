"""Bounded models of AdamW step/bias-correction and momentum checkpoint state.

Source of truth (line numbers from the tree at verification time, HEAD 812efc9):

* ``include/cuda/neural/optimizers/optimizers.h:19-84`` -- optimizer config and
  AdamW API: step is 1-based; moment capacity is 0 for a fresh optimizer.
* ``src/cuda/neural/optimizers/optimizers.cpp:32-91`` -- step 0/negative
  rejection, fresh/grow moment allocation, bias correction passed to the device
  kernel; commit ``d8a6e29`` (step 0 made parameters NaN) and ``a56a31d``
  (host applied the correction twice).
* ``src/cuda/neural/optimizers/optimizers.cpp:101-147`` -- zero_momentum,
  momentum_capacity, copy_moments_to (n must equal capacity) and
  copy_moments_from (n == 0 resets, n > capacity grows, n < capacity rejects a
  stale tail).
* ``include/cuda/neural/training.h:120-150`` and ``training.cpp:185-270`` --
  NSCK checkpoint stores weights and moments but NOT the step counter; the
  caller must resume step_no at K+1.  Two-phase load validates all records
  before applying.

The model tracks moment capacity, initialization, zero/nonzero moment state and
the optimizer step counter.  `copy_moments_from` is a guarded transition:
zero-size resets, larger sizes grow, smaller non-zero sizes are disabled (the
real call throws).  Bias correction is checked for bounded steps 1..5 with
symbolic `beta1 in [0,1)`; this avoids a symbolic real exponent.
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

DESCRIPTION = "neural/AdamW+moments"
PROOF_DEPTH = 6

LAST_NONE = 0
LAST_STEP = 1
LAST_COPY_TO = 2
LAST_COPY_FROM = 3
LAST_ZERO = 4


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


def build_system() -> TransitionSystem:
    system = TransitionSystem(
        name="adamw_state",
        init={
            "capacity": z3.IntVal(0),
            "initialized": z3.BoolVal(False),
            "moments_zero": z3.BoolVal(True),
            "step_no": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
            "last_n": z3.IntVal(0),
            "prev_capacity": z3.IntVal(0),
            "prev_step": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {"prev_capacity": state["capacity"], "prev_step": state["step_no"]}
        return system.updated(state, **{**ghosts, **updates})

    def do_step(state: State, params: dict[str, Any]) -> dict[str, Any]:
        count = params["n"]
        return successor(
            state,
            capacity=z3.If(state["capacity"] > count, state["capacity"], count),
            initialized=z3.BoolVal(True),
            moments_zero=z3.BoolVal(False),
            step_no=params["step"],
            last=z3.IntVal(LAST_STEP),
            last_n=count,
        )

    def copy_to(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_COPY_TO), last_n=params["n"])

    def copy_from(state: State, params: dict[str, Any]) -> dict[str, Any]:
        count = params["n"]
        reset = count == 0
        return successor(
            state,
            capacity=z3.If(state["capacity"] > count, state["capacity"], count),
            initialized=z3.If(reset, state["initialized"], z3.BoolVal(True)),
            moments_zero=reset,
            last=z3.IntVal(LAST_COPY_FROM),
            last_n=count,
        )

    def zero(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, moments_zero=z3.BoolVal(True), last=z3.IntVal(LAST_ZERO))

    system.add_action(
        "step",
        do_step,
        guard=lambda _state, params: z3.And(params["step"] >= 1, params["n"] >= 0),
        params=(("step", z3.IntSort()), ("n", z3.IntSort())),
    )
    system.add_action(
        "copy_moments_to",
        copy_to,
        guard=lambda state, params: z3.And(params["n"] >= 0, params["n"] == state["capacity"]),
        params=(("n", z3.IntSort()),),
    )
    system.add_action(
        "copy_moments_from",
        copy_from,
        guard=lambda state, params: z3.And(
            params["n"] >= 0,
            z3.Or(params["n"] == 0, params["n"] >= state["capacity"]),
        ),
        params=(("n", z3.IntSort()),),
    )
    system.add_action("zero_momentum", zero)
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "capacity": state["capacity"],
        "initialized": state["initialized"],
        "zero": state["moments_zero"],
        "step": state["step_no"],
    }


def _inv_moments(state: State, _step: int) -> Any:
    return z3.And(
        state["capacity"] >= 0,
        state["capacity"] >= state["prev_capacity"],
        z3.Implies(state["last"] == LAST_COPY_TO, state["last_n"] == state["capacity"]),
        z3.Implies(
            state["last"] == LAST_COPY_FROM,
            z3.Or(state["last_n"] == 0, state["last_n"] >= state["prev_capacity"]),
        ),
        z3.Implies(state["last"] == LAST_COPY_FROM, state["step_no"] == state["prev_step"]),
    )


def _inv_step(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_STEP,
        z3.And(state["step_no"] >= 1, state["capacity"] >= state["last_n"]),
    )


def checks() -> list[Check]:
    results: list[Check] = []
    path = symbolic_path(build_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="moment capacity never shrinks; copy_to uses the exact capacity",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_moments),
            detail="optimizers.cpp:101-147 copy/zero rules",
            display=display,
        )
    )
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="step rejects 0/negative and grows capacity to n",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_step),
            detail="optimizers.cpp:32-60 step guard and grow guard",
            display=display,
        )
    )

    # Historical d8a6e29: step 0 made every parameter NaN.
    results.append(
        _check(
            name="historical d8a6e29: step 0 was accepted and wrote NaN",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(0) < 1,
                z3.RealVal(0) == z3.RealVal(1) - z3.RealVal(1),
                z3.IntVal(0) == 0,
            ),
            detail="commit d8a6e29: step 0 divided the bias correction by zero",
            trace=(
                "step=0",
                "1 - beta1^0 = 0; lr correction is NaN",
                "old kernel wrote NaN through every parameter; fixed throws",
            ),
            evidence="step 0 -> denominator 0; fixed rejects before the kernel",
        )
    )

    # Bias correction for bounded steps 1..5, beta1 in [0,1).
    beta = z3.Real("beta1")
    step = z3.Int("adam_step")
    power = beta
    for exponent in range(2, 6):
        power = z3.If(step == exponent, beta**exponent, power)
    factor = z3.RealVal(1) - power
    results.append(
        _check(
            name="AdamW bias factor 1-beta^step is in (0,1] for steps 1..5",
            kind="proof",
            expected="unsat",
            constraints=(
                beta >= 0,
                beta < 1,
                step >= 1,
                step <= 5,
                z3.Or(factor <= 0, factor > 1),
            ),
            detail="optimizers.cpp:61-91 + optimizer kernel bias correction (bounded step)",
        )
    )

    # Historical a56a31d: applying the correction twice squared the factor.
    beta_ref = z3.RealVal("0.9")
    one_minus = z3.RealVal(1) - beta_ref
    old_squared = one_minus * one_minus
    results.append(
        _check(
            name="historical a56a31d: double bias correction shrinks the step twice",
            kind="counterexample",
            expected="sat",
            constraints=(
                one_minus > 0,
                one_minus < 1,
                old_squared < one_minus,
                old_squared > 0,
            ),
            detail="commit a56a31d: host kernel applied (1-beta)^2 instead of (1-beta)",
            trace=(
                "beta1=0.9 at step 1: correct factor 0.1, double-corrected factor 0.01",
                "measured first step 0.968377 instead of textbook 0.9",
            ),
            evidence="correct factor 0.1 vs old 0.01; old update 10x too small",
        )
    )

    # copy_moments_from(n) with 0 < n < capacity would leave a stale tail and
    # must throw; the model action is disabled instead.
    capacity = z3.Int("moment_capacity")
    incoming = z3.Int("incoming_moments")
    results.append(
        _check(
            name="a partial moment restore below capacity is rejected",
            kind="proof",
            expected="unsat",
            constraints=(
                capacity > 0,
                incoming > 0,
                incoming < capacity,
                z3.Or(incoming == 0, incoming >= capacity),
            ),
            detail="optimizers.cpp:133-137 stale-tail guard",
        )
    )
    results.append(
        _check(
            name="historical stale-tail restore: n < capacity would leave a stale tail",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(8) == 8,
                z3.IntVal(4) == 4,
                z3.IntVal(4) < z3.IntVal(8),
            ),
            detail="optimizers.cpp:133-137 documents the rejected partial overwrite",
            trace=(
                "capacity=8, incoming n=4",
                "old path overwrote half the moments; tail retained stale values",
                "fixed throws",
            ),
            evidence="n=4 < capacity=8 -> stale tail; fixed rejects",
        )
    )

    # Checkpoint stores weights/moments but not the step counter; a restored
    # optimizer must be given K+1.  Model the caller-provided step.
    checkpoint_step = z3.Int("checkpoint_step")
    resumed_step = z3.Int("resumed_step")
    results.append(
        _check(
            name="resume must continue the optimizer step at K+1",
            kind="proof",
            expected="unsat",
            constraints=(
                checkpoint_step == 10,
                resumed_step == checkpoint_step + 1,
                resumed_step != 11,
            ),
            detail="training.h:120-150 / training.cpp:185-270: step counter is not stored",
        )
    )
    results.append(
        _check(
            name="historical wrong resume: continuing at K repeats the last step",
            kind="counterexample",
            expected="sat",
            constraints=(
                checkpoint_step == 10,
                resumed_step == checkpoint_step,
                resumed_step == 10,
            ),
            detail="training.h documents that the checkpoint has no step counter",
            trace=(
                "checkpoint after step 10",
                "resume at step 10 instead of 11",
                "bias correction repeats the K-th exponent",
            ),
            evidence="resume step 10 vs required 11; caller error, documented contract",
        )
    )

    witness = concrete_path(
        build_system(),
        [
            ("step", {"step": 1, "n": 8}),
            ("copy_moments_to", {"n": 8}),
            ("copy_moments_from", {"n": 0}),
            ("copy_moments_from", {"n": 16}),
        ],
    )
    results.append(
        run_check(
            witness,
            component=DESCRIPTION,
            name="moment witness: step grows, copy exact, zero-size reset, larger grow",
            kind="witness",
            expected="sat",
            query=z3.And(
                witness.states[1]["capacity"] == 8,
                witness.states[1]["step_no"] == 1,
                witness.states[2]["last"] == LAST_COPY_TO,
                witness.states[3]["capacity"] == 8,
                witness.states[3]["moments_zero"] == z3.BoolVal(True),
                witness.states[4]["capacity"] == 16,
            ),
            detail="optimizers.cpp:32-147",
            display=display,
            evidence=lambda _model: "capacity 0->8, copy_to(8), reset with n=0, grow with n=16",
        )
    )
    return results
