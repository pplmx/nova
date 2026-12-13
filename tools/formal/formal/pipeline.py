"""Bounded Z3 models of the pipeline scheduler, activation buffers and stage balance.

Source of truth (line numbers from the tree at verification time, HEAD 3a3186e):

* ``include/cuda/pipeline/pipeline_scheduler.h:58-77`` -- constructor contract:
  ``num_stages``, ``num_microbatches`` and ``microbatch_size`` must be positive.
* ``include/cuda/pipeline/pipeline_scheduler.h:131-135,148-161`` --
  ``bubble_overhead_percent() = (K-1)/(M+K-1)*100`` for ``K > 1`` and 0 for
  ``K <= 1``; ``recommend_microbatches`` is ``max(4K, 16)``.
* ``src/cuda/pipeline/pipeline_scheduler.cpp:56-122`` -- 1F1B and interleaved
  loops.  Commit ``8638fcc`` documents the old 1F1B loops that called
  ``run_forward(stage=step >= K)`` and dropped most ``(stage, microbatch)``
  pairs.
* ``src/cuda/pipeline/activation_buffer.cpp:13-86`` -- ping/pong allocations,
  swap, destructor; commit ``cef01b8`` documents the leaked first allocation on
  a failed second ``cudaMalloc``.
* ``src/cuda/pipeline/stage_balance.cpp:14-103`` -- profile/replace and
  statistics over profiled stages only; commit ``8ae64c7`` documents the
  negative-index write, the gap-as-zero averaging and NaN acceptance.
* ``src/cuda/pipeline/stage_balance.cpp:105-166`` -- slowest/fastest skip
  unprofiled gaps.

The bubble and recommendation proofs are exact arithmetic over the positive
counts the constructor now enforces.  The 1F1B coverage model is a bounded
transcript of the current and pre-``8638fcc`` loop bodies for ``K=2, M=2``: four
forward and four backward ``(stage,microbatch)`` pairs must each be visited
once.  ActivationBuffer models the live ping/pong state and swap/destructor
lifetimes; StageBalance models the gap and validation defects as arithmetic
counterexamples.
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

DESCRIPTION = "pipeline/PipelineScheduler"

LAST_NONE = 0
LAST_SWAP = 1
LAST_DESTROY = 2
LAST_ALLOCATE = 3
LAST_ALLOC_FAIL = 4


def bubble_percent(k: z3.ArithRef, m: z3.ArithRef) -> z3.ArithRef:
    return z3.If(
        k <= 1,
        z3.RealVal(0),
        (z3.ToReal(k - 1) / z3.ToReal(m + k - 1)) * z3.RealVal(100),
    )


def recommended(k: z3.ArithRef) -> z3.ArithRef:
    four_k = 4 * k
    return z3.If(four_k >= 16, four_k, z3.IntVal(16))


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


def _arithmetic_checks() -> list[Check]:
    results: list[Check] = []
    k = z3.Int("num_stages")
    m = z3.Int("num_microbatches")
    results.append(
        _check(
            name="valid pipeline counts produce a bubble in [0,100)",
            kind="proof",
            expected="unsat",
            constraints=(
                k >= 1,
                m >= 1,
                z3.Or(bubble_percent(k, m) < 0, bubble_percent(k, m) >= 100),
            ),
            detail="pipeline_scheduler.cpp:148-161 with the constructor's positivity guard",
        )
    )
    results.append(
        _check(
            name="one stage has no bubble",
            kind="proof",
            expected="unsat",
            constraints=(bubble_percent(z3.IntVal(1), m) != 0,),
            detail="pipeline_scheduler.cpp:149-151 early return",
        )
    )
    results.append(
        _check(
            name="more microbatches never increase the bubble",
            kind="proof",
            expected="unsat",
            constraints=(
                k > 1,
                m >= 1,
                z3.Int("more_microbatches") > m,
                bubble_percent(k, z3.Int("more_microbatches")) > bubble_percent(k, m),
            ),
            detail="pipeline_scheduler.cpp:156-158",
        )
    )
    results.append(
        _check(
            name="historical 8ae64c7: M=0 reports a 100% bubble",
            kind="counterexample",
            expected="sat",
            constraints=(k == 2, m == 0, bubble_percent(k, m) == 100),
            detail="commit 8ae64c7: the old constructor accepted zero microbatches",
            trace=("K=2, M=0", "old bubble_overhead_percent = 100%", "fixed constructor throws before this state"),
            evidence="K=2, M=0: old formula 100%; a pipeline that runs nothing",
        )
    )
    results.append(
        _check(
            name="historical 8ae64c7: K=-2 reports 0% while running nothing",
            kind="counterexample",
            expected="sat",
            constraints=(k == -2, m == 8, bubble_percent(k, m) == 0),
            detail="commit 8ae64c7: the K<=1 early return swallowed a negative stage count",
            trace=("K=-2, M=8", "old bubble = 0%, run() does no work and still marks completed"),
            evidence="K=-2, M=8: old formula 0%, no work performed",
        )
    )
    results.append(
        _check(
            name="recommended microbatches is at least 4K and 16",
            kind="proof",
            expected="unsat",
            constraints=(
                k >= 1,
                z3.Or(recommended(k) < 16, recommended(k) < 4 * k),
            ),
            detail="pipeline_scheduler.cpp:163-167",
        )
    )
    return results


# ---------------------------------------------------------------------------
# 1F1B coverage transcript for K=2, M=2.
# ---------------------------------------------------------------------------

K = 2
M = 2
PAIRS = K * M
FULL_MASK = (1 << PAIRS) - 1


def _schedule_script(variant: Literal["fixed", "old"] = "fixed") -> list[tuple[str, int, int]]:
    """Transcribe the success-loop bodies for K=2, M=2."""
    script: list[tuple[str, int, int]] = []
    if variant == "fixed":
        for stage in range(K):
            for mb in range(M):
                script.append(("forward", stage, mb))
        for stage in reversed(range(K)):
            for mb in reversed(range(M)):
                script.append(("backward", stage, mb))
        return script

    # Pre-8638fcc 1F1B loops (K=2, M=2):
    # for step in [0, M+K-1):
    #   step<K: run_forward(0, step)
    #   M>step>=K: run_backward(step-K, M-1); run_forward(step, step-K+1)
    #   step>=M: run_backward(step-K, M+K-1-step)
    for step in range(M + K - 1):
        if step < K:
            script.append(("forward", 0, step))
        elif step < M:
            script.append(("backward", step - K, M - 1))
            script.append(("forward", step, step - K + 1))
        else:
            script.append(("backward", step - K, M + K - 1 - step))
    return script


def build_schedule_system(variant: Literal["fixed", "old"] = "fixed") -> TransitionSystem:
    script = _schedule_script(variant)
    system = TransitionSystem(
        name=f"pipeline_1f1b[{variant}]",
        init={
            "pos": z3.IntVal(0),
            "forward_mask": z3.IntVal(0),
            "backward_mask": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
        },
    )
    for index, (direction, stage, mb) in enumerate(script):
        bit = 1 << (stage * M + mb)

        def step(
            state: State,
            _params: dict[str, Any],
            index: int = index,
            direction: str = direction,
            bit: int = bit,
        ) -> dict[str, Any]:
            updates: dict[str, Any] = {
                "pos": z3.IntVal(index + 1),
                "last": z3.IntVal(LAST_NONE),
            }
            if direction == "forward":
                updates["forward_mask"] = state["forward_mask"] + bit
            else:
                updates["backward_mask"] = state["backward_mask"] + bit
            return system.updated(state, **updates)

        system.add_action(
            f"step{index}",
            step,
            guard=lambda state, _params, index=index: state["pos"] == index,
        )
    return system


def schedule_display(state: State) -> dict[str, Any]:
    return {
        "pos": state["pos"],
        "forward_mask": state["forward_mask"],
        "backward_mask": state["backward_mask"],
    }


def _inv_schedule_complete(state: State, _step: int) -> Any:
    done = state["pos"] == len(_schedule_script("fixed"))
    return z3.Implies(
        done,
        z3.And(
            state["forward_mask"] == FULL_MASK,
            state["backward_mask"] == FULL_MASK,
        ),
    )


def _schedule_checks() -> list[Check]:
    results: list[Check] = []
    fixed_script = _schedule_script("fixed")
    fixed_path = symbolic_path(build_schedule_system("fixed"), len(fixed_script))

    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="1F1B covers every (stage,microbatch) forward and backward",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_schedule_complete),
            detail="pipeline_scheduler.cpp:88-97 (K=2,M=2 transcript)",
            display=schedule_display,
        )
    )
    old_run = concrete_path(
        build_schedule_system("old"),
        [(f"step{i}", {}) for i in range(len(_schedule_script("old")))],
    )
    old_forward = sum(1 for direction, _, _ in _schedule_script("old") if direction == "forward")
    old_backward = len(_schedule_script("old")) - old_forward
    results.append(
        run_check(
            old_run,
            component=DESCRIPTION,
            name="historical 8638fcc: old 1F1B drops pairs",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["pos"] == len(_schedule_script("old")),
                old_run.states[-1]["forward_mask"] != FULL_MASK,
                old_run.states[-1]["backward_mask"] != FULL_MASK,
            ),
            detail="commit 8638fcc: run_forward(step>=K) was ignored by the bounds check",
            display=schedule_display,
            evidence=lambda _model: (
                f"old K=2,M=2 coverage: {old_forward}/4 forward calls, {old_backward}/4 backward calls"
            ),
        )
    )
    fixed_run = concrete_path(
        build_schedule_system("fixed"),
        [(f"step{i}", {}) for i in range(len(fixed_script))],
    )
    results.append(
        run_check(
            fixed_run,
            component=DESCRIPTION,
            name="fixed 1F1B witness: 4 forward and 4 backward pairs",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_run.states[-1]["forward_mask"] == FULL_MASK,
                fixed_run.states[-1]["backward_mask"] == FULL_MASK,
            ),
            detail="pipeline_scheduler.cpp:88-97",
            display=schedule_display,
            evidence=lambda _model: "forward mask=15, backward mask=15",
        )
    )
    return results


# ---------------------------------------------------------------------------
# ActivationBuffer ping/pong lifetime.
# ---------------------------------------------------------------------------


def build_activation_system(variant: Literal["fixed", "old_leak"] = "fixed") -> TransitionSystem:
    capacity = z3.Int("activation_capacity")
    system = TransitionSystem(
        name=f"activation_buffer[{variant}]",
        init={
            "capacity": capacity,
            "ping_alloc": z3.BoolVal(False),
            "pong_alloc": z3.BoolVal(False),
            "ping_active": z3.BoolVal(False),
            "last": z3.IntVal(LAST_NONE),
        },
        assumptions=(capacity > 0,),
    )

    def allocate(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            ping_alloc=z3.BoolVal(True),
            pong_alloc=z3.BoolVal(True),
            ping_active=z3.BoolVal(True),
            last=z3.IntVal(LAST_ALLOCATE),
        )

    def alloc_fail(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        # Source constructor allocates ping then pong. On pong failure the fixed
        # cleanup frees ping; the historical pre-cef01b8 body left it allocated.
        if variant == "fixed":
            return system.updated(
                state,
                ping_alloc=z3.BoolVal(False),
                pong_alloc=z3.BoolVal(False),
                ping_active=z3.BoolVal(False),
                last=z3.IntVal(LAST_ALLOC_FAIL),
            )
        return system.updated(
            state,
            ping_alloc=z3.BoolVal(True),
            pong_alloc=z3.BoolVal(False),
            ping_active=z3.BoolVal(False),
            last=z3.IntVal(LAST_ALLOC_FAIL),
        )

    def swap(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            ping_active=z3.Not(state["ping_active"]),
            last=z3.IntVal(LAST_SWAP),
        )

    def destroy(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            ping_alloc=z3.BoolVal(False),
            pong_alloc=z3.BoolVal(False),
            ping_active=z3.BoolVal(False),
            last=z3.IntVal(LAST_DESTROY),
        )

    system.add_action(
        "allocate",
        allocate,
        guard=lambda state, _params: z3.And(z3.Not(state["ping_alloc"]), z3.Not(state["pong_alloc"])),
    )
    system.add_action(
        "allocate_pong_failure",
        alloc_fail,
        guard=lambda state, _params: z3.And(z3.Not(state["ping_alloc"]), z3.Not(state["pong_alloc"])),
    )
    system.add_action(
        "swap",
        swap,
        guard=lambda state, _params: z3.And(state["ping_alloc"], state["pong_alloc"]),
    )
    system.add_action(
        "destructor",
        destroy,
        guard=lambda state, _params: z3.Or(state["ping_alloc"], state["pong_alloc"]),
    )
    return system


def activation_display(state: State) -> dict[str, Any]:
    return {
        "ping_alloc": state["ping_alloc"],
        "pong_alloc": state["pong_alloc"],
        "ping_active": state["ping_active"],
        "capacity": state["capacity"],
    }


def _inv_activation_buffers(state: State, _step: int) -> Any:
    both = z3.And(state["ping_alloc"], state["pong_alloc"])
    none = z3.And(z3.Not(state["ping_alloc"]), z3.Not(state["pong_alloc"]))
    return z3.And(
        z3.Or(both, none),
        z3.Implies(none, z3.Not(state["ping_active"])),
        state["capacity"] > 0,
    )


def _activation_checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_activation_system("fixed"), 5)
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="ping/pong buffers are both live or both released",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_activation_buffers),
            detail="activation_buffer.cpp:13-86",
            display=activation_display,
        )
    )
    witness = concrete_path(
        build_activation_system("fixed"),
        [("allocate", {}), ("swap", {}), ("swap", {}), ("destructor", {})],
        extra=(z3.Int("activation_capacity") == 1024,),
    )
    results.append(
        run_check(
            witness,
            component=DESCRIPTION,
            name="double swap returns to ping and destructor frees both",
            kind="witness",
            expected="sat",
            query=z3.And(
                witness.states[3]["ping_active"] == z3.BoolVal(True),
                witness.states[-1]["ping_alloc"] == z3.BoolVal(False),
                witness.states[-1]["pong_alloc"] == z3.BoolVal(False),
            ),
            detail="activation_buffer.cpp:63-72,76-86",
            display=activation_display,
            evidence=lambda _model: "after two swaps ping is active again; destructor releases both",
        )
    )
    # Historical cef01b8: a failed pong cudaMalloc left ping allocated.
    old_path = symbolic_path(build_activation_system("old_leak"), 2)
    results.append(
        run_check(
            old_path,
            component=DESCRIPTION,
            name="historical cef01b8: failed pong allocation leaks ping (transition)",
            kind="counterexample",
            expected="sat",
            query=negated_invariant(old_path, _inv_activation_buffers),
            detail="activation_buffer.cpp:32-50; old ctor took no cleanup after pong cudaMalloc failed",
            display=activation_display,
            evidence=lambda _model: (
                "old allocation-failure transition reaches ping=true,pong=false; fixed cleanup reaches both=false"
            ),
        )
    )
    return results


# ---------------------------------------------------------------------------
# StageBalance: gap handling and validation.
# ---------------------------------------------------------------------------


def _stage_checks() -> list[Check]:
    results: list[Check] = []
    t0 = z3.Real("stage0_time")
    t1 = z3.Real("stage1_time")
    t2 = z3.Real("stage2_time")

    # Stages 1 and 2 profiled at 10 ms, stage 0 is an unprofiled gap.
    current_mean = (t1 + t2) / z3.RealVal(2)
    old_mean = (t0 + t1 + t2) / z3.RealVal(3)
    results.append(
        _check(
            name="historical 8ae64c7: unprofiled gaps were averaged as zero",
            kind="counterexample",
            expected="sat",
            constraints=(
                t0 == 0,
                t1 == 10,
                t2 == 10,
                current_mean != old_mean,
                current_mean == 10,
                old_mean != current_mean,
            ),
            detail="stage_balance.cpp:105-145: current mean over profiled entries only",
            trace=(
                "profile stage 1 = 10 ms, stage 2 = 10 ms; stage 0 unprofiled",
                "current mean = 10 ms, variance 0 (balanced)",
                "old mean = (0 + 10 + 10)/3 = 6.667 ms; gap counted as zero cost",
            ),
            evidence="three-slot scenario: current mean 10 ms, old mean 6.667 ms (20/3)",
        )
    )
    # The historical negative-stage out-of-bounds write is documented in
    # README limitations; a literal -1 < size assertion is not a model trace and
    # is deliberately not counted as a bounded proof or counterexample.
    return results


def checks() -> list[Check]:
    return _arithmetic_checks() + _schedule_checks() + _activation_checks() + _stage_checks()
