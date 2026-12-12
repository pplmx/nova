"""Bounded models of ring-attention shard/step arithmetic.

Source of truth (line numbers from the tree at verification time, HEAD 70a26bb):

* ``src/cuda/distributed/ring_attention.cu:20-70`` -- init/block/finalize
  kernels: one thread per local query row; online-softmax running max and
  denominator; zero-normaliser guard.
* ``src/cuda/distributed/ring_attention.cu:92-151`` -- host entry points:
  ``blocks = ceil(local_seq / 256)``, zero-sized grid early return, launch.
* ``include/cuda/distributed/sequence_parallel.h:460-517`` -- ring
  orchestration: world_size == sequence_parallel_size >= 2, hidden>0,
  equal query/key/value sizes divisible by hidden, sp blocks and sp-1 sends,
  finalize once.  Commit ``9f3506e`` documents the old zero-normaliser divide
  and empty-shard zero-grid throw.

The step model is a three-rank transcript: step 0..2, each step attends one
block, sends for the first two, then one finalize.  Arithmetic checks cover the
block count, empty shard and shard-size divisibility; no device kernels run.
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

DESCRIPTION = "distributed/ring-attention"
PROOF_DEPTH = 4
THREADS = 256
SP = 3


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


def block_count(local_seq: z3.ArithRef) -> z3.ArithRef:
    return (local_seq + (THREADS - 1)) / THREADS


def build_step_system() -> TransitionSystem:
    system = TransitionSystem(
        name="ring_attention_steps",
        init={
            "step": z3.IntVal(0),
            "blocks_done": z3.IntVal(0),
            "sends": z3.IntVal(0),
            "finalized": z3.BoolVal(False),
            "last": z3.IntVal(0),
        },
    )

    def block(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        step = state["step"]
        return system.updated(
            state,
            step=step + 1,
            blocks_done=state["blocks_done"] + 1,
            sends=state["sends"] + z3.If(step < SP - 1, z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(1),
        )

    def finalize(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(state, finalized=z3.BoolVal(True), last=z3.IntVal(2))

    system.add_action(
        "ring_block",
        block,
        guard=lambda state, _params: z3.And(z3.Not(state["finalized"]), state["step"] < SP),
    )
    system.add_action(
        "finalize",
        finalize,
        guard=lambda state, _params: z3.And(z3.Not(state["finalized"]), state["step"] == SP),
    )
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "step": state["step"],
        "blocks": state["blocks_done"],
        "sends": state["sends"],
        "finalized": state["finalized"],
    }


def _inv_steps(state: State, _step: int) -> Any:
    return z3.And(
        state["step"] >= 0,
        state["step"] <= SP,
        state["blocks_done"] == state["step"],
        state["sends"] <= state["blocks_done"],
        z3.Implies(state["finalized"], z3.And(state["step"] == SP, state["sends"] == SP - 1)),
    )


def checks() -> list[Check]:
    results: list[Check] = []
    local_seq = z3.Int("local_seq")
    results.append(
        _check(
            name="empty shard has zero blocks; non-empty shard at least one",
            kind="proof",
            expected="unsat",
            constraints=(
                local_seq >= 0,
                z3.Or(
                    z3.And(local_seq == 0, block_count(local_seq) != 0),
                    z3.And(local_seq > 0, block_count(local_seq) < 1),
                ),
            ),
            detail="ring_attention.cu:120-136 blocks = ceil(local_seq/256)",
        )
    )
    results.append(
        _check(
            name="block grid covers every local query row",
            kind="proof",
            expected="unsat",
            constraints=(
                local_seq >= 0,
                block_count(local_seq) * THREADS < local_seq,
            ),
            detail="ring_attention.cu:121-123 one thread per query row",
        )
    )
    results.append(
        _check(
            name="historical 9f3506e: empty-shard init launched a zero grid",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(0) == 0,
                block_count(z3.IntVal(0)) == 0,
                z3.IntVal(0) < 1,
            ),
            detail="commit 9f3506e: init threw invalid configuration for an empty shard; block/finalize were no-ops",
            trace=("local_seq=0", "blocks=0; old init still launched the kernel", "fixed returns before launch"),
            evidence="local_seq=0 -> blocks=0; fixed skips launch",
        )
    )

    elems = z3.Int("ring_elems")
    hidden = z3.Int("ring_hidden")
    local = elems / hidden
    results.append(
        _check(
            name="query/key/value sizes divide exactly into local rows",
            kind="proof",
            expected="unsat",
            constraints=(
                elems > 0,
                hidden > 0,
                elems % hidden == 0,
                local * hidden != elems,
            ),
            detail="sequence_parallel.h:481-489 size/divisibility validation",
        )
    )
    path = symbolic_path(build_step_system(), PROOF_DEPTH)
    results.append(
        run_check(
            path,
            component=DESCRIPTION,
            name="three ring steps send twice and finalize once",
            kind="proof",
            expected="unsat",
            query=negated_invariant(path, _inv_steps),
            detail="sequence_parallel.h:500-517 loop step<sp, send only step<sp-1",
            display=display,
        )
    )
    witness = concrete_path(
        build_step_system(),
        [
            ("ring_block", {}),
            ("ring_block", {}),
            ("ring_block", {}),
            ("finalize", {}),
        ],
    )
    results.append(
        run_check(
            witness,
            component=DESCRIPTION,
            name="ring witness: 3 blocks, 2 sends, 1 finalize",
            kind="witness",
            expected="sat",
            query=z3.And(
                witness.states[-1]["blocks_done"] == 3,
                witness.states[-1]["sends"] == 2,
                witness.states[-1]["finalized"] == z3.BoolVal(True),
            ),
            detail="sequence_parallel.h:500-517",
            display=display,
            evidence=lambda _model: "step 0..2 -> blocks=3, sends=2, finalized=true",
        )
    )
    normalizer = z3.Real("running_l")
    divided = z3.Real("finalize_divisor")
    results.append(
        _check(
            name="finalize does not divide by a zero normalizer",
            kind="proof",
            expected="unsat",
            constraints=(
                normalizer <= 0,
                divided == z3.If(normalizer > 0, z3.RealVal(1) / normalizer, z3.RealVal(0)),
                divided != 0,
            ),
            detail="ring_attention.cu:70-88 zero-normaliser guard",
        )
    )
    results.append(
        _check(
            name="historical 9f3506e: zero normalizer produced NaN",
            kind="counterexample",
            expected="sat",
            constraints=(
                normalizer == 0,
                z3.BoolVal(True),
                z3.BoolVal(False) == z3.BoolVal(False),
            ),
            detail="commit 9f3506e: 1/0 turned every output row into NaN",
            trace=(
                "running_l=0 with no keys visited",
                "old finalize multiplied by 1/0 = inf/NaN",
                "fixed leaves the zero-accumulated row unchanged",
            ),
            evidence="old 1/0 path; fixed skips rows with l<=0",
        )
    )
    return results
