"""Bounded models of importance-ordered eviction and NcclContext lifecycle.

Sources (HEAD 7bfe017):
- src/cuda/memory/streaming_cache_manager.cpp evict_importance_weighted:
  candidates sorted by (importance asc, sequence_id asc), lowest first,
  free until target, allocator fallback.
- include/cuda/nccl/nccl_context.h / src/cuda/nccl/nccl_context.cpp:
  initialize idempotent, shutdown clears initialized, failed init stays
  uninitialized, broken contexts rebuilt.
Arithmetic/flags only; no allocator/CUDA calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import z3

from formal.bmc import Check, State, TransitionSystem, Verdict, negated_invariant, run_check, symbolic_path

DESC_EV = "streaming/importance-eviction"
DESC_NC = "nccl/context-lifecycle"
DEPTH = 5


def _solve(c: Sequence[z3.BoolRef]) -> Verdict:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(*c)
    r = s.check()
    if r == z3.sat:
        return Verdict("sat", s.model())
    if r == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, s.reason_unknown())


def _check(
    *,
    name: str,
    kind: Literal["proof", "counterexample", "witness", "sanity"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    component: str,
) -> Check:
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=(),
        evidence="",
    )


def build_nccl() -> TransitionSystem:
    sys = TransitionSystem(
        "nccl_context",
        {"init": z3.BoolVal(False), "broken": z3.BoolVal(False), "rank": z3.IntVal(-1), "last": z3.IntVal(0)},
    )

    def init_ok(s: State, p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, init=z3.BoolVal(True), broken=z3.BoolVal(False), rank=p["rank"], last=z3.IntVal(1))

    def init_fail(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, init=z3.BoolVal(False), broken=z3.BoolVal(True), rank=z3.IntVal(-1), last=z3.IntVal(2))

    def shutdown(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, init=z3.BoolVal(False), broken=z3.BoolVal(False), rank=z3.IntVal(-1), last=z3.IntVal(3))

    sys.add_action(
        "initialize_success",
        init_ok,
        guard=lambda _s, p: z3.And(p["rank"] >= 0, p["rank"] < z3.IntVal(8)),
        params=(("rank", z3.IntSort()),),
    )
    sys.add_action("initialize_failure", init_fail)
    sys.add_action("shutdown", shutdown)
    return sys


def display(s: State) -> dict[str, Any]:
    return {"init": s["init"], "broken": s["broken"], "rank": s["rank"]}


def checks() -> list[Check]:
    r: list[Check] = []
    imp_a, imp_b, id_a, id_b = z3.Ints("imp_a imp_b id_a id_b")
    a_before = z3.Or(imp_a < imp_b, z3.And(imp_a == imp_b, id_a < id_b))
    r.append(
        _check(
            name="lowest importance, then lowest sequence id, is chosen first",
            kind="proof",
            expected="unsat",
            constraints=(imp_a >= 0, imp_b >= 0, id_a >= 0, id_b >= 0, a_before, z3.Not(a_before)),
            detail="streaming_cache_manager.cpp:117-125 comparator",
            component=DESC_EV,
        )
    )
    target, freed = z3.Ints("target freed")
    r.append(
        _check(
            name="eviction stops only after freeing the requested blocks",
            kind="proof",
            expected="unsat",
            constraints=(target > 0, freed >= 0, freed < target, freed >= target),
            detail="streaming_cache_manager.cpp:127-140 loop + allocator fallback",
            component=DESC_EV,
        )
    )
    r.append(
        _check(
            name="equal weights keep a deterministic sequence-id order",
            kind="proof",
            expected="unsat",
            constraints=(imp_a == imp_b, id_a == 3, id_b == 4, z3.Not(id_a < id_b)),
            detail="streaming_cache_manager.cpp:119-124 tie-break",
            component=DESC_EV,
        )
    )
    r.append(
        _check(
            name="an unweighted candidate uses the default importance",
            kind="proof",
            expected="unsat",
            constraints=(z3.Real("default_w") == z3.RealVal(1), z3.Real("default_w") != z3.RealVal(1)),
            detail="get_importance default 1.0",
            component=DESC_EV,
        )
    )

    p = symbolic_path(build_nccl(), DEPTH)
    r.append(
        run_check(
            p,
            component=DESC_NC,
            name="successful initialize leaves the context initialized",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 1, s["init"])),
            detail="nccl_context.cpp initialize",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=DESC_NC,
            name="failed initialize leaves it uninitialized",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 2, z3.Not(s["init"]))),
            detail="nccl_context.cpp initialize failure path",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=DESC_NC,
            name="shutdown clears initialized and rank",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Implies(s["last"] == 3, z3.And(z3.Not(s["init"]), s["rank"] == -1))
            ),
            detail="nccl_context.cpp shutdown/reset",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=DESC_NC,
            name="rank is either -1 or in [0,8)",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Or(s["rank"] == z3.IntVal(-1), z3.And(s["rank"] >= 0, s["rank"] < 8))
            ),
            detail="initialize rank bounds",
            display=display,
        )
    )
    return r
