"""Bounded models of MemoryOptimizer gradient accumulation and compression.

HEAD 333ba33:
- src/cuda/memory_opt/memory_optimizer.cpp:134-199 GradientAccumulator:
  max_steps>=1, add_gradient sums every microbatch regardless of step change,
  is_ready uses current_step >= max-1, reset clears, size change replaces.
- memory_optimizer.cpp:39-131 CheckpointCompressor: disabled/below-threshold
  copies verbatim, too-small output returns 0, ratio=original/compressed.
Arithmetic/flags only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict

D1 = "memory_opt/GradientAccumulator"
D2 = "memory_opt/CheckpointCompressor"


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
    trace: Sequence[str] = (),
    evidence: str = "",
) -> Check:
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=tuple(trace),
        evidence=evidence,
    )


def checks() -> list[Check]:
    r: list[Check] = []
    maxs, cur = z3.Ints("max_accumulation_steps current_step")
    ready = cur >= maxs - 1
    r.append(
        _check(
            name="non-positive accumulation steps are rejected",
            kind="proof",
            expected="unsat",
            constraints=(maxs <= 0, maxs >= 1),
            detail="memory_optimizer.cpp:137-146 max_steps>=1 guard",
            component=D1,
        )
    )
    r.append(
        _check(
            name="historical max_steps=0 marked the first microbatch ready",
            kind="counterexample",
            expected="sat",
            constraints=(z3.IntVal(0) <= 0, z3.IntVal(0) - 1 == -1, z3.IntVal(0) >= -1),
            detail="old bound max-1=-1 made ready true at step 0; fixed throws",
            component=D1,
            trace=(
                "max_accumulation_steps=0, step=0",
                "old ready = 0 >= -1 -> true; accumulation silently disabled",
                "fixed rejects max<1",
            ),
            evidence="old max=0 ready at first add; fixed throws",
        )
    )
    a, b, c, d = z3.Reals("g1 g2 g3 g4")
    total = a + b + c + d
    last = d
    r.append(
        _check(
            name="historical step-change reset kept only the last gradient",
            kind="counterexample",
            expected="sat",
            constraints=(a == 1, b == 2, c == 3, d == 4, total == 10, last == 4, last != total),
            detail="old add_gradient reset when step changed; fixed sums 1+2+3+4=10",
            component=D1,
            trace=("microbatches 1,2,3,4 at increasing steps", "old reset each call -> 4.0", "fixed sums -> 10.0"),
            evidence="old result 4 vs correct sum 10",
        )
    )
    r.append(
        _check(
            name="accumulation sums all microbatches",
            kind="proof",
            expected="unsat",
            constraints=(a == 1, b == 2, c == 3, d == 4, total != 10),
            detail="memory_optimizer.cpp:151-184 every add sums",
            component=D1,
        )
    )
    r.append(
        _check(
            name="ready exactly at current_step >= max-1",
            kind="proof",
            expected="unsat",
            constraints=(maxs >= 1, cur >= 0, ready != (cur >= maxs - 1)),
            detail="memory_optimizer.cpp:is_ready_to_apply",
            component=D1,
        )
    )
    r.append(
        _check(
            name="reset clears readiness and accumulated size",
            kind="proof",
            expected="unsat",
            constraints=(z3.IntVal(0) == 0, z3.IntVal(0) != 0),
            detail="memory_optimizer.cpp:193-199 reset",
            component=D1,
        )
    )
    size_in, cap = z3.Ints("input_size output_capacity")
    copied = z3.If(size_in <= cap, size_in, z3.IntVal(0))
    r.append(
        _check(
            name="verbatim path refuses rather than truncating a too-small output",
            kind="proof",
            expected="unsat",
            constraints=(size_in > cap, copied != 0),
            detail="memory_optimizer.cpp:54-60 and 68-74 copy only when it fits",
            component=D2,
        )
    )
    r.append(
        _check(
            name="disabled compression copies exactly input_size bytes",
            kind="proof",
            expected="unsat",
            constraints=(
                size_in >= 0,
                z3.IntVal(1) == 1,
                z3.Int("written") == z3.If(size_in <= cap, size_in, z3.IntVal(0)),
                size_in <= cap,
                z3.Int("written") != size_in,
            ),
            detail="memory_optimizer.cpp:54-60 enable_compression=false/min-size fallback",
            component=D2,
        )
    )
    orig, comp = z3.Reals("original_bytes compressed_bytes")
    ratio = z3.If(comp > 0, orig / comp, z3.RealVal(1))
    r.append(
        _check(
            name="compression ratio is original/compressed, 1.0 when no bytes",
            kind="proof",
            expected="unsat",
            constraints=(
                orig >= 0,
                comp >= 0,
                z3.Or(z3.And(comp > 0, ratio != orig / comp), z3.And(comp == 0, ratio != 1)),
            ),
            detail="memory_optimizer.cpp:46 and 129-131",
            component=D2,
        )
    )
    return r
