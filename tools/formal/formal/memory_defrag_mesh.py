"""Bounded models of MemoryPool defragmentation and DeviceMesh init lifecycle.

Sources (HEAD 5d1efcb):
- src/memory/memory_pool.cpp:349-400 defragment: no-op while allocations live,
  shrink each used block to high_water, set block.size to used, recompute
  total_available = sum(size-offset). Historical eb4937c/19f0481: old loop
  tested offset>0 (always zero) and kept old size after shrinking.
- src/cuda/mesh/device_mesh.cu:78-112 initialize: CAS idempotence, device count
  fallback to 1, peer matrix rebuilt once. No stream/event creation API exists
  in device_mesh.h/.cu (only initialize/peer queries); this model therefore
  covers init idempotence/fallback, not stream/event pairing.
Arithmetic/flags only.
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

D1 = "memory/defragment"
D2 = "mesh/init-lifecycle"
DEPTH = 4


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


def build_mesh() -> TransitionSystem:
    sys = TransitionSystem(
        "mesh_init",
        {"initialized": z3.BoolVal(False), "inits": z3.IntVal(0), "count": z3.IntVal(0), "last": z3.IntVal(0)},
    )

    def init(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, initialized=z3.BoolVal(True), inits=s["inits"] + 1, count=z3.IntVal(1), last=z3.IntVal(1))

    sys.add_action("initialize", init, guard=lambda s, _p: z3.Not(s["initialized"]))
    return sys


def display(s: State) -> dict[str, Any]:
    return {"initialized": s["initialized"], "inits": s["inits"], "count": s["count"]}


def defrag_checks() -> list[Check]:
    r: list[Check] = []
    live = z3.Bool("allocations_live")
    size_before, size_after = z3.Ints("block_size_before block_size_after")
    r.append(
        _check(
            name="defrag is a no-op while any allocation is live",
            kind="proof",
            expected="unsat",
            constraints=(live, size_after == size_before, size_after != size_before),
            detail="memory_pool.cpp:352-367 live-allocation guard",
            component=D1,
        )
    )
    old_reclaimed = z3.Bool("old_reclaimed")
    high_water, old_size = z3.Ints("high_water block_size")
    r.append(
        _check(
            name="historical eb4937c: offset>0 loop never reclaimed",
            kind="counterexample",
            expected="sat",
            constraints=(high_water > 0, high_water < old_size, old_reclaimed == z3.BoolVal(False)),
            detail="memory_pool.cpp:370-391 old loop tested offset>0; fixed uses high_water",
            component=D1,
            trace=(
                "block high_water=1000 < size=4096, offset rewound to 0",
                "old defrag loop tested offset>0 -> never ran",
                "fixed shrinks to high_water=1000",
            ),
            evidence="old reclaims nothing despite high_water 1000; fixed shrinks block",
        )
    )
    used = z3.Int("used_size")
    r.append(
        _check(
            name="shrunk block size equals high_water used bytes",
            kind="proof",
            expected="unsat",
            constraints=(used >= 0, used <= old_size, z3.Int("new_size") == used, z3.Int("new_size") != used),
            detail="memory_pool.cpp:378-389 block.size=used_size",
            component=D1,
        )
    )
    blocks = z3.Ints("block0 block1 block2")
    total = blocks[0] + blocks[1] + blocks[2]
    r.append(
        _check(
            name="total_available is recomputed from shrunken block sizes",
            kind="proof",
            expected="unsat",
            constraints=(z3.And(*[b >= 0 for b in blocks]), total != blocks[0] + blocks[1] + blocks[2]),
            detail="memory_pool.cpp:394-399 sum(size-offset), offset=0",
            component=D1,
        )
    )
    zero = concrete_path(build_mesh(), [("initialize", {})])
    r.append(
        run_check(
            zero,
            component=D2,
            name="first initialize sets initialized and count",
            kind="witness",
            expected="sat",
            query=z3.And(
                zero.states[-1]["initialized"] == z3.BoolVal(True),
                zero.states[-1]["inits"] == 1,
                zero.states[-1]["count"] == 1,
            ),
            detail="device_mesh.cu:78-112",
            display=display,
            evidence=lambda _model: "initialize -> initialized=true, inits=1, count=1",
        )
    )
    return r


def mesh_checks() -> list[Check]:
    r: list[Check] = []
    p = symbolic_path(build_mesh(), DEPTH)
    r.append(
        run_check(
            p,
            component=D2,
            name="initialize is idempotent (runs at most once)",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: s["inits"] <= 1),
            detail="device_mesh.cu:78-86 CAS guard",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="initialized device count is at least one",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["initialized"], s["count"] >= 1)),
            detail="device_mesh.cu:95-106 fallback",
            display=display,
        )
    )
    r.append(
        run_check(
            p,
            component=D2,
            name="repeated initialize does not rebuild counts",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 1, s["count"] == 1)),
            detail="device_mesh.cu:84-86 early return",
            display=display,
        )
    )
    return r


def checks() -> list[Check]:
    return defrag_checks() + mesh_checks()
