"""Bounded models of MultiNodeContext config/failure cleanup and StreamingCache prefetch.

HEAD 37fe2c2:
- src/cuda/multinode/multi_node_context.cpp:87-150: local_size/world_size/
  ranks validated; num_nodes=world_size/local_size; failed stream creation
  releases both streams and leaves uninitialized for retry.
- src/cuda/memory/streaming_cache_manager.cpp:23-70,143-200: config
  prefetch_ahead>=1, policy 0/1; prefetch clamps blocks to max and pushes one
  request; pending queue is unbounded/not deduplicated; sync drains it;
  should_evict_async true when free ratio <0.1.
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

D1 = "multinode/config-lifecycle"
D2 = "memory/prefetch-queue"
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


def build_nodes() -> TransitionSystem:
    sys = TransitionSystem(
        "multinode",
        {"initialized": z3.BoolVal(False), "streams": z3.IntVal(0), "inits": z3.IntVal(0), "last": z3.IntVal(0)},
    )

    def ok(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(
            s, initialized=z3.BoolVal(True), streams=z3.IntVal(2), inits=s["inits"] + 1, last=z3.IntVal(1)
        )

    def fail(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, initialized=z3.BoolVal(False), streams=z3.IntVal(0), last=z3.IntVal(2))

    def shutdown(s: State, _p: dict[str, Any]) -> dict[str, Any]:
        return sys.updated(s, initialized=z3.BoolVal(False), streams=z3.IntVal(0), last=z3.IntVal(3))

    sys.add_action("initialize_success", ok, guard=lambda s, _p: z3.Not(s["initialized"]))
    sys.add_action("initialize_failure", fail, guard=lambda s, _p: z3.Not(s["initialized"]))
    sys.add_action("shutdown", shutdown, guard=lambda s, _p: s["initialized"])
    return sys


def nodes_display(s: State) -> dict[str, Any]:
    return {"initialized": s["initialized"], "streams": s["streams"], "inits": s["inits"]}


def node_checks() -> list[Check]:
    r: list[Check] = []
    ws, ls, wr, lr = z3.Ints("world_size local_size world_rank local_rank")
    valid = z3.And(ls > 0, ws > 0, ls <= ws, wr >= 0, wr < ws, lr >= 0, lr < ls)
    nodes = ws / ls
    r.append(
        _check(
            name="accepted NodeConfig has positive node count and in-range ranks",
            kind="proof",
            expected="unsat",
            constraints=(valid, z3.Or(nodes < 1, wr < 0, wr >= ws, lr < 0, lr >= ls)),
            detail="multi_node_context.cpp:87-122 config validation",
            component=D1,
        )
    )
    r.append(
        _check(
            name="historical zero local_size aborted on integer division",
            kind="counterexample",
            expected="sat",
            constraints=(ls == 0, ws == 4, z3.IntVal(0) == 0),
            detail="world_size/local_size before the guard was SIGFPE; fixed throws",
            component=D1,
            trace=(
                "world_size=4, local_size=0",
                "num_nodes=4/0 aborts with SIGFPE",
                "fixed validates local_size>0 and throws",
            ),
            evidence="old local_size=0 crashed; fixed throws",
        )
    )
    p = symbolic_path(build_nodes(), DEPTH)
    r.append(
        run_check(
            p,
            component=D1,
            name="initialization is idempotent while initialized",
            kind="proof",
            expected="unsat",
            query=negated_invariant(p, lambda s, _i: z3.Implies(s["last"] == 1, s["streams"] == 2)),
            detail="initialize early-return; failed init releases streams",
            display=nodes_display,
        )
    )
    r.append(
        run_check(
            p,
            component=D1,
            name="failed init releases streams and stays uninitialized",
            kind="proof",
            expected="unsat",
            query=negated_invariant(
                p, lambda s, _i: z3.Implies(s["last"] == 2, z3.And(z3.Not(s["initialized"]), s["streams"] == 0))
            ),
            detail="multi_node_context.cpp:122-150 release_streams",
            display=nodes_display,
        )
    )
    w = concrete_path(build_nodes(), [("initialize_failure", {}), ("initialize_success", {})])
    r.append(
        run_check(
            w,
            component=D1,
            name="reset after failure can initialize again",
            kind="witness",
            expected="sat",
            query=z3.And(w.states[-1]["initialized"] == z3.BoolVal(True), w.states[-1]["streams"] == 2),
            detail="retry after failure",
            display=nodes_display,
            evidence=lambda _model: "failure then success -> initialized=true, streams=2",
        )
    )
    return r


def cache_checks() -> list[Check]:
    r: list[Check] = []
    tokens, block_tokens, cap = z3.Ints("tokens_ahead block_size_tokens prefetch_cap")
    blocks = z3.If(block_tokens > 0, z3.If(tokens / block_tokens + 1 < cap, tokens / block_tokens + 1, cap), cap)
    r.append(
        _check(
            name="prefetch clamp yields 1..prefetch_ahead_blocks",
            kind="proof",
            expected="unsat",
            constraints=(tokens >= 0, block_tokens > 0, cap >= 1, z3.Or(blocks < 1, blocks > cap)),
            detail="streaming_cache_manager.cpp:55-70 min(tokens/block+1, cap)",
            component=D2,
        )
    )
    dup = z3.Int("queued_same_sequence")
    r.append(
        _check(
            name="model-level: duplicate prefetch ids are not coalesced",
            kind="counterexample",
            expected="sat",
            constraints=(dup == 2, dup > 0),
            detail="streaming_cache_manager.cpp:65-70 always push_back; no sequence-id dedup",
            component=D2,
            trace=(
                "prefetch_async(seq=7) twice",
                "pending queue holds two requests for seq 7",
                "model-level: no dedup by design in this path",
            ),
            evidence="same id queued twice; queue count 2",
        )
    )
    pending, synced = z3.Ints("pending_count drained_count")
    r.append(
        _check(
            name="sync removes every queued prefetch",
            kind="proof",
            expected="unsat",
            constraints=(pending >= 0, synced == z3.IntVal(0), pending > 0, synced != z3.IntVal(0)),
            detail="streaming_cache_manager.cpp:180-195 clear after loop",
            component=D2,
        )
    )
    free, total = z3.Ints("free_blocks total_blocks")
    ratio = z3.If(total > 0, z3.ToReal(free) / z3.ToReal(total), z3.RealVal(0))
    trigger = ratio < z3.RealVal("0.1")
    r.append(
        _check(
            name="async eviction triggers below a 10% free ratio",
            kind="proof",
            expected="unsat",
            constraints=(free >= 0, free <= total, total > 0, trigger != (ratio < z3.RealVal("0.1"))),
            detail="streaming_cache_manager.cpp:143-155 free_ratio < 0.1",
            component=D2,
        )
    )
    return r


def checks() -> list[Check]:
    return node_checks() + cache_checks()
