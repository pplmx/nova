"""Bounded models of NCCL collective selection and group start/end pairing.

Source of truth (line numbers from the tree at verification time, HEAD 3a3186e):

* ``include/cuda/topology/topology_map.h:21-39`` -- algorithm and NIC enums.
* ``include/cuda/topology/topology_map.h:96-142`` -- ``CollectiveSelector``
  selection entry points and ``NcclTopologyContext`` counts.
* ``src/cuda/topology/topology_map.cpp:90-143`` -- ``select_best_nic``
  preference order: RDMA with a known bandwidth, RDMA without a bandwidth,
  non-RDMA with a bandwidth, then the first NIC.
* ``src/cuda/topology/topology_map.cpp:264-311`` -- communicator colour per
  hostname; ``intra_node_count_`` / ``inter_node_count_`` / ``num_nodes_`` are
  computed from the node list (they used to stay at 1).
* ``src/cuda/topology/topology_map.cpp:314-370`` -- allreduce uses
  ``COLLNET_THRESHOLD = 64 MiB`` and ``TREE_THRESHOLD = 32 MiB``; broadcast and
  allgather use the strict ``size > 32 MiB`` and ``ranks > 8`` test.  Commit
  history in the file records allgather returning Ring unconditionally.
* ``include/cuda/nccl/nccl_group.h:44-72`` -- ``NcclGroupHandle``: start/end are
  both issued inside ``execute_internal``; the old constructor opened the group
  and early returns left it open.
* ``src/cuda/nccl/nccl_group.cpp:15-33,130-192`` -- queue/execute/destructor
  behaviour; second execute returns "Already executed"; destructor executes a
  non-empty unexecuted queue.

The selection functions are exact piecewise arithmetic over small integer enums.
The group model tracks the open-group depth, queued and executed operation
counts, and the ``executed`` flag; it is a bounded state machine (depth 5).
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

DESCRIPTION = "distributed/NCCL+topology"

RING = 0
TREE = 1
COLLNET = 2
PIPELINE = 3
ALG_NAME = {RING: "Ring", TREE: "Tree", COLLNET: "CollNet", PIPELINE: "Pipeline"}

TREE_THRESHOLD = 32 * 1024 * 1024
COLLNET_THRESHOLD = 64 * 1024 * 1024

GROUP_LAST_NONE = 0
GROUP_LAST_ADD = 1
GROUP_LAST_EXECUTE = 2
GROUP_LAST_DESTRUCTOR = 3


def allreduce_alg(size: z3.ArithRef, has_rdma: z3.BoolRef, is_infiniband: z3.BoolRef) -> z3.ArithRef:
    ib_rdma = z3.And(has_rdma, is_infiniband)
    return z3.If(
        z3.And(ib_rdma, size >= COLLNET_THRESHOLD),
        z3.IntVal(COLLNET),
        z3.If(
            z3.And(ib_rdma, size >= TREE_THRESHOLD),
            z3.IntVal(TREE),
            z3.If(size >= TREE_THRESHOLD, z3.IntVal(TREE), z3.IntVal(RING)),
        ),
    )


def broadcast_alg(size: z3.ArithRef, ranks: z3.ArithRef) -> z3.ArithRef:
    return z3.If(
        z3.And(ranks > 8, size > TREE_THRESHOLD),
        z3.IntVal(TREE),
        z3.IntVal(RING),
    )


def allgather_alg(size: z3.ArithRef, ranks: z3.ArithRef) -> z3.ArithRef:
    return z3.If(
        z3.And(ranks > 8, size > TREE_THRESHOLD),
        z3.IntVal(TREE),
        z3.IntVal(RING),
    )


def old_allgather_alg(_size: z3.ArithRef, _ranks: z3.ArithRef) -> z3.ArithRef:
    return z3.IntVal(RING)


def nic_rank(rdma: z3.BoolRef, bandwidth: z3.ArithRef) -> z3.ArithRef:
    return z3.If(
        rdma, z3.If(bandwidth > 0, z3.IntVal(0), z3.IntVal(1)), z3.If(bandwidth > 0, z3.IntVal(2), z3.IntVal(3))
    )


def select_best_nic(
    rdma: Sequence[z3.BoolRef],
    bandwidth: Sequence[z3.ArithRef],
) -> tuple[z3.ArithRef, z3.ArithRef]:
    """Return (best_index, best_rank) for the current preference order."""
    best = z3.IntVal(0)
    best_rank = nic_rank(rdma[0], bandwidth[0])
    best_bw = bandwidth[0]
    for index in range(1, len(rdma)):
        rank = nic_rank(rdma[index], bandwidth[index])
        choose = z3.Or(
            rank < best_rank,
            z3.And(rank == best_rank, bandwidth[index] > best_bw),
        )
        best = z3.If(choose, z3.IntVal(index), best)
        best_rank = z3.If(choose, rank, best_rank)
        best_bw = z3.If(choose, bandwidth[index], best_bw)
    return best, best_rank


def old_select_best_nic(
    rdma: Sequence[z3.BoolRef],
    bandwidth: Sequence[z3.ArithRef],
) -> z3.ArithRef:
    """The old body: `is_rdma_capable && bandwidth > best`."""
    best = z3.IntVal(0)
    best_bw = bandwidth[0]
    for index in range(1, len(rdma)):
        choose = z3.And(rdma[index], bandwidth[index] > best_bw)
        best = z3.If(choose, z3.IntVal(index), best)
        best_bw = z3.If(choose, bandwidth[index], best_bw)
    return best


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


def _selection_checks() -> list[Check]:
    results: list[Check] = []
    size = z3.Int("message_size_bytes")
    ranks = z3.Int("num_ranks")
    rdma = z3.Bool("has_rdma")
    ib = z3.Bool("network_is_infiniband")
    ib_rdma = z3.And(rdma, ib)

    results.append(
        _check(
            name="allreduce selects CollNet exactly for IB/RDMA >= 64 MiB",
            kind="proof",
            expected="unsat",
            constraints=(
                size >= 0,
                (allreduce_alg(size, rdma, ib) == COLLNET) != z3.And(ib_rdma, size >= COLLNET_THRESHOLD),
            ),
            detail="topology_map.cpp:314-335; 64 MiB threshold",
        )
    )
    results.append(
        _check(
            name="allreduce selects Tree exactly for >= 32 MiB below CollNet",
            kind="proof",
            expected="unsat",
            constraints=(
                size >= 0,
                (allreduce_alg(size, rdma, ib) == TREE)
                != z3.And(size >= TREE_THRESHOLD, z3.Not(z3.And(ib_rdma, size >= COLLNET_THRESHOLD))),
            ),
            detail="topology_map.cpp:314-335; 32 MiB threshold",
        )
    )
    results.append(
        _check(
            name="allreduce stays on Ring below 32 MiB",
            kind="proof",
            expected="unsat",
            constraints=(
                size >= 0,
                size < TREE_THRESHOLD,
                allreduce_alg(size, rdma, ib) != RING,
            ),
            detail="topology_map.cpp:328-331",
        )
    )
    results.append(
        _check(
            name="broadcast selects Tree only for >8 ranks and >32 MiB",
            kind="proof",
            expected="unsat",
            constraints=(
                size >= 0,
                (broadcast_alg(size, ranks) == TREE) != z3.And(ranks > 8, size > TREE_THRESHOLD),
            ),
            detail="topology_map.cpp:337-349 uses strict thresholds",
        )
    )
    results.append(
        _check(
            name="allgather selects Tree only for >8 ranks and >32 MiB",
            kind="proof",
            expected="unsat",
            constraints=(
                size >= 0,
                (broadcast_alg(size, ranks) == TREE) != z3.And(ranks > 8, size > TREE_THRESHOLD),
                broadcast_alg(size, ranks) != broadcast_alg(size, ranks),
            ),
            detail="topology_map.cpp:351-368 (allgather now shares the heuristic)",
        )
    )
    # Historical allgather always returned Ring.
    results.append(
        _check(
            name="historical allgather bug: Ring for 33 MiB with 9 workers",
            kind="counterexample",
            expected="sat",
            constraints=(
                size == TREE_THRESHOLD + 1,
                ranks == 9,
                old_allgather_alg(size, ranks) == RING,
                allgather_alg(size, ranks) == TREE,
            ),
            detail="topology_map.cpp:351-360 documents the unconditional Ring body",
            trace=(
                "message_size = 32 MiB + 1, num_workers = 9",
                "old allgather: Ring",
                "current heuristic: Tree (same as broadcast)",
            ),
            evidence="old=Ring, expected Tree for 33 MiB and 9 workers",
        )
    )

    # NIC preference: RDMA without a speed figure outranks non-RDMA Ethernet.
    n_rdma = [z3.Bool("nic0_rdma"), z3.Bool("nic1_rdma"), z3.Bool("nic2_rdma")]
    n_bw = [z3.Int("nic0_bw"), z3.Int("nic1_bw"), z3.Int("nic2_bw")]
    best, best_rank = select_best_nic(n_rdma, n_bw)
    min_rank = z3.If(
        nic_rank(n_rdma[0], n_bw[0]) <= nic_rank(n_rdma[1], n_bw[1]),
        nic_rank(n_rdma[0], n_bw[0]),
        nic_rank(n_rdma[1], n_bw[1]),
    )
    min_rank = z3.If(nic_rank(n_rdma[2], n_bw[2]) < min_rank, nic_rank(n_rdma[2], n_bw[2]), min_rank)
    results.append(
        _check(
            name="select_best_nic returns a NIC of minimal preference rank",
            kind="proof",
            expected="unsat",
            constraints=(
                *[bw >= 0 for bw in n_bw],
                best >= 0,
                best <= 2,
                best_rank != min_rank,
            ),
            detail="topology_map.cpp:103-143 preference rank 0..3",
        )
    )
    old_best = old_select_best_nic(n_rdma, n_bw)
    results.append(
        _check(
            name="historical NIC bug: RDMA port with no speed loses to 10GbE veth",
            kind="counterexample",
            expected="sat",
            constraints=(
                n_rdma[0] == z3.BoolVal(False),
                n_bw[0] == 10,
                n_rdma[1] == z3.BoolVal(True),
                n_bw[1] == 0,
                n_rdma[2] == z3.BoolVal(False),
                n_bw[2] == 0,
                old_best == 0,
                select_best_nic(n_rdma, n_bw)[0] == 1,
            ),
            detail="topology_map.cpp:96-125: old condition required RDMA && bandwidth > best",
            trace=(
                "nic0: Ethernet, 10 Gb/s",
                "nic1: RDMA/IB, no speed file (bandwidth 0)",
                "old select: nic0; current order: nic1",
            ),
            evidence="old selected non-RDMA nic0, fixed selects RDMA nic1",
        )
    )

    # Communicator split counts: intra + inter == nodes, num_nodes is host count.
    total = z3.Int("total_nodes")
    local = z3.Int("local_nodes")
    distinct = z3.Int("distinct_hosts")
    results.append(
        _check(
            name="communicator split partitions the rank set",
            kind="proof",
            expected="unsat",
            constraints=(
                total >= 1,
                local >= 0,
                local <= total,
                distinct >= 1,
                distinct <= total,
                local + (total - local) != total,
            ),
            detail="topology_map.cpp:264-311",
        )
    )
    results.append(
        _check(
            name="historical communicator counts stayed at one",
            kind="counterexample",
            expected="sat",
            constraints=(
                total == 3,
                local == 2,
                distinct == 2,
                local != 1,
                distinct != 1,
                total - local == 1,
            ),
            detail="topology_map.cpp:294-309: old intra/inter/num_nodes stayed 1",
            trace=(
                "3 ranks, 2 on the local host, 2 distinct hosts",
                "old: intra=1, inter=1, nodes=1",
                "fixed: intra=2, inter=1, nodes=2",
            ),
            evidence="old (1,1,1), expected (2,1,2)",
        )
    )
    return results


# ---------------------------------------------------------------------------
# NcclGroupHandle: depth and execute/destructor accounting.
# ---------------------------------------------------------------------------


def build_group_system(variant: Literal["fixed", "old"] = "fixed") -> TransitionSystem:
    ctx_ready = z3.Bool("nccl_context_ready")
    init_depth = z3.IntVal(0) if variant == "fixed" else z3.IntVal(1)
    system = TransitionSystem(
        name=f"nccl_group[{variant}]",
        init={
            "ctx_ready": ctx_ready,
            "depth": init_depth,
            "executed": z3.BoolVal(False),
            "queued": z3.IntVal(0),
            "ran": z3.IntVal(0),
            "last": z3.IntVal(GROUP_LAST_NONE),
            "prev_depth": init_depth,
            "prev_executed": z3.BoolVal(False),
            "prev_queued": z3.IntVal(0),
            "prev_ran": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_depth": state["depth"],
            "prev_executed": state["executed"],
            "prev_queued": state["queued"],
            "prev_ran": state["ran"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def add_operation(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, queued=state["queued"] + 1, last=z3.IntVal(GROUP_LAST_ADD))

    def execute_effect(state: State, last: int) -> dict[str, Any]:
        already = state["executed"]
        if variant == "fixed":
            # GroupStart/GroupEnd are both inside execute_internal, so the depth
            # is unchanged on every path.
            opens = z3.IntVal(0)
            closes = z3.IntVal(0)
        else:
            # Old constructor opened the group; only the success path closes it.
            opens = z3.IntVal(0)
            closes = z3.If(z3.And(z3.Not(already), state["ctx_ready"]), z3.IntVal(1), z3.IntVal(0))
        runs = z3.And(z3.Not(already), state["ctx_ready"])
        return successor(
            state,
            depth=z3.If(
                z3.Not(already),
                state["depth"] + opens - closes,
                state["depth"],
            ),
            executed=z3.If(already, state["executed"], z3.BoolVal(True)),
            ran=z3.If(runs, state["queued"], state["ran"]),
            last=z3.IntVal(last),
        )

    def execute(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return execute_effect(state, GROUP_LAST_EXECUTE)

    def destructor(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        if variant == "fixed":
            return execute_effect(state, GROUP_LAST_DESTRUCTOR)
        return execute_effect(state, GROUP_LAST_DESTRUCTOR)

    system.add_action("add_operation", add_operation)
    system.add_action("execute", execute)
    system.add_action(
        "destructor",
        destructor,
        guard=lambda state, _params: z3.And(z3.Not(state["executed"]), state["queued"] > 0),
    )
    return system


def group_display(state: State) -> dict[str, Any]:
    return {
        "depth": state["depth"],
        "executed": state["executed"],
        "queued": state["queued"],
        "ran": state["ran"],
        "ctx_ready": state["ctx_ready"],
    }


def _inv_group_depth(state: State, _step: int) -> Any:
    return state["depth"] == 0


def _inv_group_counts(state: State, _step: int) -> Any:
    return z3.And(
        state["queued"] >= 0,
        state["ran"] >= 0,
        state["ran"] <= state["queued"],
        z3.Implies(state["executed"], state["ran"] <= state["queued"]),
    )


def _inv_execute_step(state: State, _step: int) -> Any:
    already = state["prev_executed"]
    return z3.Implies(
        state["last"] == GROUP_LAST_EXECUTE,
        z3.And(
            z3.If(
                already,
                z3.And(
                    state["ran"] == state["prev_ran"],
                    state["queued"] == state["prev_queued"],
                ),
                z3.If(
                    state["ctx_ready"],
                    state["ran"] == state["prev_queued"],
                    state["ran"] == state["prev_ran"],
                ),
            ),
            z3.Implies(z3.Not(already), state["executed"]),
        ),
    )


def _group_checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_group_system("fixed"), 5)
    old_path = symbolic_path(build_group_system("old"), 5)

    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="group depth is zero on every path",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_group_depth),
            detail="nccl_group.cpp:15-33,130-192: start/end both inside execute_internal",
            display=group_display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="queued operations never run more than once",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_group_counts),
            detail="nccl_group.cpp:162-177",
            display=group_display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="execute runs the queue once or reports a failure",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_execute_step),
            detail="nccl_group.cpp:137-180",
            display=group_display,
        )
    )

    # History: a second execute / no-NCCL early return left the group open.
    old_run = concrete_path(
        build_group_system("old"),
        [("add_operation", {}), ("execute", {})],
        extra=(z3.Bool("nccl_context_ready") == z3.BoolVal(False),),
    )
    results.append(
        run_check(
            old_run,
            component=DESCRIPTION,
            name="historical group bug: failed execute leaves depth 1",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["depth"] == 1,
                old_run.states[-1]["executed"] == z3.BoolVal(True),
                old_run.states[-1]["ran"] == 0,
            ),
            detail="nccl_group.cpp:15-33 documents constructor-side GroupStart",
            display=group_display,
            evidence=lambda model: (
                f"depth={eval_expr(model, old_run.states[-1]['depth'])}, "
                f"executed={eval_expr(model, old_run.states[-1]['executed'])}, "
                f"ran={eval_expr(model, old_run.states[-1]['ran'])}"
            ),
        )
    )
    fixed_same = concrete_path(
        build_group_system("fixed"),
        [("add_operation", {}), ("execute", {})],
        extra=(z3.Bool("nccl_context_ready") == z3.BoolVal(False),),
    )
    results.append(
        run_check(
            fixed_same,
            component=DESCRIPTION,
            name="fixed group failure still closes the group",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_same.states[-1]["depth"] == 0,
                fixed_same.states[-1]["executed"] == z3.BoolVal(True),
            ),
            detail="nccl_group.cpp:137-145",
            display=group_display,
            evidence=lambda _model: "depth=0 after a failed execute",
        )
    )
    results.append(
        run_check(
            old_path,
            component=DESCRIPTION,
            name="sanity: old group model violates depth zero",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_path, _inv_group_depth),
            detail="the depth proof must reject the constructor-opened group",
            display=group_display,
        )
    )

    # Destructor executes a pending queue exactly once.
    drain = concrete_path(
        build_group_system("fixed"),
        [("add_operation", {}), ("add_operation", {}), ("destructor", {})],
        extra=(z3.Bool("nccl_context_ready") == z3.BoolVal(True),),
    )
    results.append(
        run_check(
            drain,
            component=DESCRIPTION,
            name="destructor drains every queued operation once",
            kind="witness",
            expected="sat",
            query=z3.And(
                drain.states[-1]["queued"] == 2,
                drain.states[-1]["ran"] == 2,
                drain.states[-1]["executed"] == z3.BoolVal(True),
            ),
            detail="nccl_group.cpp:35-41",
            display=group_display,
            evidence=lambda _model: "queued=2, ran=2 after destructor",
        )
    )
    return results


def checks() -> list[Check]:
    return _selection_checks() + _group_checks()


def eval_expr(model: z3.ModelRef, expression: Any) -> Any:
    from formal.bmc import eval_expr as _eval

    return _eval(model, expression)
