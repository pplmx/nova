"""Bounded Z3 models of BFS frontier/level and PageRank option contracts.

Source of truth (line numbers from the tree at verification time, HEAD ac9a567):

* ``src/cuda/graph/bfs.cu:180-247`` -- BFS working state: accumulated distances/
  visited plus a freshly discovered frontier, merge kernel, ``changed`` flag and
  ``current_level < n`` loop bound.  Commit ``2befaba`` documents the old loop
  that ran exactly one level and the old frontier/accumulator aliasing.
* ``src/cuda/graph/bfs.cu:249-260`` -- ``visited_count``/``max_distance`` count
  distances >= 0.
* ``include/cuda/graph/pagerank.h:16-56`` -- host/device ownership and
  ``rank_at``/``top_k`` bounds.
* ``src/cuda/graph/pagerank.cu:245-317`` -- option validation (damping in
  [0,1), tolerance > 0, max_iterations > 0), zero-vertex early return, and the
  ``iters_run < max_iterations`` convergence loop.  Commit ``2befaba`` documents
  the old delta-vs-itself bug that converged in one iteration; commit
  ``410385f`` documents the missing option validation; ``fd8c583`` the
  zero-vertex divide-by-n.

The BFS model is a bounded four-vertex path graph (0->1->2->3): a frontier
expansion discovers only unvisited neighbours at ``level+1``, a level step
folds the frontier into the accumulated state, and the loop stops when no new
vertex appears.  This mirrors the double-buffer/merge contract rather than the
GPU kernels.  PageRank checks are arithmetic over its option and iteration
counters; ranks themselves are not re-simulated.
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

DESCRIPTION = "graph/BFS+PageRank"
N = 4
PROOF_DEPTH = 10

BFS_LAST_NONE = 0
BFS_LAST_INIT = 1
BFS_LAST_EXPAND = 2
BFS_LAST_LEVEL = 3

BFSVariant = Literal["fixed", "old_one_level"]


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


def dist_at(state: State, index: Any) -> z3.ArithRef:
    return z3.If(
        index == 0,
        state["dist0"],
        z3.If(index == 1, state["dist1"], z3.If(index == 2, state["dist2"], state["dist3"])),
    )


def visited_count(state: State) -> z3.ArithRef:
    return z3.Sum([z3.If(state[f"dist{i}"] >= 0, z3.IntVal(1), z3.IntVal(0)) for i in range(N)])


def max_distance(state: State) -> z3.ArithRef:
    values = [state[f"dist{i}"] for i in range(N)]
    best = z3.IntVal(-1)
    for value in values:
        best = z3.If(value > best, value, best)
    return best


def build_bfs_system(variant: BFSVariant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"bfs_path4[{variant}]",
        init={
            "dist0": z3.IntVal(-1),
            "dist1": z3.IntVal(-1),
            "dist2": z3.IntVal(-1),
            "dist3": z3.IntVal(-1),
            "expanded0": z3.BoolVal(False),
            "expanded1": z3.BoolVal(False),
            "expanded2": z3.BoolVal(False),
            "expanded3": z3.BoolVal(False),
            "level": z3.IntVal(0),
            "changed": z3.BoolVal(False),
            "fell_off": z3.BoolVal(False),
            "discovered": z3.BoolVal(False),
            "halted": z3.BoolVal(False),
            "last": z3.IntVal(BFS_LAST_NONE),
        },
    )

    def init_source(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            dist0=z3.IntVal(0),
            changed=z3.BoolVal(True),
            level=z3.IntVal(0),
            halted=z3.BoolVal(False),
            last=z3.IntVal(BFS_LAST_INIT),
        )

    def expand(state: State, params: dict[str, Any]) -> dict[str, Any]:
        vertex = params["vertex"]
        level = state["level"]
        new_next = z3.And(vertex < N - 1, dist_at(state, vertex + 1) < 0)
        updates: dict[str, Any] = {
            "discovered": z3.If(new_next, z3.BoolVal(True), state["discovered"]),
            "last": z3.IntVal(BFS_LAST_EXPAND),
        }
        for i in range(N):
            updates[f"expanded{i}"] = z3.If(vertex == i, z3.BoolVal(True), state[f"expanded{i}"])
            updates[f"dist{i}"] = z3.If(
                z3.And(new_next, z3.IntVal(i) == vertex + 1),
                level + 1,
                state[f"dist{i}"],
            )
        return system.updated(state, **updates)

    def level_done(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        discovered = state["discovered"]
        if variant == "old_one_level":
            changed = z3.BoolVal(False)
            halted = z3.BoolVal(True)
        else:
            changed = discovered
            halted = z3.Not(discovered)
        return system.updated(
            state,
            changed=changed,
            halted=halted,
            discovered=z3.BoolVal(False),
            expanded0=z3.BoolVal(False),
            expanded1=z3.BoolVal(False),
            expanded2=z3.BoolVal(False),
            expanded3=z3.BoolVal(False),
            level=state["level"] + 1,
            last=z3.IntVal(BFS_LAST_LEVEL),
        )

    system.add_action(
        "init_source",
        init_source,
        guard=lambda state, _params: z3.And(*[state[f"dist{i}"] == -1 for i in range(N)]),
    )
    system.add_action(
        "expand",
        expand,
        guard=lambda state, params: z3.And(
            z3.Not(state["halted"]),
            state["changed"],
            state["level"] >= 0,
            state["level"] < N,
            params["vertex"] >= 0,
            params["vertex"] < N,
            z3.Or(
                *[
                    z3.And(
                        params["vertex"] == i,
                        state[f"dist{i}"] == state["level"],
                        z3.Not(state[f"expanded{i}"]),
                    )
                    for i in range(N)
                ]
            ),
        ),
        params=(("vertex", z3.IntSort()),),
    )
    system.add_action(
        "level_done",
        level_done,
        guard=lambda state, _params: z3.And(
            z3.Not(state["halted"]),
            state["changed"],
            z3.And(*[z3.Implies(state[f"dist{i}"] == state["level"], state[f"expanded{i}"]) for i in range(N)]),
        ),
    )
    return system


def bfs_display(state: State) -> dict[str, Any]:
    return {
        "dist": state["dist0"] * 1000 + state["dist1"] * 100 + state["dist2"] * 10 + state["dist3"],
        "level": state["level"],
        "changed": state["changed"],
        "halted": state["halted"],
        "visited": visited_count(state),
    }


def _inv_bfs_distances(state: State, _step: int) -> Any:
    clauses = []
    for i in range(N):
        clauses.append(z3.And(state[f"dist{i}"] >= -1, state[f"dist{i}"] <= N - 1))
    return z3.And(*clauses, visited_count(state) >= 0, visited_count(state) <= N)


def _inv_bfs_halted(state: State, _step: int) -> Any:
    return z3.Implies(
        state["halted"],
        z3.And(
            state["level"] <= N,
            z3.Not(state["changed"]),
            visited_count(state) == N,
            max_distance(state) == N - 1,
            state["dist0"] == 0,
            state["dist1"] == 1,
            state["dist2"] == 2,
            state["dist3"] == 3,
        ),
    )


def _bfs_checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_bfs_system("fixed"), PROOF_DEPTH)
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="BFS distances stay in [-1, n-1] and visited is bounded",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_bfs_distances),
            detail="bfs.cu:180-247 initialized -1, discoveries level+1",
            display=bfs_display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="BFS completes the four-level path before halting",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_bfs_halted),
            detail="bfs.cu:220-247 loop bound/merge",
            display=bfs_display,
        )
    )

    fixed_run = concrete_path(
        build_bfs_system("fixed"),
        [
            ("init_source", {}),
            ("expand", {"vertex": 0}),
            ("level_done", {}),
            ("expand", {"vertex": 1}),
            ("level_done", {}),
            ("expand", {"vertex": 2}),
            ("level_done", {}),
            ("expand", {"vertex": 3}),
            ("level_done", {}),
        ],
    )
    results.append(
        run_check(
            fixed_run,
            component=DESCRIPTION,
            name="BFS witness: path 0-1-2-3 gives distances 0/1/2/3",
            kind="witness",
            expected="sat",
            query=z3.And(
                fixed_run.states[-1]["halted"] == z3.BoolVal(True),
                fixed_run.states[-1]["dist0"] == 0,
                fixed_run.states[-1]["dist1"] == 1,
                fixed_run.states[-1]["dist2"] == 2,
                fixed_run.states[-1]["dist3"] == 3,
            ),
            detail="bfs.cu:180-260",
            display=bfs_display,
            evidence=lambda _model: "halted with distances 0,1,2,3 and visited_count=4",
        )
    )
    old_run = concrete_path(
        build_bfs_system("old_one_level"),
        [("init_source", {}), ("expand", {"vertex": 0}), ("level_done", {})],
    )
    results.append(
        run_check(
            old_run,
            component=DESCRIPTION,
            name="historical 2befaba: old BFS stops after level 1",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["halted"] == z3.BoolVal(True),
                old_run.states[-1]["level"] == 1,
                old_run.states[-1]["dist2"] == -1,
                old_run.states[-1]["dist3"] == -1,
                visited_count(old_run.states[-1]) == 2,
            ),
            detail="commit 2befaba: frontier_exists was set false and never set true again",
            display=bfs_display,
            evidence=lambda _model: "old BFS: level=1, visited=2, dist2/dist3=-1; fixed reaches level=3, visited=4",
        )
    )
    return results


# PageRank literal/option-formula rows were removed (AUDIT_4 G-01); the BFS
# path transition model is retained.
def checks() -> list[Check]:
    return _bfs_checks()
