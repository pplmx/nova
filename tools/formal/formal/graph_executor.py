"""Bounded models of the production GraphExecutor capture/execute lifecycle.

Source of truth (line numbers from the tree at verification time, HEAD e0ec26b):

* ``include/cuda/production/graph_executor.h:60-111`` -- state flags, parameter
  slots (``MAX_PARAMS = 64``), capture/instantiate/launch/update_param/reset.
* ``src/cuda/production/graph_executor.cu:75-120`` -- begin/end capture,
  instantiate and launch; commit ``f37d3cc`` made ``cleanup_exec()`` clear
  ``instantiated_`` so a recapture cannot leave a launchable flag over a null
  executable. Commit ``43e730d`` documents the historical graph leak and
  ``bc63bda`` the ignored parameter bound.
* ``src/cuda/production/graph_executor.cu:166-204`` -- reset and cleanup.
* ``src/cuda/production/graph_executor.cu:207-227`` -- ScopedCapture.

The model tracks graph/exec ownership counts, capture/instantiated flags,
parameter slot growth and reset/destructor cleanup.  It abstracts CUDA graph
handles as counted resources and does not model device capture, node callbacks
or GraphNode/ParameterNode objects.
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

DESCRIPTION = "production/GraphExecutor"
PROOF_DEPTH = 7
MAX_PARAMS = 64

LAST_NONE = 0
LAST_BEGIN = 1
LAST_END = 2
LAST_INSTANTIATE = 3
LAST_LAUNCH = 4
LAST_UPDATE = 5
LAST_RESET = 6
LAST_DESTROY = 7

Variant = Literal["fixed", "old_end", "old_param", "old_instantiated"]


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


def build_system(variant: Variant = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        name=f"graph_executor[{variant}]",
        init={
            "graph_live": z3.BoolVal(True),
            "exec_live": z3.BoolVal(False),
            "capturing": z3.BoolVal(False),
            "instantiated": z3.BoolVal(False),
            "params_count": z3.IntVal(0),
            "graphs_allocated": z3.IntVal(1),
            "graphs_freed": z3.IntVal(0),
            "execs_allocated": z3.IntVal(0),
            "execs_freed": z3.IntVal(0),
            "leaked_graphs": z3.IntVal(0),
            "last": z3.IntVal(LAST_NONE),
            "last_index": z3.IntVal(-1),
            "prev_graph_live": z3.BoolVal(True),
            "prev_exec_live": z3.BoolVal(False),
            "prev_capturing": z3.BoolVal(False),
            "prev_instantiated": z3.BoolVal(False),
            "prev_params_count": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_graph_live": state["graph_live"],
            "prev_exec_live": state["exec_live"],
            "prev_capturing": state["capturing"],
            "prev_instantiated": state["instantiated"],
            "prev_params_count": state["params_count"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def begin(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, capturing=z3.BoolVal(True), last=z3.IntVal(LAST_BEGIN))

    def end(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        had_graph = state["graph_live"]
        had_exec = state["exec_live"]
        if variant == "old_end":
            freed_graph = z3.IntVal(0)
            leaked = z3.If(had_graph, z3.IntVal(1), z3.IntVal(0))
        else:
            freed_graph = z3.If(had_graph, z3.IntVal(1), z3.IntVal(0))
            leaked = z3.IntVal(0)
        return successor(
            state,
            graph_live=z3.BoolVal(True),
            exec_live=z3.BoolVal(False),
            capturing=z3.BoolVal(False),
            instantiated=z3.If(variant == "old_instantiated", state["instantiated"], z3.BoolVal(False)),
            graphs_allocated=state["graphs_allocated"] + 1,
            graphs_freed=state["graphs_freed"] + freed_graph,
            execs_freed=state["execs_freed"] + z3.If(had_exec, z3.IntVal(1), z3.IntVal(0)),
            leaked_graphs=state["leaked_graphs"] + leaked,
            last=z3.IntVal(LAST_END),
        )

    def instantiate(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        had_exec = state["exec_live"]
        return successor(
            state,
            exec_live=z3.BoolVal(True),
            instantiated=z3.BoolVal(True),
            execs_allocated=state["execs_allocated"] + 1,
            execs_freed=state["execs_freed"] + z3.If(had_exec, z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(LAST_INSTANTIATE),
        )

    def launch(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(LAST_LAUNCH))

    def update_param(state: State, params: dict[str, Any]) -> dict[str, Any]:
        index = params["index"]
        if variant == "old_param":
            new_count = index + 1
        else:
            new_count = z3.If(state["params_count"] > index + 1, state["params_count"], index + 1)
        return successor(
            state,
            params_count=new_count,
            last=z3.IntVal(LAST_UPDATE),
            last_index=index,
        )

    def reset(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        had_exec = state["exec_live"]
        return successor(
            state,
            graph_live=z3.BoolVal(True),
            exec_live=z3.BoolVal(False),
            capturing=z3.BoolVal(False),
            instantiated=z3.BoolVal(False),
            params_count=z3.IntVal(0),
            graphs_allocated=state["graphs_allocated"] + 1,
            graphs_freed=state["graphs_freed"] + z3.If(state["graph_live"], z3.IntVal(1), z3.IntVal(0)),
            execs_freed=state["execs_freed"] + z3.If(had_exec, z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(LAST_RESET),
        )

    def destroy(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            graph_live=z3.BoolVal(False),
            exec_live=z3.BoolVal(False),
            capturing=z3.BoolVal(False),
            instantiated=z3.BoolVal(False),
            graphs_freed=state["graphs_freed"] + z3.If(state["graph_live"], z3.IntVal(1), z3.IntVal(0)),
            execs_freed=state["execs_freed"] + z3.If(state["exec_live"], z3.IntVal(1), z3.IntVal(0)),
            last=z3.IntVal(LAST_DESTROY),
        )

    system.add_action(
        "begin_capture",
        begin,
        guard=lambda state, _params: z3.And(state["graph_live"], z3.Not(state["capturing"])),
    )
    system.add_action("end_capture", end, guard=lambda state, _params: state["capturing"])
    system.add_action("instantiate", instantiate, guard=lambda state, _params: state["graph_live"])
    system.add_action(
        "launch",
        launch,
        # The C++ launch() checks instantiated_ only (graph_executor.cu:111-116).
        # Do not add exec_live here: that stronger guard would hide the historical
        # recapture defect the model must be able to replay.
        guard=lambda state, _params: state["instantiated"],
    )
    if variant == "old_param":
        system.add_action(
            "update_param",
            update_param,
            guard=lambda _state, params: params["index"] >= 0,
            params=(("index", z3.IntSort()),),
        )
    else:
        system.add_action(
            "update_param",
            update_param,
            guard=lambda _state, params: z3.And(params["index"] >= 0, params["index"] < MAX_PARAMS),
            params=(("index", z3.IntSort()),),
        )
    system.add_action("reset", reset)
    system.add_action(
        "destructor", destroy, guard=lambda state, _params: z3.Or(state["graph_live"], state["exec_live"])
    )
    return system


def display(state: State) -> dict[str, Any]:
    return {
        "graph": state["graph_live"],
        "exec": state["exec_live"],
        "capturing": state["capturing"],
        "instantiated": state["instantiated"],
        "params": state["params_count"],
        "leaked": state["leaked_graphs"],
    }


def _inv_resources(state: State, _step: int) -> Any:
    live_graphs = state["graphs_allocated"] - state["graphs_freed"] - state["leaked_graphs"]
    live_execs = state["execs_allocated"] - state["execs_freed"]
    return z3.And(
        state["graphs_allocated"] >= 0,
        state["graphs_freed"] >= 0,
        state["execs_allocated"] >= 0,
        state["execs_freed"] >= 0,
        state["leaked_graphs"] >= 0,
        live_graphs == z3.If(state["graph_live"], z3.IntVal(1), z3.IntVal(0)),
        live_execs == z3.If(state["exec_live"], z3.IntVal(1), z3.IntVal(0)),
        state["leaked_graphs"] == 0,
        z3.Implies(state["capturing"], state["graph_live"]),
        z3.Implies(state["instantiated"], z3.And(state["graph_live"], state["exec_live"])),
        z3.Implies(state["exec_live"], state["graph_live"]),
    )


def _inv_recapture(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_END,
        z3.And(
            state["graph_live"],
            z3.Not(state["exec_live"]),
            z3.Not(state["instantiated"]),
        ),
    )


def _inv_params(state: State, _step: int) -> Any:
    return z3.And(state["params_count"] >= 0, state["params_count"] <= MAX_PARAMS)


def _inv_update(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_UPDATE,
        z3.And(
            state["last_index"] >= 0,
            state["last_index"] < MAX_PARAMS,
            state["params_count"]
            == z3.If(
                state["prev_params_count"] > state["last_index"] + 1,
                state["prev_params_count"],
                state["last_index"] + 1,
            ),
        ),
    )


def _inv_reset(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == LAST_RESET,
        z3.And(
            state["graph_live"],
            z3.Not(state["exec_live"]),
            z3.Not(state["capturing"]),
            z3.Not(state["instantiated"]),
            state["params_count"] == 0,
        ),
    )


def checks() -> list[Check]:
    results: list[Check] = []
    fixed_path = symbolic_path(build_system("fixed"), PROOF_DEPTH)
    old_end_path = symbolic_path(build_system("old_end"), 3)
    old_param_path = symbolic_path(build_system("old_param"), 6)
    old_instantiated_path = symbolic_path(build_system("old_instantiated"), PROOF_DEPTH)

    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="graph/exec handle-count bookkeeping is consistent (abstraction)",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_resources),
            detail="graph_executor.cu:47-227 ownership flags/cleanup",
            display=display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="end_capture clears instantiated together with exec",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_recapture),
            detail="graph_executor.cu:91-92 cleanup_exec clears instantiated (f37d3cc)",
            display=display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="parameter slots stay within MAX_PARAMS",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_params),
            detail="graph_executor.h:60 + graph_executor.cu:139-151",
            display=display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="update_param grows the slot vector exactly to index+1",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_update),
            detail="graph_executor.cu:139-151",
            display=display,
        )
    )
    results.append(
        run_check(
            fixed_path,
            component=DESCRIPTION,
            name="reset clears flags/params and recreates the graph",
            kind="proof",
            expected="unsat",
            query=negated_invariant(fixed_path, _inv_reset),
            detail="graph_executor.cu:166-186",
            display=display,
        )
    )

    # Historical pre-f37d3cc: cleanup_exec cleared exec_ but not instantiated_.
    old_inst_run = concrete_path(
        build_system("old_instantiated"),
        [
            ("instantiate", {}),
            ("begin_capture", {}),
            ("end_capture", {}),
            ("launch", {}),
        ],
    )
    results.append(
        run_check(
            old_inst_run,
            component=DESCRIPTION,
            name="historical pre-f37d3cc: recapture leaves a launchable instantiated flag",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_inst_run.states[-1]["last"] == LAST_LAUNCH,
                old_inst_run.states[-1]["instantiated"] == z3.BoolVal(True),
                old_inst_run.states[-1]["exec_live"] == z3.BoolVal(False),
            ),
            detail="pre-f37d3cc left instantiated_ true with exec_ null; launch used null",
            display=display,
            evidence=lambda _model: (
                "old: instantiate->begin->end->launch reaches launch with exec=null; fixed end clears instantiated"
            ),
        )
    )

    # Historical 43e730d: second capture leaked the previous graph.
    old_end_run = concrete_path(
        build_system("old_end"),
        [("begin_capture", {}), ("end_capture", {})],
    )
    results.append(
        run_check(
            old_end_run,
            component=DESCRIPTION,
            name="historical 43e730d: end_capture leaks the previous graph",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_end_run.states[-1]["leaked_graphs"] == 1,
                old_end_run.states[-1]["graphs_freed"] == 0,
            ),
            detail="commit 43e730d: cudaStreamEndCapture overwrote graph_ without cleanup_graph()",
            display=display,
            evidence=lambda _model: "old begin/end: leaked_graphs=1, graphs_freed=0; fixed frees the previous graph",
        )
    )
    old_param_run = concrete_path(
        build_system("old_param"),
        [("update_param", {"index": 64})],
    )
    results.append(
        run_check(
            old_param_run,
            component=DESCRIPTION,
            name="historical bc63bda: update_param(64) grows past MAX_PARAMS",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_param_run.states[-1]["params_count"] == 65,
                old_param_run.states[-1]["last_index"] == 64,
            ),
            detail="commit bc63bda: the declared 64-slot bound was not consulted",
            display=display,
            evidence=lambda _model: "index 64 -> params_count=65 > MAX_PARAMS=64; fixed throws",
        )
    )

    lifecycle = concrete_path(
        build_system("fixed"),
        [
            ("begin_capture", {}),
            ("end_capture", {}),
            ("update_param", {"index": 3}),
            ("instantiate", {}),
            ("launch", {}),
            ("reset", {}),
            ("destructor", {}),
        ],
    )
    results.append(
        run_check(
            lifecycle,
            component=DESCRIPTION,
            name="capture/instantiate/launch/reset/destruct lifecycle witness",
            kind="witness",
            expected="sat",
            query=z3.And(
                lifecycle.states[-1]["graph_live"] == z3.BoolVal(False),
                lifecycle.states[-1]["exec_live"] == z3.BoolVal(False),
                lifecycle.states[-1]["leaked_graphs"] == 0,
                lifecycle.states[-1]["graphs_freed"] == lifecycle.states[-1]["graphs_allocated"],
                lifecycle.states[-1]["execs_freed"] == lifecycle.states[-1]["execs_allocated"],
            ),
            detail="graph_executor.cu:47-186, 199-204",
            display=display,
            evidence=lambda _model: (
                "after lifecycle/destructor: no live graph/exec, all allocated handles freed, leaked=0"
            ),
        )
    )
    results.append(
        run_check(
            old_end_path,
            component=DESCRIPTION,
            name="sanity: old capture end leaks a graph",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_end_path, _inv_resources),
            detail="the same ownership proof must reject the pre-43e730d end_capture",
            display=display,
        )
    )
    results.append(
        run_check(
            old_instantiated_path,
            component=DESCRIPTION,
            name="sanity: historical recapture state breaks the end-capture invariant",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_instantiated_path, _inv_recapture),
            detail="the fixed end-capture proof must reject the pre-f37d3cc flag state",
            display=display,
        )
    )
    results.append(
        run_check(
            old_param_path,
            component=DESCRIPTION,
            name="sanity: old parameter path breaks MAX_PARAMS",
            kind="sanity",
            expected="sat",
            query=negated_invariant(old_param_path, _inv_params),
            detail="the same slot bound proof must reject the pre-bc63bda update_param",
            display=display,
        )
    )
    return results
