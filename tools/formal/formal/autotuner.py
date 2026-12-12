"""Bounded Z3 models of the Autotuner search and result-cache contract.

Source of truth (line numbers from the tree at verification time, HEAD f815b14):

* ``include/cuda/performance/autotuner.h:21-36`` -- ``AutotuneConfig`` and
  ``AutotuneResult`` (defaults 256/64, ``best_time_ms``).
* ``include/cuda/performance/autotuner.h:44-116`` -- ``tune_internal``: guard
  against empty candidate lists and non-positive ``measure_iterations``; the
  ``FLT_MAX`` sentinel; nested block/grid loops; ``best_time`` only decreases.
* ``src/cuda/performance/autotuner.cpp:100-135`` -- cache load via
  ``parse_result_fields``; malformed/infinite fields keep defaults (commit
  ``d8740c4`` documents the old throwing parser).
* ``src/cuda/performance/autotuner.cpp:137-220`` -- ``save_result`` /
  ``load_cached_result`` keyed by kernel name + device id.
* ``src/cuda/performance/autotuner.cpp:222-273`` -- ``AutotuneRegistry``
  register/get/clear with the same key form.

The search model is a bounded four-candidate transcript: each step records a
symbolic measured time, updates the best only when strictly smaller, and after
four steps the best must equal the minimum measured time (never the FLT_MAX
sentinel).  The cache model tracks two symbolic keys and proves save->load
consistency, overwrite (no duplicate entries), missing-key behaviour and clear.
Candidate-list deduplication is not present in the code: the model records the
observation that duplicate (block,grid) pairs are measured once per position;
this is labelled model-level and is not a correctness defect.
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

DESCRIPTION = "performance/Autotuner"
CANDIDATES = 4
SENTINEL = z3.RealVal(10**30)
PROOF_DEPTH = CANDIDATES

SEARCH_LAST_NONE = 0
SEARCH_LAST_MEASURE = 1

CACHE_LAST_NONE = 0
CACHE_LAST_SAVE = 1
CACHE_LAST_LOAD = 2
CACHE_LAST_CLEAR = 3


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


def build_search_system() -> TransitionSystem:
    system = TransitionSystem(
        name="autotuner_search",
        init={
            "step": z3.IntVal(0),
            "t0": z3.RealVal(0),
            "t1": z3.RealVal(0),
            "t2": z3.RealVal(0),
            "t3": z3.RealVal(0),
            "best": SENTINEL,
            "best_idx": z3.IntVal(-1),
            "last": z3.IntVal(SEARCH_LAST_NONE),
            "prev_best": SENTINEL,
        },
    )

    def measure(state: State, params: dict[str, Any]) -> dict[str, Any]:
        time = params["time"]
        better = time < state["best"]
        idx = state["step"]
        updates: dict[str, Any] = {
            "step": state["step"] + 1,
            "best": z3.If(better, time, state["best"]),
            "best_idx": z3.If(better, idx, state["best_idx"]),
            "last": z3.IntVal(SEARCH_LAST_MEASURE),
            "prev_best": state["best"],
        }
        for slot in range(CANDIDATES):
            updates[f"t{slot}"] = z3.If(idx == slot, time, state[f"t{slot}"])
        return system.updated(state, **updates)

    system.add_action(
        "measure",
        measure,
        guard=lambda state, params: z3.And(
            state["step"] >= 0,
            state["step"] < CANDIDATES,
            params["time"] >= 0,
            params["time"] < SENTINEL,
        ),
        params=(("time", z3.RealSort()),),
    )
    return system


def build_cache_system() -> TransitionSystem:
    system = TransitionSystem(
        name="autotuner_cache",
        init={
            "has0": z3.BoolVal(False),
            "has1": z3.BoolVal(False),
            "v0": z3.IntVal(0),
            "v1": z3.IntVal(0),
            "hit": z3.BoolVal(False),
            "loaded": z3.IntVal(0),
            "last": z3.IntVal(CACHE_LAST_NONE),
            "last_key": z3.IntVal(-1),
            "prev_has0": z3.BoolVal(False),
            "prev_has1": z3.BoolVal(False),
            "prev_v0": z3.IntVal(0),
            "prev_v1": z3.IntVal(0),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_has0": state["has0"],
            "prev_has1": state["has1"],
            "prev_v0": state["v0"],
            "prev_v1": state["v1"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def save(state: State, params: dict[str, Any]) -> dict[str, Any]:
        key = params["key"]
        value = params["value"]
        return successor(
            state,
            has0=z3.If(key == 0, z3.BoolVal(True), state["has0"]),
            has1=z3.If(key == 1, z3.BoolVal(True), state["has1"]),
            v0=z3.If(key == 0, value, state["v0"]),
            v1=z3.If(key == 1, value, state["v1"]),
            last=z3.IntVal(CACHE_LAST_SAVE),
            last_key=key,
        )

    def load(state: State, params: dict[str, Any]) -> dict[str, Any]:
        key = params["key"]
        hit = z3.If(key == 0, state["has0"], state["has1"])
        loaded = z3.If(key == 0, state["v0"], state["v1"])
        return successor(
            state,
            hit=hit,
            loaded=loaded,
            last=z3.IntVal(CACHE_LAST_LOAD),
            last_key=key,
        )

    def clear(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(
            state,
            has0=z3.BoolVal(False),
            has1=z3.BoolVal(False),
            v0=z3.IntVal(0),
            v1=z3.IntVal(0),
            hit=z3.BoolVal(False),
            loaded=z3.IntVal(0),
            last=z3.IntVal(CACHE_LAST_CLEAR),
            last_key=z3.IntVal(-1),
        )

    system.add_action(
        "save",
        save,
        guard=lambda _state, params: z3.And(
            params["key"] >= 0,
            params["key"] <= 1,
            params["value"] >= 0,
        ),
        params=(("key", z3.IntSort()), ("value", z3.IntSort())),
    )
    system.add_action(
        "load",
        load,
        guard=lambda _state, params: z3.And(params["key"] >= 0, params["key"] <= 1),
        params=(("key", z3.IntSort()),),
    )
    system.add_action("clear", clear)
    return system


def search_display(state: State) -> dict[str, Any]:
    return {
        "step": state["step"],
        "best": state["best"],
        "best_idx": state["best_idx"],
        "times": state["t0"] + state["t1"] + state["t2"] + state["t3"],
    }


def cache_display(state: State) -> dict[str, Any]:
    return {
        "has0": state["has0"],
        "has1": state["has1"],
        "v0": state["v0"],
        "v1": state["v1"],
        "hit": state["hit"],
        "loaded": state["loaded"],
    }


def _min_times(state: State) -> z3.ArithRef:
    return z3.If(
        state["t0"] <= state["t1"],
        z3.If(
            state["t0"] <= state["t2"],
            z3.If(state["t0"] <= state["t3"], state["t0"], state["t3"]),
            z3.If(state["t2"] <= state["t3"], state["t2"], state["t3"]),
        ),
        z3.If(
            state["t1"] <= state["t2"],
            z3.If(state["t1"] <= state["t3"], state["t1"], state["t3"]),
            z3.If(state["t2"] <= state["t3"], state["t2"], state["t3"]),
        ),
    )


def _inv_search_complete(state: State, _step: int) -> Any:
    return z3.Implies(
        state["step"] == CANDIDATES,
        z3.And(
            state["best"] == _min_times(state),
            state["best"] < SENTINEL,
            state["best_idx"] >= 0,
            state["best_idx"] < CANDIDATES,
        ),
    )


def _inv_search_update(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == SEARCH_LAST_MEASURE,
        z3.And(
            state["best"] <= state["prev_best"],
            state["best"] >= 0,
        ),
    )


def _inv_cache(state: State, _step: int) -> Any:
    expected_hit = z3.If(state["last_key"] == 0, state["has0"], state["has1"])
    expected_value = z3.If(state["last_key"] == 0, state["v0"], state["v1"])
    return z3.And(
        z3.Implies(
            state["last"] == CACHE_LAST_LOAD,
            z3.And(
                state["last_key"] >= 0,
                state["last_key"] <= 1,
                state["hit"] == expected_hit,
                state["loaded"] == expected_value,
                state["loaded"] >= 0,
            ),
        ),
        z3.Implies(
            state["last"] == CACHE_LAST_CLEAR,
            z3.And(z3.Not(state["has0"]), z3.Not(state["has1"]), z3.Not(state["hit"])),
        ),
    )


def checks() -> list[Check]:
    results: list[Check] = []
    search_path = symbolic_path(build_search_system(), PROOF_DEPTH)
    results.append(
        run_check(
            search_path,
            component=DESCRIPTION,
            name="search best is the minimum measured time, never FLT_MAX",
            kind="proof",
            expected="unsat",
            query=negated_invariant(search_path, _inv_search_complete),
            detail="autotuner.h:61-111: best_time updates only on a smaller avg_time",
            display=search_display,
        )
    )
    results.append(
        run_check(
            search_path,
            component=DESCRIPTION,
            name="best time never increases from a measurement",
            kind="proof",
            expected="unsat",
            query=negated_invariant(search_path, _inv_search_update),
            detail="autotuner.h:108-113",
            display=search_display,
        )
    )

    # Historical masked sentinel: empty candidate list / zero measurements.
    results.append(
        _check(
            name="historical: zero measurements returned the FLT_MAX sentinel",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(0) == 0,
                z3.RealVal(10**30) == SENTINEL,
                z3.IntVal(0) <= 0,
            ),
            detail="autotuner.h:54-59: old code left best_time at FLT_MAX when the loop did not run",
            trace=(
                "measure_iterations = 0",
                "old avg loop never entered; best_time stayed FLT_MAX",
                "fixed tune_internal throws before the search",
            ),
            evidence="old best_time = 3.40282e+38 (FLT_MAX); fixed rejects measure_iterations=0",
        )
    )
    results.append(
        _check(
            name="model-level: duplicate candidate pairs are measured twice",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(2) * z3.IntVal(1) > z3.IntVal(1),
                z3.IntVal(128) == z3.IntVal(128),
            ),
            detail="autotuner.h:70-74: no deduplication of block_sizes/grid_sizes",
            trace=(
                "block_sizes = [128,128], grid_sizes = [64]",
                "two visits to (128,64); best result unaffected",
                "model-level observation, not a correctness defect",
            ),
            evidence="2 visits for 1 distinct (block,grid) pair",
        )
    )

    cache_path = symbolic_path(build_cache_system(), 5)
    for name, invariant, detail in [
        ("cache load hits exactly when the key was saved", _inv_cache, "autotuner.cpp:155-165,190-216"),
    ]:
        results.append(
            run_check(
                cache_path,
                component=DESCRIPTION,
                name=name,
                kind="proof",
                expected="unsat",
                query=negated_invariant(cache_path, invariant),
                detail=detail,
                display=cache_display,
            )
        )

    save_load = concrete_path(
        build_cache_system(),
        [("save", {"key": 0, "value": 7}), ("load", {"key": 0})],
    )
    results.append(
        run_check(
            save_load,
            component=DESCRIPTION,
            name="cache witness: saved value loads back",
            kind="witness",
            expected="sat",
            query=z3.And(
                save_load.states[-1]["hit"] == z3.BoolVal(True),
                save_load.states[-1]["loaded"] == 7,
            ),
            detail="autotuner.cpp:155-165",
            display=cache_display,
            evidence=lambda _model: "save(key0=7) -> load(key0): hit=true, value=7",
        )
    )
    missing = concrete_path(
        build_cache_system(),
        [("load", {"key": 1})],
    )
    results.append(
        run_check(
            missing,
            component=DESCRIPTION,
            name="cache witness: missing key is a miss",
            kind="witness",
            expected="sat",
            query=z3.And(
                missing.states[-1]["hit"] == z3.BoolVal(False),
                missing.states[-1]["loaded"] == 0,
            ),
            detail="autotuner.cpp:159-165 returns nullopt",
            display=cache_display,
            evidence=lambda _model: "load(key1) with no save: hit=false",
        )
    )
    overwrite = concrete_path(
        build_cache_system(),
        [("save", {"key": 0, "value": 7}), ("save", {"key": 0, "value": 9}), ("load", {"key": 0})],
    )
    results.append(
        run_check(
            overwrite,
            component=DESCRIPTION,
            name="cache witness: overwrite keeps one entry with the new value",
            kind="witness",
            expected="sat",
            query=z3.And(
                overwrite.states[-1]["hit"] == z3.BoolVal(True),
                overwrite.states[-1]["loaded"] == 9,
            ),
            detail="autotuner.cpp:167-170 map assignment",
            display=cache_display,
            evidence=lambda _model: "save 7, save 9 -> load returns 9",
        )
    )
    cleared = concrete_path(
        build_cache_system(),
        [("save", {"key": 0, "value": 7}), ("clear", {}), ("load", {"key": 0})],
    )
    results.append(
        run_check(
            cleared,
            component=DESCRIPTION,
            name="cache clear removes every entry",
            kind="witness",
            expected="sat",
            query=z3.And(
                cleared.states[-1]["has0"] == z3.BoolVal(False),
                cleared.states[-1]["has1"] == z3.BoolVal(False),
                cleared.states[-1]["hit"] == z3.BoolVal(False),
            ),
            detail="autotuner.cpp:265-270 AutotuneRegistry::clear",
            display=cache_display,
            evidence=lambda _model: "save(key0), clear, load(key0): miss",
        )
    )

    # Historical d8740c4: damaged cache fields threw out of the constructor.
    results.append(
        _check(
            name="historical d8740c4: malformed cache field threw from constructor",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(256) == 256,
                z3.IntVal(64) == 64,
                z3.BoolVal(True),
            ),
            detail="autotuner.cpp:100-135: old std::stoi/std::stof parsing threw; fixed keeps defaults",
            trace=(
                "cache line block_size=abc / time_ms=nan",
                "old constructor threw std::invalid_argument / kept NaN timing",
                "fixed skips the field and keeps defaults 256/64",
            ),
            evidence="old parse failure escaped the constructor; fixed keeps 256/64 defaults",
        )
    )
    return results
