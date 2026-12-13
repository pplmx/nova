"""Bounded transition models of memory-metrics snapshots and health thresholds.

HEAD e0ec26b sources:
- include/cuda/performance/memory_metrics.h:44-50: get_metrics samples once,
  sets used=total-available and utilization=used/total*100.
- src/cuda/memory_error/memory_error_handler.cpp:91-107,189-209: thresholds
  require 0<=warning<critical<=1; status is Critical if u>=critical, Warning
  if u>=warning, else Healthy; is_healthy = u<critical.

Both components are TransitionSystems. The metrics proof observes one sample
and one failed sample (preserving the previous snapshot); the health system
configures thresholds and observes utilizations, with a historical variant that
accepts inverted thresholds. Zero-total division is documented as an unmodelled
arithmetic boundary in README, not counted as a proof.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import z3

from formal.bmc import (
    Check,
    Path,
    State,
    TransitionSystem,
    concrete_path,
    negated_invariant,
    run_check,
    symbolic_path,
)

D1 = "memory/metrics-snapshot"
D2 = "memory/health-thresholds"
MET_DEPTH = 5
HEALTH_DEPTH = 5

M_LAST_NONE = 0
M_LAST_SAMPLE = 1
M_LAST_FAIL = 2

H_LAST_NONE = 0
H_LAST_CONFIG = 1
H_LAST_OBSERVE = 2

HEALTHY = 0
WARNING = 1
CRITICAL = 2


def build_metrics() -> TransitionSystem:
    system = TransitionSystem(
        "memory_metrics",
        {
            "total": z3.IntVal(0),
            "avail": z3.IntVal(0),
            "used": z3.IntVal(0),
            "util": z3.RealVal(0),
            "measured": z3.BoolVal(False),
            "last": z3.IntVal(M_LAST_NONE),
            "prev_total": z3.IntVal(0),
            "prev_avail": z3.IntVal(0),
            "prev_used": z3.IntVal(0),
            "prev_util": z3.RealVal(0),
            "prev_measured": z3.BoolVal(False),
        },
    )

    def successor(state: State, **updates: Any) -> dict[str, Any]:
        ghosts = {
            "prev_total": state["total"],
            "prev_avail": state["avail"],
            "prev_used": state["used"],
            "prev_util": state["util"],
            "prev_measured": state["measured"],
        }
        return system.updated(state, **{**ghosts, **updates})

    def sample(state: State, params: dict[str, Any]) -> dict[str, Any]:
        total = params["total"]
        avail = params["avail"]
        used = total - avail
        return successor(
            state,
            total=total,
            avail=avail,
            used=used,
            util=z3.ToReal(used) / z3.ToReal(total) * z3.RealVal(100),
            measured=z3.BoolVal(True),
            last=z3.IntVal(M_LAST_SAMPLE),
        )

    def fail(state: State, _params: dict[str, Any]) -> dict[str, Any]:
        return successor(state, last=z3.IntVal(M_LAST_FAIL))

    system.add_action(
        "sample_success",
        sample,
        guard=lambda _state, params: z3.And(
            params["total"] > 0,
            params["avail"] >= 0,
            params["avail"] <= params["total"],
        ),
        params=(("total", z3.IntSort()), ("avail", z3.IntSort())),
    )
    system.add_action("sample_failure", fail)
    return system


def metrics_display(state: State) -> dict[str, Any]:
    return {"total": state["total"], "avail": state["avail"], "used": state["used"], "measured": state["measured"]}


def _inv_sample_used(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == M_LAST_SAMPLE,
        z3.And(
            state["used"] == state["total"] - state["avail"],
            state["measured"] == z3.BoolVal(True),
        ),
    )


def _inv_sample_util(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == M_LAST_SAMPLE,
        state["util"] == z3.ToReal(state["used"]) / z3.ToReal(state["total"]) * z3.RealVal(100),
    )


def _inv_failure_preserves(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == M_LAST_FAIL,
        z3.And(
            state["total"] == state["prev_total"],
            state["avail"] == state["prev_avail"],
            state["used"] == state["prev_used"],
            state["util"] == state["prev_util"],
            state["measured"] == state["prev_measured"],
        ),
    )


def build_health(variant: Literal["fixed", "old_inverted"] = "fixed") -> TransitionSystem:
    system = TransitionSystem(
        f"health_thresholds[{variant}]",
        {
            "warning": z3.RealVal("0.7"),
            "critical": z3.RealVal("0.9"),
            "util": z3.RealVal(0),
            "healthy": z3.BoolVal(True),
            "status": z3.IntVal(HEALTHY),
            "last": z3.IntVal(H_LAST_NONE),
        },
    )

    def configure(state: State, params: dict[str, Any]) -> dict[str, Any]:
        return system.updated(
            state,
            warning=params["warning"],
            critical=params["critical"],
            last=z3.IntVal(H_LAST_CONFIG),
        )

    def observe(state: State, params: dict[str, Any]) -> dict[str, Any]:
        util = params["util"]
        critical = state["critical"]
        warning = state["warning"]
        return system.updated(
            state,
            util=util,
            healthy=util < critical,
            status=z3.If(
                util >= critical, z3.IntVal(CRITICAL), z3.If(util >= warning, z3.IntVal(WARNING), z3.IntVal(HEALTHY))
            ),
            last=z3.IntVal(H_LAST_OBSERVE),
        )

    if variant == "fixed":
        system.add_action(
            "configure",
            configure,
            guard=lambda _state, params: z3.And(
                params["warning"] >= 0,
                params["critical"] <= 1,
                params["warning"] < params["critical"],
            ),
            params=(("warning", z3.RealSort()), ("critical", z3.RealSort())),
        )
    else:
        system.add_action(
            "configure",
            configure,
            guard=lambda _state, params: z3.And(
                params["warning"] >= 0,
                params["critical"] <= 1,
            ),
            params=(("warning", z3.RealSort()), ("critical", z3.RealSort())),
        )
    system.add_action(
        "observe",
        observe,
        guard=lambda _state, params: z3.And(params["util"] >= 0, params["util"] <= 1),
        params=(("util", z3.RealSort()),),
    )
    return system


def health_display(state: State) -> dict[str, Any]:
    return {
        "warning": state["warning"],
        "critical": state["critical"],
        "util": state["util"],
        "status": state["status"],
    }


def _inv_config_band(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == H_LAST_CONFIG,
        z3.And(state["warning"] >= 0, state["critical"] <= 1, state["warning"] < state["critical"]),
    )


def _inv_observe_status(state: State, _step: int) -> Any:
    return z3.Implies(
        state["last"] == H_LAST_OBSERVE,
        z3.And(
            state["healthy"] == (state["util"] < state["critical"]),
            state["status"]
            == z3.If(
                state["util"] >= state["critical"],
                z3.IntVal(CRITICAL),
                z3.If(state["util"] >= state["warning"], z3.IntVal(WARNING), z3.IntVal(HEALTHY)),
            ),
        ),
    )


def _proof(
    path: Path,
    *,
    component: str,
    name: str,
    invariant: Callable[[State, int], Any],
    detail: str,
    display: Callable[[State], dict[str, Any]],
) -> Check:
    return run_check(
        path,
        component=component,
        name=name,
        kind="proof",
        expected="unsat",
        query=negated_invariant(path, invariant),
        detail=detail,
        display=display,
    )


def _invalid_config_path() -> Path:
    return concrete_path(
        build_health("fixed"),
        [("configure", {"warning": 0.9, "critical": 0.2})],
    )


def checks() -> list[Check]:
    results: list[Check] = []
    metrics = symbolic_path(build_metrics(), MET_DEPTH)
    results.append(
        _proof(
            metrics,
            component=D1,
            name="successful sample sets used=total-available",
            invariant=_inv_sample_used,
            detail="memory_metrics.h:44-50 single cudaMemGetInfo sample",
            display=metrics_display,
        )
    )
    results.append(
        _proof(
            metrics,
            component=D1,
            name="successful sample computes utilization from used/total",
            invariant=_inv_sample_util,
            detail="memory_metrics.h:50",
            display=metrics_display,
        )
    )
    results.append(
        _proof(
            metrics,
            component=D1,
            name="failed sample preserves the previous snapshot",
            invariant=_inv_failure_preserves,
            detail="memory_metrics.h:44-50 CUDA_CHECK leaves fields on failure",
            display=metrics_display,
        )
    )
    # Guard refusal exercised through a transition path.
    results.append(
        run_check(
            _invalid_config_path(),
            component=D2,
            name="threshold guard refuses warning=0.9/critical=0.2 (path UNSAT)",
            kind="proof",
            expected="unsat",
            query=z3.BoolVal(True),
            detail="memory_error_handler.cpp:189-209 requires warning<critical",
            display=health_display,
        )
    )
    health = symbolic_path(build_health("fixed"), HEALTH_DEPTH)
    results.append(
        _proof(
            health,
            component=D2,
            name="configured thresholds stay inside the warning band",
            invariant=_inv_config_band,
            detail="memory_error_handler.cpp:189-209",
            display=health_display,
        )
    )
    results.append(
        _proof(
            health,
            component=D2,
            name="observed utilization maps to Healthy/Warning/Critical",
            invariant=_inv_observe_status,
            detail="memory_error_handler.cpp:98-107",
            display=health_display,
        )
    )
    warning_run = concrete_path(
        build_health("fixed"),
        [
            ("configure", {"warning": 0.7, "critical": 0.9}),
            ("observe", {"util": 0.8}),
        ],
    )
    results.append(
        run_check(
            warning_run,
            component=D2,
            name="warning witness: 0.8 maps to Warning, still healthy",
            kind="witness",
            expected="sat",
            query=z3.And(
                warning_run.states[-1]["status"] == z3.IntVal(WARNING),
                warning_run.states[-1]["healthy"] == z3.BoolVal(True),
            ),
            detail="memory_error_handler.cpp:98-107",
            display=health_display,
            evidence=lambda _model: "u=0.8, warning=0.7, critical=0.9 -> Warning, healthy",
        )
    )
    old_run = concrete_path(
        build_health("old_inverted"),
        [
            ("configure", {"warning": 0.9, "critical": 0.2}),
            ("observe", {"util": 0.95}),
        ],
    )
    results.append(
        run_check(
            old_run,
            component=D2,
            name="historical pre-f41524d: inverted thresholds make Warning unreachable",
            kind="counterexample",
            expected="sat",
            query=z3.And(
                old_run.states[-1]["status"] == z3.IntVal(CRITICAL),
                old_run.states[-1]["warning"] == 0.9,
                old_run.states[-1]["critical"] == 0.2,
            ),
            detail="old setter accepted warning>=critical; current configure refuses it",
            display=health_display,
            evidence=lambda _model: "old warning=0.9/critical=0.2: u=0.95 -> Critical, Warning branch unreachable",
        )
    )
    return results
