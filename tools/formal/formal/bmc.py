"""Bounded model checking core shared by the Nova invariant models.

A model is a finite action system whose state is a fixed map of Z3
integer/boolean/real variables.  ``symbolic_path`` unrolls the transition
relation ``depth`` steps, keeping one fresh action selector and fresh action
parameters per step.  A safety property is checked by asserting the unrolled
system together with the negation of the property at every step:

* ``unsat`` -> the property holds on every execution of at most ``depth`` steps
  (a bounded proof);
* ``sat``   -> the solver returns a concrete execution and we print it.

The harness is deliberately dumb: it knows nothing about the C++ components, so
a broken *model* cannot be hidden by component-specific logic.  ``verify.py``
checks that known-broken variants of the same models come back SAT.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import z3

State = dict[str, Any]
Params = dict[str, Any]
Effect = Callable[[State, Params], dict[str, Any]]
Guard = Callable[[State, Params], Any]

DEFAULT_TIMEOUT_MS = 30_000
Status = Literal["sat", "unsat", "unknown"]


def int_min(a: Any, b: Any) -> Any:
    """``std::min`` for integer expressions (z3 5.x dropped z3.Min)."""
    return z3.If(a <= b, a, b)


def int_max(a: Any, b: Any) -> Any:
    """``std::max`` for integer expressions."""
    return z3.If(a >= b, a, b)


def clamped_zero(expr: Any) -> Any:
    """Clamp a duration to zero, mirroring the runtime's ``remaining > 0 ? ... : 0``."""
    return z3.If(expr > 0, expr, z3.IntVal(0))


@dataclass(frozen=True)
class Action:
    """One atomic transition of an abstract state machine."""

    name: str
    params: tuple[tuple[str, z3.SortRef], ...]
    guard: Guard
    effect: Effect

    def param_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.params)


@dataclass(frozen=True)
class Check:
    """One query and the verdict it must produce."""

    component: str
    name: str
    kind: Literal["proof", "counterexample", "sanity", "reachability", "witness", "arithmetic"]
    expected: Literal["sat", "unsat"]
    detail: str
    verdict: Verdict
    trace: tuple[str, ...] = ()
    evidence: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict.status == self.expected


@dataclass(frozen=True)
class Verdict:
    status: Status
    model: z3.ModelRef | None
    reason: str = ""


class TransitionSystem:
    """A symbolic state machine with immutable configuration held in the state."""

    def __init__(
        self,
        name: str,
        init: Mapping[str, Any],
        assumptions: Sequence[z3.BoolRef] = (),
    ) -> None:
        self.name = name
        self.init = dict(init)
        self.assumptions = tuple(assumptions)
        self._actions: list[Action] = []
        self._sorts = {var: expr.sort() for var, expr in self.init.items()}

    def add_action(
        self,
        name: str,
        effect: Effect,
        *,
        guard: Guard | None = None,
        params: tuple[tuple[str, z3.SortRef], ...] = (),
    ) -> Action:
        action = Action(
            name=name,
            params=params,
            guard=guard if guard is not None else (lambda _state, _params: z3.BoolVal(True)),
            effect=effect,
        )
        self._actions.append(action)
        return action

    @property
    def actions(self) -> tuple[Action, ...]:
        return tuple(self._actions)

    def sort_of(self, var: str) -> z3.SortRef:
        return self._sorts[var]

    def action(self, name: str) -> Action:
        for action in self._actions:
            if action.name == name:
                return action
        raise KeyError(f"{self.name}: no action named {name!r}")

    def updated(self, state: State, **updates: Any) -> dict[str, Any]:
        """Return a complete successor state, rejecting missing/extra variables."""
        result = dict(state)
        result.update(updates)
        missing = set(state) - set(result)
        extra = set(result) - set(state)
        if missing or extra:
            raise ValueError(f"{self.name}: malformed successor state missing={missing} extra={extra}")
        return result


@dataclass
class Path:
    """An unrolled transition relation, either symbolic or concrete."""

    system: TransitionSystem
    states: list[dict[str, Any]]
    constraints: list[z3.BoolRef]
    selectors: list[z3.ArithRef]
    step_params: list[list[dict[str, Any]]]
    step_guards: list[list[z3.BoolRef]]
    fixed_indices: list[int] | None = None

    @property
    def depth(self) -> int:
        return len(self.states) - 1


def symbolic_path(system: TransitionSystem, depth: int, *, require_enabled: bool = True) -> Path:
    """Unroll ``system`` for ``depth`` steps with a nondeterministic action per step.

    With ``require_enabled`` (the default) each step must pick an action whose
    guard holds, i.e. the path is a real execution.  Passing ``False`` allows the
    selected action to be disabled and the state to stutter; the reachable-state
    set is unchanged, but a state with no enabled action can still be padded to
    the end of the unrolling, which is what a deadlock query needs.
    """
    if depth < 0:
        raise ValueError("depth must be non-negative")
    actions = system.actions
    if not actions:
        raise ValueError(f"{system.name}: a transition system needs at least one action")

    states = [{var: expr for var, expr in system.init.items()}]
    constraints: list[z3.BoolRef] = []
    selectors: list[z3.ArithRef] = []
    step_params: list[list[dict[str, Any]]] = []
    step_guards: list[list[z3.BoolRef]] = []

    for step in range(depth):
        selector = z3.Int(f"action#{step}")
        selectors.append(selector)
        current = states[-1]
        params_by_action: list[dict[str, Any]] = []
        guards: list[z3.BoolRef] = []
        effects: list[dict[str, Any]] = []
        for index, action in enumerate(actions):
            params = {param: z3.Const(f"p{index}_{param}#{step}", sort) for param, sort in action.params}
            params_by_action.append(params)
            guards.append(action.guard(current, params))
            effects.append(action.effect(current, params))
        if require_enabled:
            constraints.append(z3.Or(*[z3.And(selector == index, guards[index]) for index in range(len(actions))]))
        else:
            constraints.append(z3.Or(*[selector == index for index in range(len(actions))]))
        successor: dict[str, Any] = {}
        for var in system.init:
            expression: Any = current[var]
            for index in reversed(range(len(actions))):
                enabled = z3.If(guards[index], effects[index][var], current[var])
                expression = z3.If(selector == index, enabled, expression)
            var_next = z3.Const(f"{var}#{step + 1}", system.sort_of(var))
            constraints.append(var_next == expression)
            successor[var] = var_next
        states.append(successor)
        step_params.append(params_by_action)
        step_guards.append(guards)

    return Path(
        system=system,
        states=states,
        constraints=constraints,
        selectors=selectors,
        step_params=step_params,
        step_guards=step_guards,
    )


def _coerce_param(sort: z3.SortRef, value: int | bool | float, name: str) -> Any:
    kind = sort.kind()
    if kind == z3.Z3_BOOL_SORT:
        return z3.BoolVal(bool(value))
    if kind == z3.Z3_INT_SORT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"parameter {name!r} must be an int, got {value!r}")
        return z3.IntVal(value)
    if kind == z3.Z3_REAL_SORT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"parameter {name!r} must be a number, got {value!r}")
        return z3.RealVal(str(value))
    raise TypeError(f"parameter {name!r} has unsupported sort {sort}")


def concrete_path(
    system: TransitionSystem,
    steps: Sequence[tuple[str, Mapping[str, int | bool | float]]],
    extra: Sequence[z3.BoolRef] = (),
) -> Path:
    """Unroll an explicitly chosen execution; every selected guard must hold."""
    states = [{var: expr for var, expr in system.init.items()}]
    constraints = list(extra)
    fixed_indices: list[int] = []
    step_params: list[list[dict[str, Any]]] = []
    step_guards: list[list[z3.BoolRef]] = []

    for step, (action_name, raw_params) in enumerate(steps):
        index = next(
            (i for i, candidate in enumerate(system.actions) if candidate.name == action_name),
            -1,
        )
        if index < 0:
            raise KeyError(f"{system.name}: no action named {action_name!r}")
        action = system.actions[index]
        fixed_indices.append(index)
        params: dict[str, Any] = {}
        for param, sort in action.params:
            if param not in raw_params:
                raise KeyError(f"{system.name}.{action_name}: missing parameter {param!r}")
            params[param] = _coerce_param(sort, raw_params[param], param)
        unknown = set(raw_params) - set(action.param_names())
        if unknown:
            raise KeyError(f"{system.name}.{action_name}: unknown parameters {unknown}")
        guard = action.guard(states[-1], params)
        constraints.append(guard)
        successor_raw = action.effect(states[-1], params)
        successor: dict[str, Any] = {}
        for var in system.init:
            var_next = z3.Const(f"fixed_{var}#{step + 1}", system.sort_of(var))
            constraints.append(var_next == successor_raw[var])
            successor[var] = var_next
        states.append(successor)
        step_params.append([params if i == index else {} for i in range(len(system.actions))])
        step_guards.append([guard if i == index else z3.BoolVal(False) for i in range(len(system.actions))])

    return Path(
        system=system,
        states=states,
        constraints=constraints,
        selectors=[],
        step_params=step_params,
        step_guards=step_guards,
        fixed_indices=fixed_indices,
    )


def solve(path: Path, extra: z3.BoolRef | None = None, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> Verdict:
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(*path.system.assumptions)
    solver.add(*path.constraints)
    if extra is not None:
        solver.add(extra)
    result = solver.check()
    if result == z3.sat:
        return Verdict("sat", solver.model())
    if result == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, solver.reason_unknown())


def negated_invariant(path: Path, invariant: Callable[[State, int], z3.BoolRef]) -> z3.BoolRef:
    """The query for a safety proof: the invariant fails at some reachable step."""
    return z3.Not(z3.And(*[invariant(state, step) for step, state in enumerate(path.states)]))


def reachable(path: Path, predicate: Callable[[State, int], z3.BoolRef]) -> z3.BoolRef:
    """The query for a reachability question: the predicate holds at some step."""
    return z3.Or(*[predicate(state, step) for step, state in enumerate(path.states)])


def eval_expr(model: z3.ModelRef, expr: Any) -> Any:
    """Evaluate an expression in a model as a Python bool/int/str."""
    value = model.eval(expr, model_completion=True)
    if z3.is_true(value):
        return True
    if z3.is_false(value):
        return False
    if z3.is_int_value(value):
        return value.as_long()
    if z3.is_rational_value(value):
        if value.denominator_as_long() == 1:
            return value.numerator_as_long()
        return value.as_decimal(4)
    return str(value)


def first_violation(path: Path, model: z3.ModelRef, invariant: Callable[[State, int], z3.BoolRef]) -> int:
    """Index of the first state in the model where ``invariant`` is false."""
    for step, state in enumerate(path.states):
        holds = model.eval(invariant(state, step), model_completion=True)
        if z3.is_false(holds):
            return step
    raise ValueError("model does not violate the invariant")


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _selected_action(path: Path, model: z3.ModelRef, step: int) -> tuple[Action, bool]:
    if path.fixed_indices is not None:
        index = path.fixed_indices[step]
    else:
        selector = model.eval(path.selectors[step], model_completion=True)
        index = selector.as_long()
    guard = model.eval(path.step_guards[step][index], model_completion=True)
    return path.system.actions[index], z3.is_true(guard)


def format_trace(
    path: Path,
    model: z3.ModelRef,
    display: Callable[[State], Mapping[str, Any]],
) -> list[str]:
    """Render every state of a model as a readable per-step line."""
    lines: list[str] = []
    for step, state in enumerate(path.states):
        values = display(state)
        body = ", ".join(f"{name}={format_value(eval_expr(model, expr))}" for name, expr in values.items())
        if step == 0:
            lines.append(f"  {step:>2} init                    {body}")
            continue
        action, enabled = _selected_action(path, model, step - 1)
        params = path.step_params[step - 1][path.system.actions.index(action)]
        rendered_params = ", ".join(f"{param}={format_value(eval_expr(model, expr))}" for param, expr in params.items())
        label = f"{action.name}({rendered_params})" if rendered_params else action.name
        if not enabled:
            label += " [guard false]"
        lines.append(f"  {step:>2} {label:<23} {body}")
    return lines


def run_check(
    path: Path,
    *,
    component: str,
    name: str,
    kind: Literal["proof", "counterexample", "sanity", "reachability", "witness", "arithmetic"],
    expected: Literal["sat", "unsat"],
    query: z3.BoolRef | None,
    detail: str = "",
    display: Callable[[State], Mapping[str, Any]] | None = None,
    evidence: Callable[[z3.ModelRef], str] | None = None,
) -> Check:
    verdict = solve(path, query)
    trace: tuple[str, ...] = ()
    if verdict.status == "sat" and verdict.model is not None and display is not None:
        trace = tuple(format_trace(path, verdict.model, display))
    if verdict.status == "sat" and verdict.model is not None and evidence is not None:
        text = evidence(verdict.model)
    elif verdict.status == "unknown":
        text = f"solver returned unknown: {verdict.reason}"
    else:
        text = ""
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=verdict,
        trace=trace,
        evidence=text,
    )
