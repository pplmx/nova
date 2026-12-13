"""Bounded transition models of FFT plan creation and FP8 activation launches.

Source: ``src/cuda/fft/fft.cu`` and ``include/cuda/fft/fft_types.h``;
``src/cuda/quantize/fp8_activation.cu``. HEAD 9335c06.

The FFT model has a plan transition with rank/dim/type inputs and a non-identity
mapping table for the four ``cufftType`` constants. The activation model has a
launch transition that increments the launch count only when ``n > 0`` and stores
the alpha argument. The model is an abstraction of the branch structure, not an
execution of cuFFT or a CUDA kernel. The old literal mapping/alpha rows and the
unbounded-Int 3D overflow row were removed; overflow remains a documented
limitation (the source multiplies ``size_t``).
"""

from __future__ import annotations

from typing import Any

import z3

from formal.bmc import (
    Check,
    State,
    TransitionSystem,
    concrete_path,
    negated_invariant,
    run_check,
    symbolic_path,
)

DESC_FFT = "fft/plan-mapping"
DESC_ACT = "quantize/fp8-activation"
DEPTH = 5
INT_MAX = 2**31 - 1

# Non-identity witnesses for CUFFT_R2C/D2Z/C2R/C2C. The source's numeric enum
# values are library constants; these tags only make an accidental identity map
# detectable.
CUFFT_R2C = 0x100
CUFFT_D2Z = 0x200
CUFFT_C2R = 0x300
CUFFT_C2C = 0x400

FFT_LAST_NONE = 0
FFT_LAST_CREATE = 1
ACT_LAST_NONE = 0
ACT_LAST_LAUNCH = 1


def build_plan() -> TransitionSystem:
    system = TransitionSystem(
        "fft_plan",
        {
            "rank": z3.IntVal(0),
            "nx": z3.IntVal(0),
            "ny": z3.IntVal(0),
            "nz": z3.IntVal(0),
            "type": z3.IntVal(0),
            "mapped": z3.IntVal(-1),
            "valid": z3.BoolVal(False),
            "error": z3.BoolVal(False),
            "last": z3.IntVal(FFT_LAST_NONE),
        },
    )

    def create(state: State, params: dict[str, Any]) -> dict[str, Any]:
        rank = params["rank"]
        nx = params["nx"]
        ny = params["ny"]
        nz = params["nz"]
        fft_type = params["type"]
        dims_ok = z3.And(
            nx > 0,
            nx <= INT_MAX,
            z3.Or(rank == 1, z3.And(ny > 0, ny <= INT_MAX)),
            z3.Or(rank != 3, z3.And(nz > 0, nz <= INT_MAX)),
            rank >= 1,
            rank <= 3,
        )
        type_ok = z3.And(fft_type >= 0, fft_type <= 3)
        valid = z3.And(dims_ok, type_ok)
        mapped = z3.If(
            fft_type == 0,
            z3.IntVal(CUFFT_R2C),
            z3.If(
                fft_type == 1,
                z3.IntVal(CUFFT_D2Z),
                z3.If(fft_type == 2, z3.IntVal(CUFFT_C2R), z3.IntVal(CUFFT_C2C)),
            ),
        )
        return system.updated(
            state,
            rank=rank,
            nx=nx,
            ny=ny,
            nz=nz,
            type=fft_type,
            mapped=z3.If(valid, mapped, z3.IntVal(-1)),
            valid=valid,
            error=z3.Not(valid),
            last=z3.IntVal(FFT_LAST_CREATE),
        )

    system.add_action(
        "create_plan",
        create,
        params=(
            ("rank", z3.IntSort()),
            ("nx", z3.IntSort()),
            ("ny", z3.IntSort()),
            ("nz", z3.IntSort()),
            ("type", z3.IntSort()),
        ),
    )
    return system


def plan_display(state: State) -> dict[str, Any]:
    return {"rank": state["rank"], "mapped": state["mapped"], "valid": state["valid"], "error": state["error"]}


def _inv_plan_mapping(state: State, _step: int) -> Any:
    return z3.Implies(
        z3.And(state["last"] == FFT_LAST_CREATE, state["valid"]),
        z3.And(
            state["rank"] >= 1,
            state["rank"] <= 3,
            z3.Or(
                state["mapped"] == CUFFT_R2C,
                state["mapped"] == CUFFT_D2Z,
                state["mapped"] == CUFFT_C2R,
                state["mapped"] == CUFFT_C2C,
            ),
            z3.Implies(state["type"] == 0, state["mapped"] == CUFFT_R2C),
            z3.Implies(state["type"] == 1, state["mapped"] == CUFFT_D2Z),
            z3.Implies(state["type"] == 2, state["mapped"] == CUFFT_C2R),
            z3.Implies(state["type"] == 3, state["mapped"] == CUFFT_C2C),
        ),
    )


def build_activation() -> TransitionSystem:
    system = TransitionSystem(
        "activation_launch",
        {
            "n": z3.IntVal(0),
            "launches": z3.IntVal(0),
            "alpha": z3.RealVal(0),
            "last": z3.IntVal(ACT_LAST_NONE),
        },
    )

    def launch(state: State, params: dict[str, Any]) -> dict[str, Any]:
        n = params["n"]
        return system.updated(
            state,
            n=n,
            launches=state["launches"] + z3.If(n > 0, z3.IntVal(1), z3.IntVal(0)),
            alpha=params["alpha"],
            last=z3.IntVal(ACT_LAST_LAUNCH),
        )

    system.add_action(
        "launch_activation",
        launch,
        params=(("n", z3.IntSort()), ("alpha", z3.RealSort())),
    )
    return system


def activation_display(state: State) -> dict[str, Any]:
    return {"n": state["n"], "launches": state["launches"], "alpha": state["alpha"]}


def checks() -> list[Check]:
    results: list[Check] = []
    plan_path = symbolic_path(build_plan(), DEPTH)
    results.append(
        run_check(
            plan_path,
            component=DESC_FFT,
            name="valid plans map each transform type to its cuFFT tag and rank 1..3",
            kind="proof",
            expected="unsat",
            query=negated_invariant(plan_path, _inv_plan_mapping),
            detail="fft.cu:65-139 switch mapping and constructor ranks",
            display=plan_display,
        )
    )
    invalid = concrete_path(
        build_plan(),
        [("create_plan", {"rank": 1, "nx": 0, "ny": 1, "nz": 1, "type": 0})],
    )
    results.append(
        run_check(
            invalid,
            component=DESC_FFT,
            name="zero-length 1D plan reaches the error state",
            kind="witness",
            expected="sat",
            query=z3.And(
                invalid.states[-1]["error"] == z3.BoolVal(True),
                invalid.states[-1]["valid"] == z3.BoolVal(False),
            ),
            detail="fft.cu:48-57 rejects size 0",
            display=plan_display,
            evidence=lambda _model: "rank=1,nx=0 -> error, invalid",
        )
    )
    activation = build_activation()
    empty = concrete_path(activation, [("launch_activation", {"n": 0, "alpha": -0.25})])
    results.append(
        run_check(
            empty,
            component=DESC_ACT,
            name="empty activation launches no kernel but still receives alpha",
            kind="witness",
            expected="sat",
            query=z3.And(
                empty.states[-1]["launches"] == 0,
                empty.states[-1]["alpha"] == z3.RealVal("-0.25"),
            ),
            detail="fp8_activation.cu:60-110 empty_launch returns before the launch",
            display=activation_display,
            evidence=lambda _model: "n=0 -> launches=0, alpha=-0.25",
        )
    )
    nonempty = concrete_path(
        build_activation(),
        [("launch_activation", {"n": 7, "alpha": -0.25})],
    )
    results.append(
        run_check(
            nonempty,
            component=DESC_ACT,
            name="non-empty activation launches once and preserves alpha",
            kind="witness",
            expected="sat",
            query=z3.And(
                nonempty.states[-1]["launches"] == 1,
                nonempty.states[-1]["alpha"] == z3.RealVal("-0.25"),
            ),
            detail="fp8_activation.cu:78-110 one launch per non-empty call",
            display=activation_display,
            evidence=lambda _model: "n=7 -> launches=1, alpha=-0.25",
        )
    )
    return results
