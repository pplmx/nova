"""Bounded Z3 models of the INT8 quantization arithmetic.

Models q = round((v - zero_point) / scale) with ties-to-even and clamp to
[-127, 127], using exact Real/Int arithmetic with scale > 0 assumed.
Source: int8_kernels.{hpp,cu}.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict

DESCRIPTION = "quantize/INT8"
QMIN = -127
QMAX = 127


def round_half_even(value: z3.ArithRef) -> z3.ArithRef:
    """Nearest integer, ties to even -- the contract of ``__float2int_rn``."""
    floor = z3.ToInt(value)
    fraction = value - z3.ToReal(floor)
    even = (floor % 2) == 0
    half = z3.RealVal("1/2")
    return z3.If(
        fraction < half,
        floor,
        z3.If(fraction > half, floor + 1, z3.If(even, floor, floor + 1)),
    )


def clamp_code(code: z3.ArithRef) -> z3.ArithRef:
    return z3.If(code < QMIN, z3.IntVal(QMIN), z3.If(code > QMAX, z3.IntVal(QMAX), code))


def quantized(ratio: z3.ArithRef) -> z3.ArithRef:
    return clamp_code(round_half_even(ratio))


def fixed_dequant(code: z3.ArithRef, scale: z3.ArithRef, zero_point: z3.ArithRef) -> z3.ArithRef:
    return z3.ToReal(code) * scale + zero_point


def old_dequant(code: z3.ArithRef, scale: z3.ArithRef, zero_point: z3.ArithRef) -> z3.ArithRef:
    # Pre-fix asymmetric dequantize: (q + zero_point) * scale.
    return (z3.ToReal(code) + zero_point) * scale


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
    kind: Literal["proof", "counterexample", "sanity", "witness", "arithmetic"],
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


def checks() -> list[Check]:
    results: list[Check] = []
    ratio = z3.Real("int8_ratio")
    code = quantized(ratio)

    results.append(
        _check(
            name="quantized code is clamped to [-127, 127]",
            kind="arithmetic",
            expected="unsat",
            constraints=(z3.Or(code < QMIN, code > QMAX),),
            detail="int8_kernels.cu:36-44,65-66",
        )
    )
    results.append(
        _check(
            name="in-range values round to within half a scale",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                ratio >= QMIN,
                ratio <= QMAX,
                z3.Abs(z3.ToReal(code) - ratio) > z3.RealVal("1/2"),
            ),
            detail="int8_kernels.cu:36-40: __float2int_rn, no clamp in range",
        )
    )
    results.append(
        _check(
            name="out-of-range ratios saturate at the int8 limits",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                z3.Or(
                    z3.And(ratio > QMAX, code != QMAX),
                    z3.And(ratio < QMIN, code != QMIN),
                ),
            ),
            detail="int8_kernels.cu:43-44 max/min clamp",
        )
    )
    results.append(
        _check(
            name="a ratio of zero maps to code zero",
            kind="arithmetic",
            expected="unsat",
            constraints=(ratio == 0, code != 0),
            detail="round-to-nearest-even of 0 is 0",
        )
    )

    # Rounding convention: ties go to the even code, matching __float2int_rn.
    tie_values = [
        (z3.RealVal("1/2"), 0),
        (z3.RealVal("3/2"), 2),
        (z3.RealVal("-1/2"), 0),
        (z3.RealVal("-3/2"), -2),
    ]
    results.append(
        _check(
            name="ties round to even (__float2int_rn convention)",
            kind="arithmetic",
            expected="unsat",
            constraints=(z3.Or(*[quantized(value) != expected for value, expected in tie_values]),),
            detail="int8_kernels.cu:36-40 uses __float2int_rn",
        )
    )

    # With no clipping, the inverse in data units is within scale/2.
    scale = z3.Real("int8_scale")
    zero_point = z3.Real("int8_zero_point")
    fixed = fixed_dequant(code, scale, zero_point)
    value = ratio * scale + zero_point
    results.append(
        _check(
            name="fixed dequantize is within scale/2 of the input",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                scale > 0,
                ratio >= QMIN,
                ratio <= QMAX,
                z3.Abs(fixed - value) > scale / z3.RealVal(2),
            ),
            detail="int8_kernels.hpp:32-47 + int8_kernels.cu:47-68",
        )
    )

    results.append(
        _check(
            name="zero point dequantizes back to the zero point",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                ratio == 0,
                fixed_dequant(code, scale, zero_point) != zero_point,
            ),
            detail="int8_kernels.hpp:37-47: q=0 -> v=zero_point",
        )
    )

    # Concretely show the fixed asymmetric path in data units.
    witness_scale = z3.RealVal("1/254")
    witness_zero_point = z3.RealVal("1/2")
    witness_value = z3.RealVal("1/4")
    witness_ratio = (witness_value - witness_zero_point) / witness_scale
    witness_code = quantized(witness_ratio)
    results.append(
        _check(
            name="fixed asymmetric witness: v=0.25, scale=1/254, zp=0.5",
            kind="witness",
            expected="sat",
            constraints=(
                witness_code == z3.IntVal(-64),
                z3.Abs(fixed_dequant(witness_code, witness_scale, witness_zero_point) - witness_value)
                <= witness_scale / z3.RealVal(2),
            ),
            detail="int8_kernels.cu:36-44,65-66",
            evidence="q=-64; dequant=-64/254+0.5=0.248031; |v-dequant|=0.001969 <= half scale",
        )
    )
    return results
