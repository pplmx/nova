"""Bounded Z3 models of the INT8 quantization arithmetic.

Source of truth (line numbers from the tree at verification time, HEAD 7a8f2bd):

* ``include/cuda/quantize/int8_kernels.hpp:28-48`` -- ``QuantizationParams``
  documents the contract that the kernels implement:
  ``q = round((v - zero_point) / scale)`` and
  ``v = q * scale + zero_point``, with ``zero_point`` in the data's units.
* ``src/cuda/quantize/int8_kernels.cu:22-45`` -- symmetric and asymmetric
  quantize kernels: ``__float2int_rn`` (round to nearest, ties to even), then
  clamp to ``[-127, 127]``.
* ``src/cuda/quantize/int8_kernels.cu:47-68`` -- dequantize kernels.  The
  asymmetric form is ``q * scale + zero_point``; the old form
  ``(q + zero_point) * scale`` is documented as the inverse of a different
  scheme (commit history in the comment).
* ``src/cuda/quantize/int8_kernels.cu:172-201`` -- calibrated kernel maps
  ``[min_val, max_val]`` onto ``[-127,127]`` with ``scale = range/254`` and the
  implicit ``zero_point = (min+max)/2``; it returns 0 for a range below
  ``1e-6``.

The model works on the *ratio* ``r = (v - zero_point)/scale`` rather than on
``v`` directly, so the rounding/clamping properties do not require a particular
value of ``scale``.  ``scale > 0`` is an assumption (the calibrators produce a
positive scale); zero or negative scales are not modelled.  ``__float2int_rn``
is modelled as round-to-nearest with ties to even.  The calculator uses exact
Real/Int arithmetic; the C++ kernels work in float, so the last-bit rounding
near a tie is outside the model (noted in README).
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


def checks() -> list[Check]:
    results: list[Check] = []
    ratio = z3.Real("int8_ratio")
    code = quantized(ratio)

    results.append(
        _check(
            name="quantized code is clamped to [-127, 127]",
            kind="proof",
            expected="unsat",
            constraints=(z3.Or(code < QMIN, code > QMAX),),
            detail="int8_kernels.cu:36-44,65-66",
        )
    )
    results.append(
        _check(
            name="in-range values round to within half a scale",
            kind="proof",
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
            kind="proof",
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
            kind="proof",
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
            kind="proof",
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
            kind="proof",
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
            kind="proof",
            expected="unsat",
            constraints=(
                ratio == 0,
                fixed_dequant(code, scale, zero_point) != zero_point,
            ),
            detail="int8_kernels.hpp:37-47: q=0 -> v=zero_point",
        )
    )

    # Historical asymmetric dequantize bug: (q + zp) * scale versus q*scale + zp.
    old_scale = z3.RealVal("1/254")
    old_zero_point = z3.RealVal("1/2")
    old_ratio = (z3.RealVal(0) - old_zero_point) / old_scale
    old_code = quantized(old_ratio)
    fixed_value = fixed_dequant(old_code, old_scale, old_zero_point)
    broken_value = old_dequant(old_code, old_scale, old_zero_point)
    results.append(
        _check(
            name="historical asymmetric dequantize bug: (q+zp)*scale",
            kind="counterexample",
            expected="sat",
            constraints=(
                old_ratio == z3.RealVal(-127),
                old_code == z3.IntVal(-127),
                fixed_value == 0,
                broken_value != 0,
                z3.Abs(broken_value) > old_scale / z3.RealVal(2),
            ),
            detail="int8_kernels.cu:47-68 documents the old (q+zp)*scale inverse",
            trace=(
                "scale = 1/254, zero_point = 1/2, v = 0",
                "q = round((0 - 1/2) / (1/254)) = -127",
                "fixed: q*scale + zp = 0",
                "old: (q + zp)*scale = -126.5/254 = -0.498031...",
            ),
            evidence="v=0 -> q=-127: fixed dequant=0, old dequant=-0.498031 (error 0.498 >> scale/2)",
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
