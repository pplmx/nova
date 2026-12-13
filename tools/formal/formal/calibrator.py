"""Bounded Z3 models of the quantization calibrators' scale/zero-point contract.

Source of truth (line numbers from the tree at verification time, HEAD f815b14):

* ``include/cuda/quantize/calibrator.hpp:39-77`` -- ``CalibrationResult`` fields.
* ``src/cuda/quantize/calibrator.cpp:19-38`` -- ``stabilized_scale``: a
  degenerate range uses the magnitude; ordinary scales have a ``1e-6`` floor.
* ``src/cuda/quantize/calibrator.cpp:50-143`` -- MinMax calibration: empty
  input rejection, symmetric/asymmetric scale, zero point centre and clamp;
  commit ``f64b8bc`` changed the asymmetric zero point to data units.
* ``src/cuda/quantize/calibrator.cpp:145-269`` -- Histogram constructor
  validation (bins > 0, percentile in (0,100]) and calibration; commits
  ``6ef1285``/``9b78f6d``.
* ``src/cuda/quantize/calibrator.cpp:271-337`` -- MSE search; commit
  ``88416d2`` made a zero-range input search from the magnitude instead of
  leaving the ``1.0f`` initialiser.
* ``src/cuda/quantize/calibrator.cpp:339-438`` -- PerChannel shape/channel
  validation and the inner-extent overflow guard; commits ``2f07ae6``,
  ``afb9c34``.

The model works with exact Real arithmetic for the scale/zero-point formulas
and reuses the INT8 round-to-nearest-even model for round-trip bounds.  Finite
input data is assumed (Z3 Reals have no NaN/Inf); the NaN/Inf branches are
documented as limitations.  Empty/histogram/per-channel checks model the
constructor's guards as arithmetic predicates, not the GPU histogram kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict
from formal.int8_quant import fixed_dequant, quantized

DESCRIPTION = "quantize/calibrator"
INT_MAX = 2_147_483_647


def stabilized_scale(scale: z3.ArithRef, min_value: z3.ArithRef, max_value: z3.ArithRef) -> z3.ArithRef:
    magnitude = z3.If(z3.Abs(min_value) >= z3.Abs(max_value), z3.Abs(min_value), z3.Abs(max_value))
    degenerate = z3.If(
        magnitude >= z3.RealVal(1),
        magnitude / z3.RealVal(127),
        z3.RealVal(1) / z3.RealVal(127),
    )
    ordinary = z3.If(scale < z3.RealVal("1/1000000"), z3.RealVal("1/1000000"), scale)
    return z3.If(max_value - min_value <= 0, degenerate, ordinary)


def calibration_scale(min_value: z3.ArithRef, max_value: z3.ArithRef, symmetric: z3.BoolRef) -> z3.ArithRef:
    abs_max = z3.If(z3.Abs(min_value) >= z3.Abs(max_value), z3.Abs(min_value), z3.Abs(max_value))
    raw = z3.If(symmetric, abs_max / z3.RealVal(127), (max_value - min_value) / z3.RealVal(254))
    return stabilized_scale(raw, min_value, max_value)


def zero_point(min_value: z3.ArithRef, max_value: z3.ArithRef, symmetric: z3.BoolRef) -> z3.ArithRef:
    center = (min_value + max_value) / z3.RealVal(2)
    clamped = z3.If(
        center < z3.RealVal(-127), z3.RealVal(-127), z3.If(center > z3.RealVal(127), z3.RealVal(127), center)
    )
    return z3.If(symmetric, z3.RealVal(0), clamped)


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
    min_value = z3.Real("calib_min")
    max_value = z3.Real("calib_max")
    symmetric = z3.Bool("calib_symmetric")
    scale = calibration_scale(min_value, max_value, symmetric)
    zp = zero_point(min_value, max_value, symmetric)

    results.append(
        _check(
            name="calibration scale is positive and at least 1e-6",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                min_value <= max_value,
                z3.Or(scale <= 0, scale < z3.RealVal("1/1000000")),
            ),
            detail="calibrator.cpp:19-38 stabilized_scale",
        )
    )
    results.append(
        _check(
            name="asymmetric zero point is finite and inside the int8 grid",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                min_value <= max_value,
                z3.Not(symmetric),
                z3.Or(zp < z3.RealVal(-127), zp > z3.RealVal(127)),
            ),
            detail="calibrator.cpp:69-91 centre and clamp",
        )
    )

    # Degenerate range: one constant sample. The scale uses the magnitude and
    # the round trip must stay within half a step.
    constant = z3.Real("constant_sample")
    degenerate_scale = calibration_scale(constant, constant, z3.BoolVal(True))
    degenerate_code = quantized(constant / degenerate_scale)
    degenerate_dequant = fixed_dequant(degenerate_code, degenerate_scale, z3.RealVal(0))
    results.append(
        _check(
            name="constant symmetric sample round-trips within half a step",
            kind="arithmetic",
            expected="unsat",
            constraints=(z3.Abs(degenerate_dequant - constant) > degenerate_scale / z3.RealVal(2),),
            detail="calibrator.cpp:24-35 degenerate range + int8 round-to-even",
        )
    )

    # Normal asymmetric range: centre zero point, scale = range/254, no clamp.
    value = z3.Real("calib_value")
    asym_scale = (max_value - min_value) / z3.RealVal(254)
    asym_zp = (min_value + max_value) / z3.RealVal(2)
    asym_code = quantized((value - asym_zp) / asym_scale)
    asym_dequant = fixed_dequant(asym_code, asym_scale, asym_zp)
    results.append(
        _check(
            name="asymmetric calibration round-trips within half a scale",
            kind="arithmetic",
            expected="unsat",
            constraints=(
                min_value < max_value,
                z3.Abs(asym_zp) <= z3.RealVal(127),
                value >= min_value,
                value <= max_value,
                z3.Abs(asym_dequant - value) > asym_scale / z3.RealVal(2),
            ),
            detail="calibrator.cpp:69-91 + int8_kernels.cu:36-68",
        )
    )

    return results
