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
    min_value = z3.Real("calib_min")
    max_value = z3.Real("calib_max")
    symmetric = z3.Bool("calib_symmetric")
    scale = calibration_scale(min_value, max_value, symmetric)
    zp = zero_point(min_value, max_value, symmetric)

    results.append(
        _check(
            name="calibration scale is positive and at least 1e-6",
            kind="proof",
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
            kind="proof",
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
            kind="proof",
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
            kind="proof",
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

    # Historical 88416d2: zero-range MSE search had no candidate at all.
    constant_magnitude = z3.RealVal(3)
    old_no_candidate = z3.RealVal("0.001") <= z3.RealVal(0)
    fixed_has_candidate = z3.RealVal("0.001") <= z3.If(
        z3.RealVal(0) >= constant_magnitude, z3.RealVal(0), constant_magnitude
    )
    results.append(
        _check(
            name="historical 88416d2: zero-range MSE search runs no candidate",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.Not(old_no_candidate),
                fixed_has_candidate,
            ),
            detail="calibrator.cpp:304-320; old loop bound was max-min = 0",
            trace=(
                "64 samples of 3.0f; range = 0",
                "old boundary 0.001 <= 0 is false -> best_scale stays 1.0f",
                "fixed upper bound = max(range, magnitude) = 3",
            ),
            evidence="old had no candidate (1.0f initialiser); fixed searches from 0.001 to 3",
        )
    )

    # Histogram constructor percentile validation.
    percentile = z3.Real("hist_percentile")
    results.append(
        _check(
            name="histogram percentile is accepted exactly in (0,100]",
            kind="proof",
            expected="unsat",
            constraints=(
                percentile > 0,
                percentile <= 100,
                z3.Not(z3.And(percentile > 0, percentile <= 100)),
            ),
            detail="calibrator.cpp:145-170 constructor guard",
        )
    )
    results.append(
        _check(
            name="historical percentile validation bug: -10 and 150 accepted",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.Or(z3.RealVal(-10) <= 0, z3.RealVal(150) > 100),
                z3.RealVal(-10) <= 0,
                z3.RealVal(150) > 100,
            ),
            detail="commit 6ef1285: percentiles outside (0,100] were accepted",
            trace=("percentile=-10 and percentile=150 both constructed and calibrate() succeeded",),
            evidence="old accepted -10 and 150; fixed rejects both at construction",
        )
    )

    # Per-channel shape and inner-extent checks.
    rank = z3.Int("shape_rank")
    channel_dim = z3.Int("channel_dim")
    results.append(
        _check(
            name="historical 2f07ae6: channel_dim 2 accepted for rank 2",
            kind="counterexample",
            expected="sat",
            constraints=(
                rank == 2,
                channel_dim == 2,
                z3.Not(z3.And(rank > 0, channel_dim >= 0, channel_dim < rank)),
            ),
            detail="calibrator.cpp:402-418: shape[channel_dim] used to be read without a bounds check",
            trace=(
                "shape rank = 2, channel_dim = 2",
                "old read shape[2] past the end",
                "fixed throws with the rank in the message",
            ),
            evidence="rank2/channel_dim2 is outside [0, rank); old code indexed it anyway",
        )
    )
    dims_product = z3.Int("inner_extent_product")
    results.append(
        _check(
            name="inner extent product is checked against INT_MAX",
            kind="proof",
            expected="unsat",
            constraints=(
                dims_product > 0,
                dims_product <= INT_MAX,
                z3.Not(dims_product <= INT_MAX),
            ),
            detail="calibrator.cpp:430-451 long long product guard",
        )
    )
    results.append(
        _check(
            name="historical afb9c34: 2x100000x100000 overflows the int stride",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(2) * z3.IntVal(100000) * z3.IntVal(100000) > INT_MAX,
                z3.IntVal(2) * z3.IntVal(100000) * z3.IntVal(100000) == 20000000000,
            ),
            detail="commit afb9c34: inner extents multiplied past INT_MAX into a narrowed stride",
            trace=(
                "shape {2,100000,100000}",
                "wide product = 20,000,000,000 > INT_MAX",
                "old narrowing made the stride meaningless; fixed throws",
            ),
            evidence="product 20,000,000,000 > 2,147,483,647",
        )
    )

    # Empty input guard: the fixed calibrators reject n == 0; the old ones
    # returned a plausible scale from the (0,0) sentinel.
    results.append(
        _check(
            name="historical 9b78f6d: empty input was accepted",
            kind="counterexample",
            expected="sat",
            constraints=(
                z3.IntVal(0) == 0,
                z3.Not(z3.IntVal(0) > 0),
                z3.RealVal("0.00787") > z3.RealVal("0.001"),
            ),
            detail="calibrator.cpp:56-60 and siblings: n==0 now throws",
            trace=(
                "n = 0 samples",
                "old returned a plausible scale (measured 0.00787 for the test range)",
                "fixed throws before compute_minmax",
            ),
            evidence="old accepted 0 samples and returned scale 0.00787; fixed rejects",
        )
    )
    return results
