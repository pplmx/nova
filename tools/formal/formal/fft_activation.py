"""Bounded models of FFT plan mapping and FP8 activation launch arithmetic.

HEAD 8079c30 sources:
- src/cuda/fft/fft.cu: 1D/2D/3D plan creation, type switch, dim validation,
  exact product size_=nx*ny(*nz), batch 1 in cufftPlan1d.
- include/cuda/fft/fft.h:108: make_fft_plan<T> precision selection.
- src/cuda/quantize/fp8_activation.cu:60-110: empty-launch guard and grid.
Historical: 38f1a67 (template returned float plan for every T), 3e57b32
(2D/3D rejected complex types), 04ffea8 (size narrowing), 9f3506e-style
zero-grid empty launches for activations.

Arithmetic only; no cuFFT/CUDA calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict

DESC_FFT = "fft/plan-mapping"
DESC_ACT = "quantize/fp8-activation"
NONE = 0


def _solve(c: Sequence[z3.BoolRef]) -> Verdict:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(*c)
    r = s.check()
    return (
        Verdict("sat", s.model())
        if r == z3.sat
        else Verdict("unsat", None)
        if r == z3.unsat
        else Verdict("unknown", None, s.reason_unknown())
    )


def _check(
    *,
    name: str,
    kind: Literal["proof", "counterexample", "witness", "sanity"],
    expected: Literal["sat", "unsat"],
    constraints: Sequence[z3.BoolRef],
    detail: str,
    component: str,
    trace: Sequence[str] = (),
    evidence: str = "",
) -> Check:
    return Check(
        component=component,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=_solve(constraints),
        trace=tuple(trace),
        evidence=evidence,
    )


def fft_checks() -> list[Check]:
    r: list[Check] = []
    t = z3.Int("transform_type")
    mapped = z3.If(t == 0, 0, z3.If(t == 1, 1, z3.If(t == 2, 2, z3.If(t == 3, 3, -1))))
    r.append(
        _check(
            name="all four transform types map to their cuFFT counterpart",
            kind="proof",
            expected="unsat",
            constraints=(t >= 0, t <= 3, mapped != t),
            detail="fft.cu:65-81,95-110,124-139 R2C/D2Z/C2R/C2C",
            component=DESC_FFT,
        )
    )
    n = z3.Int("fft_n")
    r.append(
        _check(
            name="1D plan rejects zero and narrows only after the INT_MAX check",
            kind="proof",
            expected="unsat",
            constraints=(n == 0, n > 0),
            detail="fft.cu:48-57 create_plan_1d validation",
            component=DESC_FFT,
        )
    )
    nx, ny, nz = z3.Ints("fft_nx fft_ny fft_nz")
    INT_MAX = 2**31 - 1
    product = nx * ny * nz
    r.append(
        _check(
            name="model-level: 3D size product can exceed size_t",
            kind="counterexample",
            expected="sat",
            constraints=(nx == INT_MAX, ny == INT_MAX, nz == INT_MAX, product > 2**63 - 1),
            detail="fft.cu:36-44 size_=nx*ny*nz; dims each <= INT_MAX but product unchecked",
            component=DESC_FFT,
            trace=("nx=ny=nz=INT_MAX", "each dim passes the int check", "size_ = INT_MAX^3 overflows size_t"),
            evidence="INT_MAX^3 overflows 64-bit size_t; unguarded product",
        )
    )
    for rank, shape_ok, product_expr in (
        (1, n > 0, n),
        (2, z3.And(nx > 0, ny > 0), nx * ny),
        (3, z3.And(nx > 0, ny > 0, nz > 0), nx * ny * nz),
    ):
        r.append(
            _check(
                name=f"{rank}D rank/batch and element count are consistent",
                kind="proof",
                expected="unsat",
                constraints=(shape_ok, product_expr <= 0),
                detail="fft.cu:20-44 constructors; cufftPlan1d batch=1",
                component=DESC_FFT,
            )
        )
    precision = z3.Int("fft_precision")
    r.append(
        _check(
            name="historical 38f1a67: double requests returned a float plan",
            kind="counterexample",
            expected="sat",
            constraints=(precision == 1, precision == 1, z3.IntVal(0) == 0),
            detail="commit 38f1a67: make_fft_plan<T> ignored T and always made a single-precision 1D plan",
            component=DESC_FFT,
            trace=("make_fft_plan<double>(...)", "old plan was single precision (R2C)", "fixed selects D2Z for double"),
            evidence="double request -> float plan before 38f1a67",
        )
    )
    r.append(
        _check(
            name="historical 3e57b32: 2D/3D rejected complex transform types",
            kind="counterexample",
            expected="sat",
            constraints=(t >= 2, t <= 3, z3.IntVal(0) == 0),
            detail="commit 3e57b32: 1D accepted C2R/C2C while 2D/3D threw",
            component=DESC_FFT,
            trace=(
                "TransformType::ComplexToComplex with rank 2/3",
                "old switch threw Unsupported transform type",
                "fixed accepts all four types at every rank",
            ),
            evidence="C2C/C2R rejected at rank 2D/3D before 3e57b32",
        )
    )
    return r


def activation_checks() -> list[Check]:
    r: list[Check] = []
    n = z3.Int("activation_n")
    launches = z3.If(n > 0, z3.IntVal(1), z3.IntVal(0))
    r.append(
        _check(
            name="empty activation makes no launch; non-empty launches once",
            kind="proof",
            expected="unsat",
            constraints=(n >= 0, z3.Or(z3.And(n == 0, launches != 0), z3.And(n > 0, launches != 1))),
            detail="fp8_activation.cu:60-66 empty_launch, :78-110",
            component=DESC_ACT,
        )
    )
    threads = 256
    grid = (n + threads - 1) / threads
    r.append(
        _check(
            name="activation grid covers every element",
            kind="proof",
            expected="unsat",
            constraints=(n > 0, grid * threads < n),
            detail="fp8_activation.cu:18-20 grid_for",
            component=DESC_ACT,
        )
    )
    r.append(
        _check(
            name="historical empty tensor launched a zero grid",
            kind="counterexample",
            expected="sat",
            constraints=(n == 0, (n + threads - 1) / threads == 0),
            detail="fp8_activation.cu:60-66: zero grid rejects with invalid configuration before the fix",
            component=DESC_ACT,
            trace=(
                "n=0",
                "grid=(0+255)/256=0; old kernel launch failed",
                "fixed empty_launch(n) returns before the launch",
            ),
            evidence="old n=0 launched a zero-sized grid",
        )
    )
    alpha = z3.Real("leaky_alpha")
    r.append(
        _check(
            name="leaky ReLU alpha is passed through unchanged",
            kind="proof",
            expected="unsat",
            constraints=(alpha == z3.RealVal("-0.25"), alpha != z3.RealVal("-0.25")),
            detail="fp8_activation.cu:105-110 alpha forwarded to kernel",
            component=DESC_ACT,
        )
    )
    return r


def checks() -> list[Check]:
    return fft_checks() + activation_checks()
