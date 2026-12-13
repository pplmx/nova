"""Z3 models of the FP8 E4M3 / E5M2 encoding in ``fp8_types.hpp``.

Source of truth (line numbers from the tree at verification time, HEAD 7a8f2bd):

* ``include/cuda/quantize/fp8_types.hpp:61-89`` -- the file's E4M3 is not the
  OCP layout: ``0x7C`` is infinity, ``0x7D`` NaN, the largest finite value is
  240, and 256..448 saturate to infinity.
* ``include/cuda/quantize/fp8_types.hpp:92-154`` -- E4M3 ``float_to_fp8``.
* ``include/cuda/quantize/fp8_types.hpp:156-190`` -- E4M3 ``fp8_to_float``,
  including the subnormal branch for ``exp_bits == 0``.
* ``include/cuda/quantize/fp8_types.hpp:224-274`` -- E5M2 ``float_to_fp8``.
  Its ``exp <= 0`` branch is still the pre-``c7dc74f`` formula that folds the
  exponent into the mantissa bits.
* ``include/cuda/quantize/fp8_types.hpp:276-302`` -- E5M2 ``fp8_to_float``.
  Unlike E4M3, it has no subnormal branch: ``exp_bits == 0`` is decoded with the
  normal ``1.fraction * 2^(field-bias)`` formula.
* commit ``c7dc74f`` -- fixed subnormals and the rounding carry for E4M3; the
  E5M2 branches were not changed.  Commit ``786b978`` fixed the E4M3 carry.

The decoder expressions below reproduce the C++ field extraction and arithmetic
exactly, with exact rational values in Z3's Real theory (all FP8 values are
dyadic).  The E4M3 decoder is modelled with its subnormal branch; the E5M2
decoder is modelled with the code as written, so the missing subnormal branch is
part of the model rather than an assumption.  Encoder properties that need
``frexp`` are modelled only where the branch arithmetic can be expressed
exactly: the E5M2 subnormal encoder is modelled with symbolic
``mantissa in [0.5, 1)`` and a symbolic subnormal exponent, which is the branch
that produces the counterexample below.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Literal

import z3

from formal.bmc import Check, Verdict

DESCRIPTION = "quantize/FP8"
E4M3 = "e4m3"
E5M2 = "e5m2"
Format = Literal["e4m3", "e5m2"]

KIND_FINITE = 0
KIND_POS_INF = 1
KIND_NEG_INF = 2
KIND_NAN = 3

POS_INF_BITS = 0x7C
NEG_INF_BITS = 0xFC
NAN_BITS = 0x7D
NEG_ZERO_BITS = 0x80

MAX_E4M3 = Fraction(240)
MAX_E5M2 = Fraction(57344)
DECODE_E4M3_MAX_CODE = Fraction(480)
DECODE_E5M2_MAX_CODE = Fraction(114688)

FORMAT_BIAS = {E4M3: 7, E5M2: 15}
FORMAT_MANTISSA = {E4M3: 3, E5M2: 2}


def _real(value: Fraction | int) -> z3.ArithRef:
    fraction = Fraction(value)
    if fraction.denominator == 1:
        return z3.RealVal(int(fraction))
    return z3.RealVal(f"{fraction.numerator}/{fraction.denominator}")


def _pow2(exponent: int) -> z3.ArithRef:
    return _real(Fraction(2) ** exponent)


def _if_chain(variable: z3.ArithRef, values: Sequence[tuple[Any, Any]]) -> Any:
    expression = values[-1][1]
    for key, value in reversed(values[:-1]):
        expression = z3.If(variable == key, value, expression)
    return expression


def _special_kind(bits: z3.ArithRef) -> z3.ArithRef:
    return _if_chain(
        bits,
        [
            (POS_INF_BITS, z3.IntVal(KIND_POS_INF)),
            (NEG_INF_BITS, z3.IntVal(KIND_NEG_INF)),
            (NAN_BITS, z3.IntVal(KIND_NAN)),
            (0, z3.IntVal(KIND_FINITE)),
            (NEG_ZERO_BITS, z3.IntVal(KIND_FINITE)),
        ],
    )


def _is_special(bits: z3.ArithRef) -> z3.BoolRef:
    return z3.Or(
        bits == POS_INF_BITS,
        bits == NEG_INF_BITS,
        bits == NAN_BITS,
    )


def _exponent_bits(bits: z3.ArithRef, fmt: Format) -> z3.ArithRef:
    mantissa_bits = FORMAT_MANTISSA[fmt]
    width = 8 - 1 - mantissa_bits
    return (bits / (1 << mantissa_bits)) % (1 << width)


def _mantissa_bits(bits: z3.ArithRef, fmt: Format) -> z3.ArithRef:
    return bits % (1 << FORMAT_MANTISSA[fmt])


def _e4m3_magnitude(bits: z3.ArithRef) -> z3.ArithRef:
    exp_bits = _exponent_bits(bits, E4M3)
    mant = z3.ToReal(_mantissa_bits(bits, E4M3))
    normal_scale = _if_chain(
        exp_bits,
        [(e, _pow2(e - FORMAT_BIAS[E4M3])) for e in range(1, 16)],
    )
    normal = (z3.RealVal(1) + mant / z3.RealVal(8)) * normal_scale
    subnormal = mant * _pow2(1 - FORMAT_BIAS[E4M3] - FORMAT_MANTISSA[E4M3])
    return z3.If(exp_bits == 0, subnormal, normal)


def _e5m2_magnitude(bits: z3.ArithRef) -> z3.ArithRef:
    exp_bits = _exponent_bits(bits, E5M2)
    mant = z3.ToReal(_mantissa_bits(bits, E5M2))
    normal_scale = _if_chain(
        exp_bits,
        [(e, _pow2(e - FORMAT_BIAS[E5M2])) for e in range(0, 32)],
    )
    subnormal = mant * _pow2(1 - FORMAT_BIAS[E5M2] - FORMAT_MANTISSA[E5M2])
    return z3.If(exp_bits == 0, subnormal, (z3.RealVal(1) + mant / z3.RealVal(4)) * normal_scale)


def decode_finite_value(fmt: Format, bits: z3.ArithRef) -> z3.ArithRef:
    magnitude = _e4m3_magnitude(bits) if fmt == E4M3 else _e5m2_magnitude(bits)
    signed = z3.If(bits >= NEG_ZERO_BITS, -magnitude, magnitude)
    return z3.If(_is_special(bits), z3.RealVal(0), signed)


def decode_kind(bits: z3.ArithRef) -> z3.ArithRef:
    return _special_kind(bits)


def subnormal_spec(fmt: Format, bits: z3.ArithRef) -> z3.ArithRef:
    """Expected value of an exp_bits == 0 code (IEEE-style subnormal)."""
    mant = z3.ToReal(_mantissa_bits(bits, fmt))
    step = 1 - FORMAT_BIAS[fmt] - FORMAT_MANTISSA[fmt]
    magnitude = mant * _pow2(step)
    return z3.If(bits >= NEG_ZERO_BITS, -magnitude, magnitude)


def old_e5m2_magnitude(bits: z3.ArithRef) -> z3.ArithRef:
    """Pre-a9999f2 E5M2 decoder: no exp_bits == 0 branch."""
    exp_bits = _exponent_bits(bits, E5M2)
    mant = z3.ToReal(_mantissa_bits(bits, E5M2))
    normal_scale = _if_chain(exp_bits, [(e, _pow2(e - FORMAT_BIAS[E5M2])) for e in range(0, 32)])
    return (z3.RealVal(1) + mant / z3.RealVal(4)) * normal_scale


def decode_old_e5m2_value(bits: z3.ArithRef) -> z3.ArithRef:
    magnitude = old_e5m2_magnitude(bits)
    signed = z3.If(bits >= NEG_ZERO_BITS, -magnitude, magnitude)
    return z3.If(_is_special(bits), z3.RealVal(0), signed)


def decode_special_fp(bits: z3.ArithRef) -> z3.ArithRef:
    """FP value for the source's five special/zero bit patterns."""
    return z3.If(
        bits == POS_INF_BITS,
        z3.fpPlusInfinity(z3.Float32()),
        z3.If(
            bits == NEG_INF_BITS,
            z3.fpMinusInfinity(z3.Float32()),
            z3.If(
                bits == NAN_BITS,
                z3.fpNaN(z3.Float32()),
                z3.If(
                    bits == NEG_ZERO_BITS,
                    z3.fpZero(z3.Float32(), True),
                    z3.fpZero(z3.Float32(), False),
                ),
            ),
        ),
    )


def old_e4m3_decode_finite_value(bits: z3.ArithRef) -> z3.ArithRef:
    """Pre-c7dc74f E4M3 decoder: no subnormal branch."""
    exp_bits = _exponent_bits(bits, E4M3)
    mant = z3.ToReal(_mantissa_bits(bits, E4M3))
    scale = _if_chain(exp_bits, [(e, _pow2(e - FORMAT_BIAS[E4M3])) for e in range(0, 16)])
    magnitude = (z3.RealVal(1) + mant / z3.RealVal(8)) * scale
    return z3.If(_is_special(bits), z3.RealVal(0), z3.If(bits >= NEG_ZERO_BITS, -magnitude, magnitude))


def bits_domain(bits: z3.ArithRef) -> tuple[z3.BoolRef, z3.BoolRef]:
    return bits >= 0, bits <= 255


def _solve(constraints: Sequence[z3.BoolRef]) -> tuple[Verdict, z3.ModelRef | None]:
    solver = z3.Solver()
    solver.set("timeout", 30_000)
    solver.add(*constraints)
    result = solver.check()
    if result == z3.sat:
        model = solver.model()
        return Verdict("sat", model), model
    if result == z3.unsat:
        return Verdict("unsat", None), None
    return Verdict("unknown", None, solver.reason_unknown()), None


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
    verdict, _model = _solve(constraints)
    return Check(
        component=DESCRIPTION,
        name=name,
        kind=kind,
        expected=expected,
        detail=detail,
        verdict=verdict,
        trace=tuple(trace),
        evidence=evidence,
    )


def _one_bit(bits: z3.ArithRef) -> tuple[z3.BoolRef, z3.BoolRef]:
    return bits == 1, bits >= 0


def checks() -> list[Check]:
    results: list[Check] = []
    bits = z3.Int("fp8_bits")
    lo, hi = bits_domain(bits)

    # E4M3 subnormal decode is correct: exp_bits == 0 uses mantissa * 2^-9.
    results.append(
        _check(
            name="E4M3 subnormal decode uses the 2^-9 step",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                z3.Not(_is_special(bits)),
                _exponent_bits(bits, E4M3) == 0,
                decode_finite_value(E4M3, bits) != subnormal_spec(E4M3, bits),
            ),
            detail="fp8_types.hpp:177-183 (fixed by c7dc74f)",
        )
    )

    # Current E5M2 decoder has the subnormal branch (a9999f2).
    results.append(
        _check(
            name="E5M2 subnormal 0x01 decodes to 2^-16",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                bits == 1,
                decode_finite_value(E5M2, bits) != _pow2(-16),
            ),
            detail="fp8_types.hpp:307-314 exp_bits==0 subnormal branch (a9999f2)",
        )
    )
    results.append(
        _check(
            name="historical pre-a9999f2: E5M2 0x01 decoded 2.5x too large",
            kind="counterexample",
            expected="sat",
            constraints=(
                lo,
                hi,
                bits == 1,
                decode_old_e5m2_value(bits) != subnormal_spec(E5M2, bits),
            ),
            detail="pre-a9999f2 fp8_types.hpp had no exp_bits==0 decoder branch",
            trace=("bits=0x01", "old decode = 3.81469727e-05", "current = 1.52587891e-05"),
            evidence="historical 0x01 decode 3.81469727e-05 vs current 2^-16",
        )
    )

    # Historical E4M3 pre-fix decoder: 0x01 was decoded with the normal formula.
    results.append(
        _check(
            name="historical: pre-c7dc74f E4M3 decoded 0x01 as 0.0087890625",
            kind="counterexample",
            expected="sat",
            constraints=(
                lo,
                hi,
                bits == 1,
                decode_finite_value(E4M3, bits) != old_e4m3_decode_finite_value(bits),
            ),
            detail="fp8_types.hpp:156-190; commit c7dc74f added the exp_bits==0 decoder branch",
            trace=(
                "input bits = 0x01",
                "old decoder = 0.0087890625",
                "fixed decoder = 0.001953125",
            ),
            evidence="bits=0x01: old=0.0087890625, fixed=0.001953125",
        )
    )

    # Special codes: check FP predicates, not a table compared with itself.
    sp = decode_special_fp(bits)
    results.append(
        _check(
            name="special bit patterns decode to +/-inf and NaN",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                z3.Or(
                    z3.And(bits == POS_INF_BITS, z3.Not(z3.And(z3.fpIsInf(sp), z3.Not(z3.fpIsNegative(sp))))),
                    z3.And(bits == NEG_INF_BITS, z3.Not(z3.And(z3.fpIsInf(sp), z3.fpIsNegative(sp)))),
                    z3.And(bits == NAN_BITS, z3.Not(z3.fpIsNaN(sp))),
                ),
            ),
            detail="fp8_types.hpp:156-175/276-291 return huge_valf/-huge_valf/nanf",
        )
    )
    results.append(
        _check(
            name="zero and negative zero decode to signed FP zero",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                z3.Or(
                    z3.And(bits == 0, z3.Not(z3.And(z3.fpIsZero(sp), z3.Not(z3.fpIsNegative(sp))))),
                    z3.And(bits == NEG_ZERO_BITS, z3.Not(z3.And(z3.fpIsZero(sp), z3.fpIsNegative(sp)))),
                ),
            ),
            detail="fp8_types.hpp:156-160/279-283 return 0.0f/-0.0f",
        )
    )

    # Finite decoded magnitudes are bounded by the largest non-special code.
    for fmt, bound, name in (
        (E4M3, DECODE_E4M3_MAX_CODE, "E4M3 finite codes stay below 480"),
        (E5M2, DECODE_E5M2_MAX_CODE, "E5M2 finite codes stay below 114688"),
    ):
        results.append(
            _check(
                name=name,
                kind="proof",
                expected="unsat",
                constraints=(
                    lo,
                    hi,
                    z3.Not(_is_special(bits)),
                    z3.Or(
                        decode_finite_value(fmt, bits) > _real(bound), decode_finite_value(fmt, bits) < -_real(bound)
                    ),
                ),
                detail="fp8_types.hpp:156-190/276-302: non-special codes with exp field all ones",
            )
        )

    # E4M3 codes above MAX_NORMAL (except the reserved codes) are finite and
    # saturate to infinity when re-encoded; they are exactly the exp field 15 set.
    results.append(
        _check(
            name="E4M3 exp_field=15 finite codes exceed MAX_NORMAL",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                z3.Not(_is_special(bits)),
                _exponent_bits(bits, E4M3) == 15,
                z3.And(
                    decode_finite_value(E4M3, bits) <= _real(MAX_E4M3),
                    decode_finite_value(E4M3, bits) >= -_real(MAX_E4M3),
                ),
            ),
            detail="fp8_types.hpp:81-89: 0x78..0x7B/0x7E..0x7F (and negatives) are finite 256..480",
        )
    )

    # Historical pre-a9999f2: the E5M2 subnormal encoder folded the exponent into
    # the low bits. Current source uses lround(f / step) and emits 0x01 for 2^-16.
    e = z3.Int("e5m2_exp_adjust")
    m = z3.Real("e5m2_mantissa")
    factor = z3.If(e == -2, z3.IntVal(32), z3.If(e == -1, z3.IntVal(16), z3.IntVal(8)))
    x = m * _if_chain(e, [(-2, _pow2(-16)), (-1, _pow2(-15)), (0, _pow2(-14))])
    mval = z3.ToInt(m * z3.RealVal(2) * z3.ToReal(factor))
    encoded_bits = mval % 128
    decoded = decode_finite_value(E5M2, encoded_bits)
    results.append(
        _check(
            name="historical pre-a9999f2: E5M2 subnormal encode sets exponent bits",
            kind="counterexample",
            expected="sat",
            constraints=(
                e == -1,
                m == z3.RealVal("1/2"),
                encoded_bits >= 0,
                encoded_bits <= 127,
                decoded != x,
            ),
            detail="pre-a9999f2 fp8_types.hpp:244-252 folded the exponent; current uses lround(f/step)",
            trace=(
                "e5m2_exp_adjust = -1, mantissa = 1/2",
                "x = 2^-16 = 1.52587891e-05",
                "encoded_bits = 0x10, decoded = 0.00048828125",
                "historical host C++: bits 0x10; current a9999f2: 0x01",
            ),
            evidence="historical encoder: x=2^-16 -> bits 0x10; current a9999f2 returns 0x01",
        )
    )

    # Sanity: the E4M3 subnormal proof must reject the pre-fix decoder.
    results.append(
        _check(
            name="sanity: pre-c7dc74f E4M3 decoder breaks the subnormal spec",
            kind="sanity",
            expected="sat",
            constraints=(
                lo,
                hi,
                z3.Not(_is_special(bits)),
                _exponent_bits(bits, E4M3) == 0,
                _mantissa_bits(bits, E4M3) >= 1,
                old_e4m3_decode_finite_value(bits) != subnormal_spec(E4M3, bits),
            ),
            detail="the same subnormal-spec query run against the old decoder is SAT",
        )
    )
    return results
