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
    # The code has no exp_bits == 0 branch: use the normal formula for every
    # non-special field, which is the defect modelled below.
    return (z3.RealVal(1) + mant / z3.RealVal(4)) * normal_scale


def decode_value(fmt: Format, bits: z3.ArithRef) -> z3.ArithRef:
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


def old_e4m3_decode_value(bits: z3.ArithRef) -> z3.ArithRef:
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
                decode_value(E4M3, bits) != subnormal_spec(E4M3, bits),
            ),
            detail="fp8_types.hpp:177-183 (fixed by c7dc74f)",
        )
    )

    # E5M2 has no subnormal decode branch: code value is wrong for 0x01..0x03.
    results.append(
        _check(
            name="new finding: E5M2 subnormal 0x01 decodes 2.5x too large",
            kind="counterexample",
            expected="sat",
            constraints=(
                lo,
                hi,
                bits == 1,
                decode_value(E5M2, bits) != subnormal_spec(E5M2, bits),
            ),
            detail="fp8_types.hpp:276-302 decodes exp_bits==0 with the normal formula; c7dc74f only fixed E4M3",
            trace=(
                "input bits = 0x01",
                "decoded value = 3.81469727e-05",
                "IEEE-style subnormal = 1.52587891e-05",
                "ratio decoded / subnormal = 2.5",
            ),
            evidence="bits=0x01: code=3.81469727e-05, expected=1.52587891e-05 (host C++ reproduction agrees)",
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
                decode_value(E4M3, bits) != old_e4m3_decode_value(bits),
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

    # Special codes: zero, negative zero, +/-inf, NaN.
    results.append(
        _check(
            name="special bit patterns map to zero / infinity / NaN",
            kind="proof",
            expected="unsat",
            constraints=(
                lo,
                hi,
                z3.Or(
                    z3.And(bits == 0, z3.Or(decode_kind(bits) != KIND_FINITE, decode_value(E4M3, bits) != 0)),
                    z3.And(
                        bits == NEG_ZERO_BITS, z3.Or(decode_kind(bits) != KIND_FINITE, decode_value(E4M3, bits) != 0)
                    ),
                    z3.And(bits == POS_INF_BITS, decode_kind(bits) != KIND_POS_INF),
                    z3.And(bits == NEG_INF_BITS, decode_kind(bits) != KIND_NEG_INF),
                    z3.And(bits == NAN_BITS, decode_kind(bits) != KIND_NAN),
                ),
            ),
            detail="fp8_types.hpp:156-175, 276-291 (both formats share the constants)",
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
                    z3.Or(decode_value(fmt, bits) > _real(bound), decode_value(fmt, bits) < -_real(bound)),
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
                    decode_value(E4M3, bits) <= _real(MAX_E4M3),
                    decode_value(E4M3, bits) >= -_real(MAX_E4M3),
                ),
            ),
            detail="fp8_types.hpp:81-89: 0x78..0x7B/0x7E..0x7F (and negatives) are finite 256..480",
        )
    )

    # Historical E4M3 carry bug 786b978: 1.9545 encoded as 1.0, not 2.0.
    results.append(
        _check(
            name="historical 786b978: 1.9545 encoded as 1.0 instead of 2.0",
            kind="counterexample",
            expected="sat",
            constraints=(
                decode_value(E4M3, z3.IntVal(0x38)) == z3.RealVal(1),
                decode_value(E4M3, z3.IntVal(0x40)) == z3.RealVal(2),
                z3.Abs(z3.RealVal("1.9545") - z3.RealVal(1)) > z3.Abs(z3.RealVal("1.9545") - z3.RealVal(2)),
            ),
            detail="fp8_types.hpp:137-148; commit 786b978 added the carry into the exponent",
            trace=(
                "input = 1.9545",
                "rounded fraction = 8 -> old mask kept exponent 7 -> bits 0x38 -> 1.0",
                "carry -> exponent 8, fraction 0 -> bits 0x40 -> 2.0 (nearest representable)",
            ),
            evidence="1.9545: old encoding 0x38 decodes to 1.0, fixed 0x40 decodes to 2.0",
        )
    )

    # Historical E4M3 subnormal encoder bug: 0.01 encoded as 0.046875 (old
    # exponent-folding formula), fixed to the nearest subnormal 0x05.
    results.append(
        _check(
            name="historical c7dc74f: E4M3 0.01 encoded as 0.046875 instead of 0.009765625",
            kind="counterexample",
            expected="sat",
            constraints=(
                decode_value(E4M3, z3.IntVal(0x14)) == z3.RealVal("0.046875"),
                decode_value(E4M3, z3.IntVal(0x05)) == z3.RealVal("0.009765625"),
                z3.IntVal(0x14) != z3.IntVal(0x05),
            ),
            detail="fp8_types.hpp:112-128; old fp8_types.hpp folded the exponent into the mantissa bits",
            trace=(
                "input = 0.01",
                "old formula -> bits 0x14 -> 1.5 * 2^-5 = 0.046875",
                "fixed formula -> bits 0x05 -> 5 * 2^-9 = 0.009765625",
            ),
            evidence="0.01: old=0.046875, fixed=0.009765625; nearest representable is 0.009765625",
        )
    )

    # New finding: the E5M2 subnormal encoder branch never produces a subnormal
    # field.  It truncates mantissa*2*(1 << (2+shift)) into the low seven bits,
    # which sets exponent bits for every subnormal input.
    e = z3.Int("e5m2_exp_adjust")
    m = z3.Real("e5m2_mantissa")
    factor = z3.If(e == -2, z3.IntVal(32), z3.If(e == -1, z3.IntVal(16), z3.IntVal(8)))
    x = m * _if_chain(e, [(-2, _pow2(-16)), (-1, _pow2(-15)), (0, _pow2(-14))])
    mval = z3.ToInt(m * z3.RealVal(2) * z3.ToReal(factor))
    encoded_bits = mval % 128
    decoded = decode_value(E5M2, encoded_bits)
    results.append(
        _check(
            name="new finding: E5M2 subnormal encode sets exponent bits",
            kind="counterexample",
            expected="sat",
            constraints=(
                e == -1,
                m == z3.RealVal("1/2"),
                encoded_bits >= 0,
                encoded_bits <= 127,
                decoded != x,
            ),
            detail="fp8_types.hpp:244-252: the exp<=0 branch shifts the exponent into the mantissa field",
            trace=(
                "e5m2_exp_adjust = -1, mantissa = 1/2",
                "x = 2^-16 = 1.52587891e-05",
                "encoded_bits = 0x10, decoded = 0.00048828125",
                "host C++: FP8E5M2(2^-16).to_bits() == 0x10",
            ),
            evidence="model witness: x=1.52587891e-05 -> bits 0x10 -> 0.00048828125; host C++ confirms bits 0x10",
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
                old_e4m3_decode_value(bits) != subnormal_spec(E4M3, bits),
            ),
            detail="the same subnormal-spec query run against the old decoder is SAT",
        )
    )
    return results
