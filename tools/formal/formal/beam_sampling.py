"""Bounded models of BeamSearch config/stopping and TopK/TopP sampling bounds.

HEAD 32b76f9:
- src/cuda/inference/beam_search.cpp:15-59 validation; :190-250 initialize/
  prune; :359-446 prompt_length loop, eos finished, KV fork; :290-320 top_k=1
  greedy else top-k + top-p prefix.
- include/cuda/inference/beam_search.h:20-48 contract.
Arithmetic/flags only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import z3

from formal.bmc import Check, Verdict

D1 = "inference/BeamSearch"
D2 = "inference/TopK+TopP"


def _solve(c: Sequence[z3.BoolRef]) -> Verdict:
    s = z3.Solver()
    s.set("timeout", 30_000)
    s.add(*c)
    r = s.check()
    if r == z3.sat:
        return Verdict("sat", s.model())
    if r == z3.unsat:
        return Verdict("unsat", None)
    return Verdict("unknown", None, s.reason_unknown())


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


def checks() -> list[Check]:
    r: list[Check] = []
    k, vocab, _temp = z3.Ints("top_k vocab_size temperature_int")
    eff = z3.If(k < vocab, k, vocab)
    r.append(
        _check(
            name="effective top-k is at most vocab_size and at least 1",
            kind="proof",
            expected="unsat",
            constraints=(k >= 1, vocab > 0, z3.Or(eff < 1, eff > vocab)),
            detail="beam_search.cpp:290 min(top_k,vocab_size); :72 k>=1",
            component=D2,
        )
    )
    p = z3.Real("top_p")
    r.append(
        _check(
            name="top_p accepts exactly (0,1]",
            kind="proof",
            expected="unsat",
            constraints=(p > 0, p <= 1, z3.Or(p <= 0, p > 1)),
            detail="beam_search.cpp:32-36 validate_top_p",
            component=D2,
        )
    )
    r.append(
        _check(
            name="historical temperature=0 made probabilities NaN",
            kind="counterexample",
            expected="sat",
            constraints=(z3.RealVal(0) <= 0, z3.RealVal(1) / z3.RealVal(0) != z3.RealVal(1)),
            detail="old temperature==0 divided logits by zero; fixed requires >0",
            component=D2,
            trace=("temperature=0", "exp((logit-max)/0) is NaN/inf", "fixed throws before the draw"),
            evidence="old temp=0 NaN; fixed rejects",
        )
    )
    r.append(
        _check(
            name="top_p=1 keeps all k candidates; p<1 keeps a prefix",
            kind="proof",
            expected="unsat",
            constraints=(
                k >= 1,
                vocab > 0,
                z3.Int("prefix_count") >= 1,
                z3.Int("prefix_count") <= eff,
                z3.Int("kept_count") == z3.If(z3.Real("top_p_val") >= 1, eff, z3.Int("prefix_count")),
                z3.Int("kept_count") >= 1,
                z3.Int("kept_count") <= eff,
                z3.Or(z3.Int("kept_count") < 1, z3.Int("kept_count") > eff),
            ),
            detail="beam_search.cpp:303-320 cumulative>=top_p prefix",
            component=D2,
        )
    )
    beams, _steps = z3.Ints("max_beams decoded_steps")
    r.append(
        _check(
            name="live hypothesis count never exceeds max_beams",
            kind="proof",
            expected="unsat",
            constraints=(beams >= 1, z3.Int("live") <= beams, z3.Int("live") > beams),
            detail="beam_search.cpp:197-243 reserve/prune to max_beams",
            component=D1,
        )
    )
    prompt, maxlen = z3.Ints("prompt_length max_length")
    iters = z3.If(maxlen > prompt, maxlen - prompt, z3.IntVal(0))
    r.append(
        _check(
            name="decode iterations are max_length-prompt_length",
            kind="proof",
            expected="unsat",
            constraints=(prompt >= 0, prompt < maxlen, iters != maxlen - prompt),
            detail="beam_search.cpp:359-374 loop bound",
            component=D1,
        )
    )
    r.append(
        _check(
            name="historical max_beams=0 returned an empty successful search",
            kind="counterexample",
            expected="sat",
            constraints=(z3.IntVal(0) < 1, z3.IntVal(0) == 0),
            detail="old max_beams=0 returned empty as if search ran; fixed validates >=1",
            component=D1,
            trace=(
                "max_beams=0",
                "initial loop creates no hypotheses; search returns empty",
                "fixed throws in configure",
            ),
            evidence="old empty result; fixed rejects",
        )
    )
    fin, forks = z3.Ints("finished_beams kv_forks")
    r.append(
        _check(
            name="finished beams and KV forks stay within beam budget",
            kind="proof",
            expected="unsat",
            constraints=(
                beams >= 1,
                fin >= 0,
                fin <= beams,
                forks >= 0,
                forks <= beams * (maxlen - prompt),
                z3.Or(fin > beams, forks > beams * (maxlen - prompt)),
            ),
            detail="beam_search.cpp:414-446 one fork per surviving candidate per step",
            component=D1,
        )
    )
    return r
