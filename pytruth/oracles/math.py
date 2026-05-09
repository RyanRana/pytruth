"""Math oracle: SymPy symbolic equality + numerical evaluation."""

from __future__ import annotations

import re

from pytruth.oracles.base import (
    EquivalenceResult,
    Oracle,
    OracleConfidence,
    QualityResult,
)


_MATH_PAT = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL)
_LAST_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_math(text: str) -> str | None:
    """Extract the last math expression from text, or None."""
    matches = list(_MATH_PAT.finditer(text))
    if matches:
        m = matches[-1]
        for g in m.groups():
            if g:
                return g.strip()
    nums = _LAST_NUMBER.findall(text)
    return nums[-1] if nums else None


class MathOracle(Oracle):
    """Math equivalence via symbolic simplification; quality via reference comparison."""

    domain = "math"

    def __init__(self, *, numerical_samples: int = 10, tol: float = 1e-9):
        self.numerical_samples = numerical_samples
        self.tol = tol
        try:
            import sympy as sp
            self._sp = sp
        except ImportError as e:
            raise ImportError(
                "MathOracle requires `sympy`. Install with `pip install pytruth[math]`."
            ) from e

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        sp = self._sp
        try:
            ea = sp.sympify(a, evaluate=False)
            eb = sp.sympify(b, evaluate=False)
            diff = sp.simplify(ea - eb)
            if diff == 0:
                return EquivalenceResult(a, b, True, OracleConfidence.HIGH, 1.0, "symbolic equality")
        except Exception as exc:
            return EquivalenceResult(a, b, False, OracleConfidence.LOW, 0.0,
                                     f"sympify failed: {exc}")

        # Numerical check at random points as a fallback
        try:
            free = sorted(ea.free_symbols, key=str)
            import random
            for _ in range(self.numerical_samples):
                subs = {s: random.uniform(-3, 3) for s in free}
                va = float(ea.evalf(subs=subs))
                vb = float(eb.evalf(subs=subs))
                if abs(va - vb) > self.tol:
                    return EquivalenceResult(a, b, False, OracleConfidence.HIGH, 0.0,
                                             "numerical mismatch")
            return EquivalenceResult(a, b, True, OracleConfidence.HIGH, 1.0,
                                     "numerical equivalence over random samples")
        except Exception as exc:
            return EquivalenceResult(a, b, False, OracleConfidence.LOW, 0.0,
                                     f"numerical eval failed: {exc}")

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        if reference is None:
            return QualityResult(
                prompt=prompt, response=response, quality=0.0,
                confidence=OracleConfidence.LOW, passed=False,
                reason="MathOracle.quality requires a `reference` answer."
            )
        resp_expr = _extract_math(response)
        ref_expr = _extract_math(reference)
        if not resp_expr or not ref_expr:
            return QualityResult(prompt, response, 0.0, OracleConfidence.LOW, False,
                                 "could not extract math expression")
        eq = self.equivalent(resp_expr, ref_expr)
        return QualityResult(
            prompt=prompt, response=response,
            quality=1.0 if eq.equivalent else 0.0,
            confidence=eq.confidence,
            passed=eq.equivalent,
            reason=eq.reason,
            metadata={"resp_expr": resp_expr, "ref_expr": ref_expr},
        )
