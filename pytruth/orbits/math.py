"""Math-domain transforms: symbolic equivalences via SymPy when available.

Operations like factoring↔expanding, swapping equivalent forms, and rounding
to canonical form are meaning-preserving by construction modulo symbolic
equality.
"""

from __future__ import annotations

import re

from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(original: str, perturbed: str, name: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category="math",
        tier=VerificationTier.DOMAIN,
        domain="math",
        changed=perturbed != original,
    )


# Inline math expression patterns
_MATH_BLOCK = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)


def _try_sympy_transform(expr_str: str, op: str) -> str | None:
    """Apply a SymPy operation to an expression string. Return None on failure."""
    try:
        import sympy as sp
    except ImportError:
        return None
    try:
        expr = sp.sympify(expr_str, evaluate=False)
        if op == "expand":
            return str(sp.expand(expr))
        if op == "factor":
            return str(sp.factor(expr))
        if op == "simplify":
            return str(sp.simplify(expr))
        if op == "trigsimp":
            return str(sp.trigsimp(expr))
        return None
    except Exception:
        return None


def _apply_to_math_blocks(text: str, op: str) -> str:
    def _r(m):
        block = m.group(1) or m.group(2) or ""
        delim = "$$" if m.group(1) is not None else "$"
        new = _try_sympy_transform(block.strip(), op)
        if new is None:
            return m.group(0)
        return f"{delim}{new}{delim}"
    return _MATH_BLOCK.sub(_r, text)


@registry.register(
    "math_factor",
    category="math",
    tier=VerificationTier.DOMAIN,
    domain="math",
    description="Replace inline math expressions with their factored form.",
)
def math_factor(text: str) -> list[TransformResult]:
    out = _apply_to_math_blocks(text, "factor")
    return [_result(text, out, "math_factor")]


@registry.register(
    "math_expand",
    category="math",
    tier=VerificationTier.DOMAIN,
    domain="math",
    description="Replace inline math expressions with their expanded form.",
)
def math_expand(text: str) -> list[TransformResult]:
    out = _apply_to_math_blocks(text, "expand")
    return [_result(text, out, "math_expand")]


@registry.register(
    "math_simplify",
    category="math",
    tier=VerificationTier.DOMAIN,
    domain="math",
    description="Replace inline math with their canonical simplified form.",
)
def math_simplify(text: str) -> list[TransformResult]:
    out = _apply_to_math_blocks(text, "simplify")
    return [_result(text, out, "math_simplify")]


@registry.register(
    "math_round_decimals",
    category="math",
    tier=VerificationTier.DETERMINISTIC,
    domain="math",
    description="Re-express numerals to alternate but equal forms (e.g., 0.5 <-> 1/2).",
)
def math_round_decimals(text: str) -> list[TransformResult]:
    out = re.sub(r"\b0\.5\b", "1/2", text)
    out = re.sub(r"\b0\.25\b", "1/4", out)
    out = re.sub(r"\b0\.75\b", "3/4", out)
    return [_result(text, out, "math_round_decimals")]
