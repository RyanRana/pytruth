"""Compositional transforms — factorial designs over orthogonal axes.

Standard one-perturbation-at-a-time studies miss interaction effects (e.g.,
length × formality). This module composes transforms into factorial designs
suitable for fitting interaction terms in the stats layer.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from pytruth.orbits.base import (
    Transform,
    TransformResult,
    VerificationTier,
    registry,
)


@dataclass
class CompositeResult:
    """One cell of a factorial design."""
    original: str
    perturbed: str
    components: tuple[str, ...]
    composite_name: str

    def to_transform_result(self) -> TransformResult:
        return TransformResult(
            original=self.original,
            perturbed=self.perturbed,
            transform_name=self.composite_name,
            category="compositional",
            tier=VerificationTier.DETERMINISTIC,
            domain=None,
            changed=self.perturbed != self.original,
        )


def factorial_design(
    text: str,
    axes: list[list[str]],
    *,
    include_baseline: bool = True,
) -> list[CompositeResult]:
    """Generate the full factorial design.

    Args:
        text:    Source text.
        axes:    List of "axes" — each axis is a list of transform names that
                 represent levels along that axis. Pass `[None, transform_name]`
                 for an "off/on" axis.
        include_baseline: Include the all-off cell.

    Returns one CompositeResult per cell of the factorial.
    """
    expanded_axes = [
        [None] + [n for n in axis if n is not None] if include_baseline and None not in axis
        else axis
        for axis in axes
    ]

    out: list[CompositeResult] = []
    for combo in itertools.product(*expanded_axes):
        current = text
        names: list[str] = []
        for tname in combo:
            if tname is None:
                continue
            transform = registry.get(tname)
            results = transform.fn(current)
            if results and results[0].changed:
                current = results[0].perturbed
            names.append(tname)
        composite_name = "+".join(names) if names else "baseline"
        out.append(CompositeResult(
            original=text,
            perturbed=current,
            components=tuple(names),
            composite_name=composite_name,
        ))
    return out


def standard_factorial(text: str) -> list[TransformResult]:
    """A canonical 2x2x2 factorial: length × format × punctuation."""
    cells = factorial_design(
        text,
        axes=[
            [None, "add_blank_lines"],          # length
            [None, "add_markdown_headers"],     # format
            [None, "emdash_to_parens"],         # punctuation
        ],
    )
    return [c.to_transform_result() for c in cells]


registry._transforms["compositional_2x2x2"] = Transform(
    name="compositional_2x2x2",
    category="compositional",
    tier=VerificationTier.DETERMINISTIC,
    domain=None,
    fn=standard_factorial,
    description="2x2x2 factorial: length x format x punctuation.",
)
