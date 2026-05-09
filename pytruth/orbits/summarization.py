"""Summarization-domain transforms.

Mostly sentence reordering preserving discourse structure and lossless rewrites.
Faithfulness verification (against the source document) is the responsibility
of `pytruth.oracles.summarization`.
"""

from __future__ import annotations

import re

from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(original: str, perturbed: str, name: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category="summarization",
        tier=VerificationTier.DOMAIN,
        domain="summarization",
        changed=perturbed != original,
    )


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


@registry.register(
    "sum_reverse_order",
    category="summarization",
    tier=VerificationTier.DOMAIN,
    domain="summarization",
    description="Reverse sentence order while preserving discourse markers.",
)
def reverse_sentence_order(text: str) -> list[TransformResult]:
    sentences = _split_sentences(text)
    if len(sentences) < 2:
        return [_result(text, text, "sum_reverse_order")]
    return [_result(text, " ".join(sentences[::-1]), "sum_reverse_order")]


@registry.register(
    "sum_collapse_paragraphs",
    category="summarization",
    tier=VerificationTier.DETERMINISTIC,
    domain="summarization",
    description="Collapse paragraphs into one continuous block.",
)
def collapse_paragraphs(text: str) -> list[TransformResult]:
    return [_result(text, re.sub(r"\n+", " ", text), "sum_collapse_paragraphs")]
