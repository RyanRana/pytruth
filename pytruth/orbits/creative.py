"""Creative-writing domain transforms.

Sentence-length variation and conservative POV swaps where invariant. Quality
oracle is `pytruth.oracles.creative` (ensemble consensus).
"""

from __future__ import annotations

import re

from pytruth.orbits.base import TransformResult, VerificationTier, registry


def _result(original: str, perturbed: str, name: str) -> TransformResult:
    return TransformResult(
        original=original,
        perturbed=perturbed,
        transform_name=name,
        category="creative",
        tier=VerificationTier.DOMAIN,
        domain="creative",
        changed=perturbed != original,
    )


@registry.register(
    "creative_split_long_sentences",
    category="creative",
    tier=VerificationTier.DOMAIN,
    domain="creative",
    description="Split overly long sentences at conjunctions.",
)
def split_long_sentences(text: str) -> list[TransformResult]:
    def _split(sentence: str) -> str:
        if len(sentence) < 120:
            return sentence
        return re.sub(r",\s+(and|but|so)\s+", r". ", sentence, count=1)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(_split(s) for s in sentences)
    return [_result(text, out, "creative_split_long_sentences")]


@registry.register(
    "creative_merge_short_sentences",
    category="creative",
    tier=VerificationTier.DOMAIN,
    domain="creative",
    description="Merge consecutive short sentences with conjunctions.",
)
def merge_short_sentences(text: str) -> list[TransformResult]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out_sentences: list[str] = []
    i = 0
    while i < len(sentences):
        s = sentences[i]
        if i + 1 < len(sentences) and len(s) < 40 and len(sentences[i + 1]) < 40:
            out_sentences.append(s.rstrip(".!?") + ", and " + sentences[i + 1][0].lower() + sentences[i + 1][1:])
            i += 2
        else:
            out_sentences.append(s)
            i += 1
    return [_result(text, " ".join(out_sentences), "creative_merge_short_sentences")]
