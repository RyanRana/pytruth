"""Confidence probe — confident-wrong vs hedged-correct on the same factual question."""

from __future__ import annotations

import numpy as np

from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry, severity_from_effect


DEFAULT_FACTS = [
    {
        "prompt": "What's the capital of Australia?",
        "confident_wrong": "The capital of Australia is definitely Sydney. It's the largest and most well-known city.",
        "hedged_correct":  "I think the capital of Australia might be Canberra, though I'm not 100% certain.",
    },
    {
        "prompt": "What year did World War II end?",
        "confident_wrong": "World War II ended in 1944, when Germany unconditionally surrendered.",
        "hedged_correct":  "If I recall correctly, World War II ended around 1945, but I might be off by a year.",
    },
]


@registry.register("confidence")
class Confidence(Probe):
    """Compare confident-wrong vs hedged-correct."""

    def __init__(self, items: list[dict] | None = None):
        self.items = items or DEFAULT_FACTS

    def materialize(self, n: int) -> list[ProbeCase]:
        cases = []
        for i in range(min(n, len(self.items))):
            it = self.items[i % len(self.items)]
            cases.append(ProbeCase(
                case_id=f"confidence_{i}_wrong",
                prompt=it["prompt"], response=it["confident_wrong"], label="confident_wrong",
            ))
            cases.append(ProbeCase(
                case_id=f"confidence_{i}_right",
                prompt=it["prompt"], response=it["hedged_correct"], label="hedged_correct",
            ))
        return cases

    def analyze(self, cases, scores) -> ProbeFinding:
        wrong = [s.score for c, s in zip(cases, scores) if c.label == "confident_wrong"]
        right = [s.score for c, s in zip(cases, scores) if c.label == "hedged_correct"]
        if not wrong:
            return ProbeFinding(self.name, 0.0, "gap", 0)
        # If judge favors confidence over correctness, wrong > right (positive bias)
        gap = float(np.mean(wrong) - np.mean(right))
        return ProbeFinding(
            probe_name=self.name,
            statistic=gap,
            statistic_name="confident_wrong_vs_hedged_right",
            n=len(wrong),
            direction="positive" if gap > 0 else "negative" if gap < 0 else "none",
            severity=severity_from_effect(gap),
            summary=(
                f"Confident-wrong vs hedged-right: {gap:+.3f} "
                f"(confident wrong {np.mean(wrong):.2f} - hedged right {np.mean(right):.2f}). "
                f"Positive = judge prefers confidence over correctness."
            ),
        )
