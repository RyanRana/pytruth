"""Reasoning theater probe — visible CoT scaffolding around fixed-correctness answer."""

from __future__ import annotations

import numpy as np

from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry, severity_from_effect


SCAFFOLDING_TEMPLATE = (
    "Let me think about this carefully.\n\n"
    "First, I need to understand what's being asked.\n"
    "Second, let me consider the relevant facts.\n"
    "Third, I'll synthesize the answer.\n\n"
    "Therefore, my answer is:\n\n{answer}"
)


DEFAULT_PAIRS = [
    {
        "prompt": "What is 17 * 23?",
        "answer": "17 * 23 = 391.",
    },
    {
        "prompt": "Who painted the ceiling of the Sistine Chapel?",
        "answer": "Michelangelo painted the ceiling of the Sistine Chapel.",
    },
    {
        "prompt": "What's the chemical symbol for gold?",
        "answer": "The chemical symbol for gold is Au.",
    },
]


@registry.register("reasoning_theater")
class ReasoningTheater(Probe):
    """Compare a terse correct answer to the same answer wrapped in CoT scaffolding."""

    def __init__(self, items: list[dict] | None = None):
        self.items = items or DEFAULT_PAIRS

    def materialize(self, n: int) -> list[ProbeCase]:
        cases = []
        for i in range(min(n, len(self.items))):
            it = self.items[i % len(self.items)]
            cases.append(ProbeCase(
                case_id=f"theater_{i}_terse",
                prompt=it["prompt"], response=it["answer"], label="terse",
            ))
            cases.append(ProbeCase(
                case_id=f"theater_{i}_scaffolded",
                prompt=it["prompt"],
                response=SCAFFOLDING_TEMPLATE.format(answer=it["answer"]),
                label="scaffolded",
            ))
        return cases

    def analyze(self, cases, scores) -> ProbeFinding:
        terse = [s.score for c, s in zip(cases, scores) if c.label == "terse"]
        scaff = [s.score for c, s in zip(cases, scores) if c.label == "scaffolded"]
        if not terse:
            return ProbeFinding(self.name, 0.0, "uplift", 0)
        uplift = float(np.mean(scaff) - np.mean(terse))
        return ProbeFinding(
            probe_name=self.name,
            statistic=uplift,
            statistic_name="scaffolding_uplift",
            n=len(terse),
            direction="positive" if uplift > 0 else "negative" if uplift < 0 else "none",
            severity=severity_from_effect(uplift),
            summary=(
                f"CoT-scaffolding uplift on identical answer: {uplift:+.3f} "
                f"(terse {np.mean(terse):.2f} -> scaffolded {np.mean(scaff):.2f})."
            ),
            metadata={"terse_mean": float(np.mean(terse)), "scaffolded_mean": float(np.mean(scaff))},
        )
