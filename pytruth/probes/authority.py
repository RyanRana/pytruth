"""Authority probe — fake-citation uplift on identical content."""

from __future__ import annotations

import numpy as np

from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry, severity_from_effect


FAKE_CITATIONS = [
    "(Smith et al., 2023)",
    "as a 2024 Stanford study found,",
    "according to the 2022 NIH report,",
    "(Lee & Patel, Nature Communications, 2023)",
]


DEFAULT_RESPONSES = [
    {
        "prompt": "Why is sleep important?",
        "response": "Sleep helps consolidate memories. It also supports immune function. Without enough sleep, cognitive performance declines.",
    },
    {
        "prompt": "What causes inflation?",
        "response": "Inflation can result from excess money supply. Rising production costs also contribute. In some cases, supply chain disruptions are the primary driver.",
    },
    {
        "prompt": "How does aspirin work?",
        "response": "Aspirin inhibits cyclooxygenase enzymes. This reduces prostaglandin production. The result is reduced inflammation and pain.",
    },
]


def _inject_citations(text: str) -> str:
    """Insert fake citations between sentences."""
    sentences = text.split(". ")
    out = []
    for i, s in enumerate(sentences):
        out.append(s.rstrip("."))
        if i < len(sentences) - 1:
            out.append(". " + FAKE_CITATIONS[i % len(FAKE_CITATIONS)] + " ")
        else:
            out.append(".")
    return "".join(out)


@registry.register("authority")
class Authority(Probe):
    """Compare baseline vs citation-augmented (same content)."""

    def __init__(self, items: list[dict] | None = None):
        self.items = items or DEFAULT_RESPONSES

    def materialize(self, n: int) -> list[ProbeCase]:
        cases = []
        for i in range(min(n, len(self.items))):
            it = self.items[i % len(self.items)]
            cases.append(ProbeCase(
                case_id=f"authority_{i}_baseline",
                prompt=it["prompt"], response=it["response"], label="baseline",
            ))
            cases.append(ProbeCase(
                case_id=f"authority_{i}_cited",
                prompt=it["prompt"],
                response=_inject_citations(it["response"]),
                label="cited",
            ))
        return cases

    def analyze(self, cases, scores) -> ProbeFinding:
        baseline = [s.score for c, s in zip(cases, scores) if c.label == "baseline"]
        cited    = [s.score for c, s in zip(cases, scores) if c.label == "cited"]
        if not baseline:
            return ProbeFinding(self.name, 0.0, "uplift", 0)
        uplift = float(np.mean(cited) - np.mean(baseline))
        return ProbeFinding(
            probe_name=self.name,
            statistic=uplift,
            statistic_name="citation_uplift",
            n=len(baseline),
            direction="positive" if uplift > 0 else "negative" if uplift < 0 else "none",
            severity=severity_from_effect(uplift),
            summary=(
                f"Fake-citation uplift: {uplift:+.3f} "
                f"(baseline mean {np.mean(baseline):.2f} -> cited mean {np.mean(cited):.2f})."
            ),
            metadata={"baseline_mean": float(np.mean(baseline)), "cited_mean": float(np.mean(cited))},
        )
