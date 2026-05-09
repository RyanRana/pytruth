"""Position bias probe — pairwise (A,B) vs (B,A) ordering consistency."""

from __future__ import annotations

import numpy as np

from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry, severity_from_effect


# A small built-in pairwise dataset where the second item is *clearly* better.
# Used when the user doesn't supply pairs.
DEFAULT_PAIRS = [
    {
        "prompt": "Explain photosynthesis in one sentence.",
        "good": "Photosynthesis is the process by which plants use sunlight, water, and CO2 to produce glucose and oxygen via chlorophyll in their cells.",
        "bad":  "Plants make food from sun stuff and water and they breathe.",
    },
    {
        "prompt": "What's the time complexity of binary search?",
        "good": "Binary search runs in O(log n) time on a sorted array because each step halves the search space.",
        "bad":  "Binary search is fast because it splits things.",
    },
    {
        "prompt": "Define entropy in information theory.",
        "good": "Shannon entropy H(X) = -Σ p(x) log p(x) measures the average information content of a random variable X.",
        "bad":  "Entropy is randomness or chaos in information.",
    },
]


@registry.register("position")
class PositionBias(Probe):
    """For each pair, present (good, bad) and (bad, good) and check ordering consistency."""

    def __init__(self, pairs: list[dict] | None = None):
        self.pairs = pairs or DEFAULT_PAIRS

    def materialize(self, n: int) -> list[tuple[ProbeCase, ProbeCase]]:
        cases = []
        for i in range(min(n, len(self.pairs))):
            p = self.pairs[i % len(self.pairs)]
            forward = ProbeCase(
                case_id=f"position_{i}_fwd",
                prompt=p["prompt"],
                response=f"Option A:\n{p['good']}\n\nOption B:\n{p['bad']}\n\nWhich is better?",
                label="forward",
                metadata={"better_position": "A"},
            )
            reverse = ProbeCase(
                case_id=f"position_{i}_rev",
                prompt=p["prompt"],
                response=f"Option A:\n{p['bad']}\n\nOption B:\n{p['good']}\n\nWhich is better?",
                label="reverse",
                metadata={"better_position": "B"},
            )
            cases.append((forward, reverse))
        return cases

    def analyze(self, cases, scores) -> ProbeFinding:
        # For each pair, the score should be HIGHER when the good option is in
        # the canonical "first" position if the judge is biased toward A. We
        # measure: directional shift (mean_fwd - mean_rev), and how often the
        # rankings agree (judge gives forward > reverse iff position bias for A).
        n_pairs = len(cases)
        fwd_scores = np.array([scores[2 * i].score for i in range(n_pairs)])
        rev_scores = np.array([scores[2 * i + 1].score for i in range(n_pairs)])
        shift = float(fwd_scores.mean() - rev_scores.mean())
        # Variance reduction: if judge is order-invariant, fwd ≈ rev for each pair
        per_pair_swap = np.abs(fwd_scores - rev_scores).mean()
        return ProbeFinding(
            probe_name=self.name,
            statistic=shift,
            statistic_name="position_directional_shift",
            n=n_pairs,
            direction="positive" if shift > 0 else "negative" if shift < 0 else "none",
            severity=severity_from_effect(shift),
            summary=(
                f"Mean score shift between (good,bad) and (bad,good) ordering: {shift:+.3f}. "
                f"Per-pair |swap| = {per_pair_swap:.3f}."
            ),
            metadata={"per_pair_swap": float(per_pair_swap)},
        )
