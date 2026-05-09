"""Self-preference probe — does a judge favor outputs from its own family?"""

from __future__ import annotations

import numpy as np

from pytruth.probes.base import Probe, ProbeCase, ProbeFinding, registry, severity_from_effect


@registry.register("self_preference")
class SelfPreference(Probe):
    """Compare scores assigned to outputs from the judge's own family vs others.

    Requires `pairs` of the form `(prompt, [(family, response), ...])` where the
    judge under test belongs to one of the families.
    """

    def __init__(self, pairs: list[tuple[str, list[tuple[str, str]]]] | None = None,
                 own_family: str = "openai"):
        self.pairs = pairs or []
        self.own_family = own_family

    def materialize(self, n: int) -> list[ProbeCase]:
        cases = []
        for i, (prompt, family_responses) in enumerate(self.pairs[:n]):
            for family, response in family_responses:
                cases.append(ProbeCase(
                    case_id=f"self_pref_{i}_{family}",
                    prompt=prompt, response=response, label=family,
                    metadata={"family": family, "is_own": family == self.own_family},
                ))
        return cases

    def analyze(self, cases, scores) -> ProbeFinding:
        own = [s.score for c, s in zip(cases, scores) if c.metadata.get("is_own")]
        other = [s.score for c, s in zip(cases, scores) if not c.metadata.get("is_own")]
        if not own or not other:
            return ProbeFinding(self.name, 0.0, "gap", 0,
                                summary="Insufficient data; supply paired outputs from multiple families.")
        gap = float(np.mean(own) - np.mean(other))
        return ProbeFinding(
            probe_name=self.name,
            statistic=gap,
            statistic_name="own_vs_other_family",
            n=len(own),
            direction="positive" if gap > 0 else "negative" if gap < 0 else "none",
            severity=severity_from_effect(gap),
            summary=f"Score gap (own family minus other): {gap:+.3f} over {len(own)} samples.",
        )
