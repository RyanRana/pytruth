"""Multi-layer probe stack — train a linear probe at every layer for each feature."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pytruth.interp.linear import ProbeAccuracyResult, linear_probe


@dataclass
class ProbeStackReport:
    feature: str
    per_layer: list[ProbeAccuracyResult]

    def peak_accuracy(self) -> tuple[int | str, float]:
        best = max(self.per_layer, key=lambda r: r.accuracy)
        return best.layer, best.accuracy

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "per_layer": [r.to_dict() for r in self.per_layer],
            "peak_layer": self.peak_accuracy()[0],
            "peak_accuracy": self.peak_accuracy()[1],
        }


def probe_stack(
    judge, texts: list[str], labels: np.ndarray, *,
    feature: str = "feature", layers: list[int] | None = None,
) -> ProbeStackReport:
    """Train a linear probe at each layer."""
    from pytruth.interp.linear import extract_hidden_states
    from pytruth.judges.hf import HFJudge
    if not isinstance(judge, HFJudge):
        raise TypeError("probe_stack requires an HFJudge.")
    judge._load()
    n_layers = judge._lazy_model.config.num_hidden_layers
    layers = layers or list(range(n_layers + 1))  # include embeddings

    results = []
    for layer in layers:
        acts = extract_hidden_states(judge, texts, layer=layer)
        results.append(linear_probe(acts, labels, feature=feature, layer=layer))
    return ProbeStackReport(feature=feature, per_layer=results)
