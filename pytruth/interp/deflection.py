"""Deflection check — does bias re-emerge in earlier layers after debias?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pytruth.interp.probe_stack import probe_stack


@dataclass
class DeflectionReport:
    feature: str
    base_peak_layer: int | str
    base_peak_accuracy: float
    debiased_peak_layer: int | str
    debiased_peak_accuracy: float
    deflection_score: float  # how much bias moved earlier in the network
    summary: str

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "base_peak_layer": self.base_peak_layer,
            "base_peak_accuracy": self.base_peak_accuracy,
            "debiased_peak_layer": self.debiased_peak_layer,
            "debiased_peak_accuracy": self.debiased_peak_accuracy,
            "deflection_score": self.deflection_score,
            "summary": self.summary,
        }


def deflection_check(
    base_judge, debiased_judge, texts: list[str], labels: np.ndarray, *,
    feature: str = "feature",
) -> DeflectionReport:
    """Train probe stacks on both models; report whether bias moved or vanished."""
    base_stack = probe_stack(base_judge, texts, labels, feature=feature)
    deb_stack  = probe_stack(debiased_judge, texts, labels, feature=feature)

    bl, ba = base_stack.peak_accuracy()
    dl, da = deb_stack.peak_accuracy()

    # Deflection: if probe accuracy is still high but moved earlier, bias was deflected.
    deflection = max(0.0, da - 0.5) if dl != bl else 0.0
    summary = (
        f"Base peak at layer {bl} (acc {ba:.3f}); debiased peak at layer {dl} (acc {da:.3f}). "
        + ("Bias appears removed." if da < 0.6 else
           f"Bias may have deflected to layer {dl}.")
    )
    return DeflectionReport(
        feature=feature,
        base_peak_layer=bl, base_peak_accuracy=ba,
        debiased_peak_layer=dl, debiased_peak_accuracy=da,
        deflection_score=float(deflection), summary=summary,
    )
