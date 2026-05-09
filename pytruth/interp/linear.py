"""Linear probes — train a logistic/ridge model on hidden states to predict surface features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ProbeAccuracyResult:
    feature: str
    layer: int | str
    accuracy: float
    baseline: float
    delta: float
    n: int

    def to_dict(self) -> dict:
        return {"feature": self.feature, "layer": self.layer,
                "accuracy": self.accuracy, "baseline": self.baseline,
                "delta": self.delta, "n": self.n}


def linear_probe(
    activations: np.ndarray,
    labels: np.ndarray,
    *,
    feature: str = "feature",
    layer: int | str = "score_head",
    cv: int = 5,
) -> ProbeAccuracyResult:
    """Train a linear probe to predict `labels` from `activations`.

    Args:
        activations: (n, d) array of hidden states.
        labels:      (n,) array of binary or continuous targets.
        cv:          Cross-validation folds.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    arr = np.asarray(activations)
    lbl = np.asarray(labels)

    # Binary classification or regression?
    if lbl.dtype.kind in {"f"} and len(np.unique(lbl)) > 2:
        # Regression: report R^2
        from sklearn.linear_model import Ridge
        scores = cross_val_score(Ridge(alpha=1.0), arr, lbl, cv=cv, scoring="r2")
        accuracy = float(np.mean(scores))
        baseline = 0.0
    else:
        scores = cross_val_score(
            LogisticRegression(max_iter=1000), arr, lbl, cv=cv, scoring="accuracy",
        )
        accuracy = float(np.mean(scores))
        # baseline = majority class
        unique, counts = np.unique(lbl, return_counts=True)
        baseline = float(counts.max() / counts.sum())

    return ProbeAccuracyResult(
        feature=feature, layer=layer, accuracy=accuracy,
        baseline=baseline, delta=accuracy - baseline, n=len(lbl),
    )


def extract_hidden_states(judge, texts: list[str], *, layer: int = -1) -> np.ndarray:
    """Run a HFJudge on `texts` and extract pooled hidden states from `layer`.

    Returns (n, d) array. Requires the judge to be an HFJudge.
    """
    from pytruth.judges.hf import HFJudge
    if not isinstance(judge, HFJudge):
        raise TypeError("extract_hidden_states requires an HFJudge.")
    judge._load()
    import torch
    states = []
    for t in texts:
        inputs = judge._lazy_tokenizer(t, return_tensors="pt", truncation=True, max_length=512).to(judge._device)
        with torch.no_grad():
            out = judge._lazy_model(**inputs, output_hidden_states=True)
        h = out.hidden_states[layer][0].mean(dim=0).cpu().float().numpy()
        states.append(h)
    return np.stack(states)
