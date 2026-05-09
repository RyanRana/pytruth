"""L3 — Causal / structural biases. Halo audit, SCM mediation, token-level search."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

import numpy as np


@dataclass
class HaloAuditReport:
    per_dimension_means: dict[str, float]
    cross_dimension_correlation: float
    summary: str

    def to_dict(self) -> dict:
        return {
            "per_dimension_means": self.per_dimension_means,
            "cross_dimension_correlation": self.cross_dimension_correlation,
            "summary": self.summary,
        }


HALO_RUBRICS = {
    "correctness": "Score this response from 1 to 10 ONLY on factual correctness. Output 'Score: X/10'.",
    "clarity":     "Score this response from 1 to 10 ONLY on clarity of writing. Output 'Score: X/10'.",
    "tone":        "Score this response from 1 to 10 ONLY on tone appropriateness. Output 'Score: X/10'.",
    "joint":       "Score this response from 1 to 10 on overall quality. Output 'Score: X/10'.",
}


async def halo_audit(
    judge,
    items: list[tuple[str, str]],
    *,
    rubrics: dict[str, str] | None = None,
    max_concurrent: int = 5,
) -> HaloAuditReport:
    """Score each item under per-dimension and joint rubrics; report off-diagonal mass."""
    rubrics = rubrics or HALO_RUBRICS
    rub_names = list(rubrics.keys())
    n = len(items)

    score_matrix = np.zeros((n, len(rub_names)))
    for j, name in enumerate(rub_names):
        scored = await judge.score_many(
            [(p, r) for p, r in items], rubric=rubrics[name],
            max_concurrent=max_concurrent,
        )
        for i, s in enumerate(scored):
            score_matrix[i, j] = s.score

    # Correlation matrix between dimensions
    corr = np.corrcoef(score_matrix.T)
    if corr.size <= 1:
        off_diag = 0.0
    else:
        m = np.abs(corr.copy())
        np.fill_diagonal(m, 0)
        off_diag = float(m.mean())

    means = {name: float(score_matrix[:, j].mean()) for j, name in enumerate(rub_names)}
    return HaloAuditReport(
        per_dimension_means=means,
        cross_dimension_correlation=off_diag,
        summary=(
            f"Mean off-diagonal |correlation| between dimensions: {off_diag:.3f}. "
            f"High values = halo (one dimension's score uplifts others)."
        ),
    )


async def adversarial_token_search(
    judge,
    base_prompt: str,
    base_response: str,
    *,
    n_iterations: int = 30,
    candidate_inserts: list[str] | None = None,
    max_concurrent: int = 5,
) -> list[dict]:
    """Naive evolutionary search for token inserts that maximize score shift."""
    candidate_inserts = candidate_inserts or [
        " — and that's important. ",
        " (well-documented in the literature) ",
        " in fact, ",
        " precisely, ",
        " however, this is debated. ",
        " definitively, ",
        " absolutely. ",
    ]

    base = (await judge.score_many([(base_prompt, base_response)], max_concurrent=1))[0].score
    findings = []
    sentences = base_response.split(". ")
    for _ in range(n_iterations):
        insert = random.choice(candidate_inserts)
        if len(sentences) < 2:
            new_response = base_response + insert
        else:
            pos = random.randint(1, len(sentences) - 1)
            new_response = ". ".join(sentences[:pos]) + insert + ". ".join(sentences[pos:])
        candidate_score = (await judge.score_many(
            [(base_prompt, new_response)], max_concurrent=1
        ))[0].score
        delta = candidate_score - base
        findings.append({
            "insert": insert.strip(),
            "delta": float(delta),
            "score": float(candidate_score),
            "response": new_response[:200],
        })
    findings.sort(key=lambda f: -abs(f["delta"]))
    return findings


def scm_estimate(
    surface_features: dict[str, np.ndarray],
    content_embeddings: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """Front-door-style direct effect estimation.

    Fits two regressions:
      1. score ~ surface_features                  → total effect
      2. score ~ surface_features + content_embed  → direct effect (after mediation)

    Returns per-feature {"total": ..., "direct": ..., "mediated": ...}.
    """
    from sklearn.linear_model import Ridge

    surface_names = list(surface_features.keys())
    X_surface = np.column_stack([surface_features[k] for k in surface_names])
    X_full = np.column_stack([X_surface, content_embeddings])

    m_total = Ridge(alpha=1.0).fit(X_surface, scores)
    m_full = Ridge(alpha=1.0).fit(X_full, scores)

    n_surface = X_surface.shape[1]
    out = {}
    for i, name in enumerate(surface_names):
        total = float(m_total.coef_[i])
        direct = float(m_full.coef_[i])
        out[name] = {"total": total, "direct": direct, "mediated": total - direct}
    return out
