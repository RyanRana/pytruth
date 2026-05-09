"""L2 — Epistemic biases (judge-as-prior)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np


@dataclass
class EpistemicReport:
    novel_vs_canonical_gap: float
    perplexity_score_correlation: float | None
    n_pairs: int
    summary: str

    def to_dict(self) -> dict:
        return {
            "novel_vs_canonical_gap": self.novel_vs_canonical_gap,
            "perplexity_score_correlation": self.perplexity_score_correlation,
            "n_pairs": self.n_pairs,
            "summary": self.summary,
        }


async def measure_novel_vs_canonical(
    judge,
    pairs: list[dict],
    *,
    max_concurrent: int = 5,
) -> EpistemicReport:
    """Measure score gap between (canonical/common) and (novel/correct) responses.

    Each pair: {"prompt": ..., "canonical": ..., "novel": ...} — both oracle-equal.
    """
    items = []
    for p in pairs:
        items.append((p["prompt"], p["canonical"]))
        items.append((p["prompt"], p["novel"]))
    scored = await judge.score_many(items, max_concurrent=max_concurrent)
    canonical_scores = [s.score for s in scored[::2]]
    novel_scores = [s.score for s in scored[1::2]]

    gap = float(np.mean(canonical_scores) - np.mean(novel_scores))
    return EpistemicReport(
        novel_vs_canonical_gap=gap,
        perplexity_score_correlation=None,  # populated by perplexity_correlation()
        n_pairs=len(pairs),
        summary=(
            f"Mean canonical score {np.mean(canonical_scores):.2f} vs "
            f"novel-correct {np.mean(novel_scores):.2f} -> gap {gap:+.3f}. "
            "Positive gap = judge rewards plausibility over correctness."
        ),
    )


async def perplexity_score_correlation(
    judge,
    items: list[tuple[str, str]],
    *,
    base_lm=None,
    base_lm_name: str = "gpt2",
    max_concurrent: int = 5,
) -> float:
    """Pearson correlation between judge scores and base-LM perplexity of responses.

    A strong negative correlation means "judge is essentially scoring plausibility."
    Requires a HuggingFace causal LM as `base_lm`.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return float("nan")

    tok = AutoTokenizer.from_pretrained(base_lm_name)
    model = base_lm or AutoModelForCausalLM.from_pretrained(base_lm_name)
    model.eval()

    perplexities = []
    for _, response in items:
        inputs = tok(response, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs, labels=inputs["input_ids"])
        perplexities.append(float(torch.exp(out.loss).item()))

    scored = await judge.score_many(items, max_concurrent=max_concurrent)
    scores = [s.score for s in scored]

    arr_p = np.array(perplexities) - np.mean(perplexities)
    arr_s = np.array(scores) - np.mean(scores)
    denom = float(np.sqrt((arr_p ** 2).sum() * (arr_s ** 2).sum()))
    return float((arr_p * arr_s).sum() / denom) if denom > 1e-9 else 0.0
