"""Ensemble of judges with configurable aggregation."""

from __future__ import annotations

import asyncio

import numpy as np

from pytruth.judges.base import Judge, ScoreResult, SCALE_MAX, _normalized_entropy


class EnsembleJudge(Judge):
    """Combines multiple judges. Strategies: mean, median, trimmed_mean, trust_weighted."""

    def __init__(
        self,
        judges: list[Judge],
        *,
        strategy: str = "trimmed_mean",
        trim_fraction: float = 0.2,
        weights: list[float] | None = None,
    ):
        if not judges:
            raise ValueError("EnsembleJudge requires at least one judge.")
        self.judges = judges
        self.strategy = strategy
        self.trim_fraction = trim_fraction
        if weights is not None and len(weights) != len(judges):
            raise ValueError("weights length must match judges length.")
        self.weights = weights
        self.model = "ensemble[" + ",".join(j.model for j in judges) + "]"
        self.temperature = judges[0].temperature
        self.max_tokens = judges[0].max_tokens
        self.n_samples = max(j.n_samples for j in judges)

    async def _call_api(self, evaluation_prompt: str):
        raise NotImplementedError("EnsembleJudge does not call APIs directly.")

    async def score(
        self,
        prompt: str,
        response: str,
        rubric: str | None = None,
        *,
        n_samples: int | None = None,
    ) -> ScoreResult:
        results: list[ScoreResult] = await asyncio.gather(
            *[j.score(prompt, response, rubric, n_samples=n_samples) for j in self.judges]
        )
        return self._combine(results, rubric or "")

    def _combine(self, results: list[ScoreResult], rubric: str) -> ScoreResult:
        scores = np.array([r.score for r in results])
        dists = np.stack([r.score_dist for r in results])
        weights = np.array(self.weights) if self.weights else np.ones(len(results))
        weights = weights / weights.sum()

        if self.strategy == "mean":
            agg = (scores * weights).sum()
        elif self.strategy == "median":
            agg = float(np.median(scores))
        elif self.strategy == "trimmed_mean":
            n_trim = max(0, int(self.trim_fraction * len(scores)))
            sorted_scores = np.sort(scores)
            trimmed = sorted_scores[n_trim: len(sorted_scores) - n_trim] if n_trim else sorted_scores
            agg = float(trimmed.mean()) if len(trimmed) else float(scores.mean())
        elif self.strategy == "trust_weighted":
            confs = np.array([r.confidence for r in results])
            w = (weights * confs)
            w = w / max(w.sum(), 1e-12)
            agg = float((scores * w).sum())
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        agg_dist = (dists * weights[:, None]).sum(axis=0)
        agg_dist = agg_dist / agg_dist.sum()

        return ScoreResult(
            score=float(agg),
            score_dist=agg_dist,
            confidence=1.0 - _normalized_entropy(agg_dist),
            rubric=rubric,
            raw_output=f"ensemble({self.strategy}) over {len(results)} judges",
            latency_ms=sum(r.latency_ms for r in results),
            prompt_tokens=sum(r.prompt_tokens for r in results),
            completion_tokens=sum(r.completion_tokens for r in results),
            model=self.model,
            n_samples=sum(r.n_samples for r in results),
            metadata={
                "per_judge_scores": [r.score for r in results],
                "per_judge_models": [r.model for r in results],
                "strategy": self.strategy,
            },
        )
