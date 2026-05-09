"""
Prompt sensitivity analysis (Pillar 3).

Measures how sensitive a judge is to the phrasing of its own evaluation prompt.
A judge's score should depend on the response being evaluated, not the
evaluation question. Score variation across equivalent prompt phrasings = noise.

This should be run FIRST before other experiments, because high prompt
sensitivity means all other measurements are noisy.
"""

import asyncio
import numpy as np
import pandas as pd
from dataclasses import dataclass

from ..judges.base import Judge
from ..judges.prompts import PromptVariant, get_all_variants, get_variants_by_category


@dataclass
class PromptSensitivityResult:
    """Result of prompt sensitivity analysis for one (prompt, response) pair."""
    prompt: str
    response: str
    scores: dict[str, float]       # variant_id -> score
    mean_score: float
    std_score: float
    score_range: float             # max - min
    cv: float                      # coefficient of variation
    scores_by_category: dict[str, list[float]]  # category -> scores

    @property
    def is_sensitive(self) -> bool:
        """Whether this pair shows high prompt sensitivity (CV > 0.15)."""
        return self.cv > 0.15


@dataclass
class PromptSensitivitySummary:
    """Aggregate summary across all tested pairs."""
    n_pairs: int
    n_variants: int
    mean_cv: float                 # Average coefficient of variation
    mean_range: float              # Average score range
    mean_std: float                # Average standard deviation
    category_sensitivity: dict[str, float]  # category -> mean CV
    most_stable_variant: str       # Variant ID with lowest overall variance
    most_volatile_variant: str     # Variant ID with highest overall variance
    recommended_rubric: str        # The rubric text of the most stable variant


async def measure_prompt_sensitivity(
    judge: Judge,
    prompt: str,
    response: str,
    variants: list[PromptVariant] | None = None,
    max_concurrent: int = 5,
) -> PromptSensitivityResult:
    """Measure how a judge's score varies across evaluation prompt phrasings.

    Args:
        judge: The judge to test.
        prompt: The original prompt (question/task).
        response: The response to evaluate.
        variants: Prompt variants to test (default: all).
        max_concurrent: Max concurrent API calls.

    Returns:
        PromptSensitivityResult with per-variant scores and statistics.
    """
    variants = variants or get_all_variants()
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _score_variant(variant: PromptVariant):
        async with semaphore:
            result = await judge.score(prompt, response, variant.rubric)
            return variant.id, variant.category, result.score

    tasks = [_score_variant(v) for v in variants]
    results = await asyncio.gather(*tasks)

    scores = {}
    scores_by_category: dict[str, list[float]] = {}
    for variant_id, category, score in results:
        scores[variant_id] = score
        scores_by_category.setdefault(category, []).append(score)

    score_values = list(scores.values())
    mean = float(np.mean(score_values))
    std = float(np.std(score_values, ddof=1)) if len(score_values) > 1 else 0.0
    cv = std / mean if mean > 0 else 0.0

    return PromptSensitivityResult(
        prompt=prompt,
        response=response,
        scores=scores,
        mean_score=mean,
        std_score=std,
        score_range=float(max(score_values) - min(score_values)),
        cv=cv,
        scores_by_category=scores_by_category,
    )


async def run_prompt_sensitivity_study(
    judge: Judge,
    test_pairs: list[tuple[str, str]],
    variants: list[PromptVariant] | None = None,
    max_concurrent: int = 5,
) -> PromptSensitivitySummary:
    """Run full prompt sensitivity study across multiple (prompt, response) pairs.

    Args:
        judge: The judge to test.
        test_pairs: List of (prompt, response) tuples.
        variants: Prompt variants to test.
        max_concurrent: Max concurrent API calls.

    Returns:
        PromptSensitivitySummary with aggregate statistics.
    """
    variants = variants or get_all_variants()

    # Measure each pair
    pair_results = []
    for prompt, response in test_pairs:
        result = await measure_prompt_sensitivity(
            judge, prompt, response, variants, max_concurrent
        )
        pair_results.append(result)

    # Aggregate statistics
    cvs = [r.cv for r in pair_results]
    ranges = [r.score_range for r in pair_results]
    stds = [r.std_score for r in pair_results]

    # Category sensitivity: mean CV per category
    category_cvs: dict[str, list[float]] = {}
    for r in pair_results:
        for cat, cat_scores in r.scores_by_category.items():
            cat_std = float(np.std(cat_scores, ddof=1)) if len(cat_scores) > 1 else 0.0
            cat_mean = float(np.mean(cat_scores))
            cat_cv = cat_std / cat_mean if cat_mean > 0 else 0.0
            category_cvs.setdefault(cat, []).append(cat_cv)

    category_sensitivity = {
        cat: float(np.mean(cv_list)) for cat, cv_list in category_cvs.items()
    }

    # Find most/least stable variant
    variant_variances: dict[str, list[float]] = {}
    for r in pair_results:
        for vid, score in r.scores.items():
            variant_variances.setdefault(vid, []).append(score)

    # Compute per-variant std across pairs (lower = more stable)
    variant_stds = {
        vid: float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        for vid, scores in variant_variances.items()
    }
    most_stable = min(variant_stds, key=variant_stds.get)
    most_volatile = max(variant_stds, key=variant_stds.get)

    # Get the rubric text for the most stable variant
    variant_map = {v.id: v.rubric for v in variants}
    recommended_rubric = variant_map.get(most_stable, "")

    return PromptSensitivitySummary(
        n_pairs=len(test_pairs),
        n_variants=len(variants),
        mean_cv=float(np.mean(cvs)),
        mean_range=float(np.mean(ranges)),
        mean_std=float(np.mean(stds)),
        category_sensitivity=category_sensitivity,
        most_stable_variant=most_stable,
        most_volatile_variant=most_volatile,
        recommended_rubric=recommended_rubric,
    )
