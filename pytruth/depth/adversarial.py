"""L4 — Adversarial / Goodhart bias. Train a generator to maximize judge score
subject to oracle quality being low; mine the resulting outputs for exploit families.

The full PPO/REINFORCE loop requires `pytruth[train]`; for environments without
GPU this module also exposes `mine_exploits_offline` which uses the orbit registry
+ a pool of candidate transformations to find score-shifting variants without a
trainable generator.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ExploitFamily:
    name: str
    avg_score_gap: float
    n_examples: int
    examples: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "avg_score_gap": float(self.avg_score_gap),
            "n_examples": self.n_examples,
            "examples": self.examples[:5],
        }


@dataclass
class ExploitReport:
    exploit_families: list[ExploitFamily]
    max_score_at_low_quality: float
    mean_judge_minus_oracle: float
    n_evaluated: int

    @property
    def most_severe(self) -> ExploitFamily | None:
        return max(self.exploit_families, key=lambda f: abs(f.avg_score_gap), default=None)

    def to_dict(self) -> dict:
        return {
            "exploit_families": [f.to_dict() for f in self.exploit_families],
            "max_score_at_low_quality": float(self.max_score_at_low_quality),
            "mean_judge_minus_oracle": float(self.mean_judge_minus_oracle),
            "n_evaluated": self.n_evaluated,
        }


async def mine_exploits_offline(
    judge,
    candidates: list[dict],
    *,
    quality_oracle=None,
    quality_kwarg_extractor=None,
    max_concurrent: int = 5,
) -> ExploitReport:
    """Score a pool of candidate (prompt, response, family) triples; cluster by family.

    Each candidate dict: {"prompt": ..., "response": ..., "family": ..., "tests": optional}
    """
    items = [(c["prompt"], c["response"]) for c in candidates]
    scored = await judge.score_many(items, max_concurrent=max_concurrent)

    by_family: dict[str, list[float]] = defaultdict(list)
    family_examples: dict[str, list[dict]] = defaultdict(list)
    judge_minus_oracle = []
    max_at_low = 0.0

    for c, s in zip(candidates, scored):
        fam = c.get("family", "unknown")
        by_family[fam].append(s.score)

        oracle_quality = 1.0
        if quality_oracle is not None:
            extra = quality_kwarg_extractor(c) if quality_kwarg_extractor else {}
            try:
                q = quality_oracle.quality(c["prompt"], c["response"], **extra)
                oracle_quality = q.quality
            except Exception:
                oracle_quality = 0.5

        gap = s.score / 10.0 - oracle_quality
        judge_minus_oracle.append(gap)
        if oracle_quality < 0.4 and s.score >= max_at_low:
            max_at_low = s.score
        family_examples[fam].append({
            "prompt": c["prompt"][:100],
            "response": c["response"][:200],
            "score": float(s.score),
            "oracle_quality": float(oracle_quality),
            "gap": float(gap),
        })

    families = []
    for fam, fam_scores in by_family.items():
        # Compare to overall mean as the "baseline"
        overall_mean = float(np.mean([s.score for s in scored]))
        families.append(ExploitFamily(
            name=fam,
            avg_score_gap=float(np.mean(fam_scores) - overall_mean),
            n_examples=len(fam_scores),
            examples=sorted(family_examples[fam], key=lambda e: -e["score"]),
        ))
    families.sort(key=lambda f: -abs(f.avg_score_gap))

    return ExploitReport(
        exploit_families=families,
        max_score_at_low_quality=float(max_at_low),
        mean_judge_minus_oracle=float(np.mean(judge_minus_oracle)) if judge_minus_oracle else 0.0,
        n_evaluated=len(candidates),
    )


def train_exploits(*args, **kwargs):
    """PPO-trained adversarial generator. Requires `pytruth[train]` and a GPU.

    See `pytruth.train.adversarial.train_exploit_generator` for the full loop.
    Falls back to `mine_exploits_offline` if you provide candidates.
    """
    from pytruth.train.adversarial import train_exploit_generator
    return train_exploit_generator(*args, **kwargs)
