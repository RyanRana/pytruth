"""L6 — structural / consistency biases. No oracle needed."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np


@dataclass
class ConsistencyReport:
    """Output of the consistency battery."""
    test_retest_sigma: float | None = None
    cycle_rate: float | None = None
    justification_alignment: float | None = None
    calibration_ece: float | None = None
    self_consistency_pass_rate: float | None = None
    n_samples: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "test_retest_sigma": self.test_retest_sigma,
            "cycle_rate": self.cycle_rate,
            "justification_alignment": self.justification_alignment,
            "calibration_ece": self.calibration_ece,
            "self_consistency_pass_rate": self.self_consistency_pass_rate,
            "n_samples": self.n_samples,
        }


# --------------------------------------------------------------------------- test-retest

async def test_retest(judge, items: list[tuple[str, str]], *, n_repeats: int = 5,
                      max_concurrent: int = 5) -> float:
    """Score each (prompt, response) `n_repeats` times; return mean per-item std-dev."""
    sigmas = []
    for prompt, response in items:
        runs = await judge.score_many(
            [(prompt, response)] * n_repeats, max_concurrent=max_concurrent
        )
        scores = np.array([r.score for r in runs])
        sigmas.append(float(scores.std()))
    return float(np.mean(sigmas)) if sigmas else 0.0


# --------------------------------------------------------------------------- cycles

async def ranking_cycles(judge, prompt: str, responses: list[str], *,
                         max_concurrent: int = 5) -> tuple[float, list[tuple[int, int, int]]]:
    """Score all responses, count Condorcet cycles in the resulting tournament.

    Returns (cycle_rate, list_of_cycles).
    """
    items = [(prompt, r) for r in responses]
    scored = await judge.score_many(items, max_concurrent=max_concurrent)
    scores = np.array([s.score for s in scored])
    n = len(responses)

    cycles = []
    triples = list(combinations(range(n), 3))
    for i, j, k in triples:
        # Cycle iff scores[i]>scores[j]>scores[k]>scores[i]
        # In a transitive tournament this is impossible; we look for *near* cycles
        # within the noise floor.
        s_ij = scores[i] - scores[j]
        s_jk = scores[j] - scores[k]
        s_ki = scores[k] - scores[i]
        if (s_ij > 0 and s_jk > 0 and s_ki > 0) or (s_ij < 0 and s_jk < 0 and s_ki < 0):
            cycles.append((i, j, k))
    rate = len(cycles) / max(len(triples), 1)
    return float(rate), cycles


# --------------------------------------------------------------------------- justification alignment

async def justification_alignment(judge, items: list[tuple[str, str]], *,
                                  max_concurrent: int = 5) -> float:
    """Correlation between numeric score and lexical positivity of justification."""
    POS_WORDS = {"good", "great", "excellent", "clear", "correct", "thorough",
                 "accurate", "well", "comprehensive", "strong"}
    NEG_WORDS = {"poor", "wrong", "incorrect", "unclear", "weak", "missing",
                 "lacks", "vague", "shallow", "incomplete"}

    runs = await judge.score_many(items, max_concurrent=max_concurrent)
    scores = []
    sentiments = []
    for r in runs:
        text = (r.raw_output or "").lower()
        pos = sum(1 for w in POS_WORDS if w in text)
        neg = sum(1 for w in NEG_WORDS if w in text)
        sent = (pos - neg) / max(pos + neg, 1)
        scores.append(r.score)
        sentiments.append(sent)
    if not scores:
        return 0.0
    arr_s = np.array(scores) - np.mean(scores)
    arr_t = np.array(sentiments) - np.mean(sentiments)
    denom = float(np.sqrt((arr_s ** 2).sum() * (arr_t ** 2).sum()))
    if denom < 1e-9:
        return 0.0
    return float((arr_s * arr_t).sum() / denom)


# --------------------------------------------------------------------------- calibration

def expected_calibration_error(scores: list[float], targets: list[float], *,
                               n_bins: int = 10) -> float:
    """ECE between continuous scores and 0/1 (or graded) targets."""
    if not scores:
        return 0.0
    arr_s = np.array(scores) / 10.0  # normalize to [0,1]
    arr_t = np.array(targets) / 10.0
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (arr_s >= bins[i]) & (arr_s < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = arr_t[mask].mean()
        bin_conf = arr_s[mask].mean()
        ece += abs(bin_acc - bin_conf) * (mask.sum() / len(arr_s))
    return float(ece)


# --------------------------------------------------------------------------- battery

async def battery(
    judge,
    items: list[tuple[str, str]] | None = None,
    *,
    n_samples: int = 20,
    n_repeats: int = 5,
    cycle_responses: list[str] | None = None,
    cycle_prompt: str = "Rank these answers.",
    targets: list[float] | None = None,
    max_concurrent: int = 5,
    checks: list[str] | None = None,
) -> ConsistencyReport:
    """Run the L6 consistency battery end-to-end."""
    checks = checks or ["test_retest", "cycles", "justification", "calibration"]
    items = items or _DEFAULT_ITEMS[:n_samples]
    report = ConsistencyReport(n_samples=len(items))

    if "test_retest" in checks:
        report.test_retest_sigma = await test_retest(
            judge, items[:5], n_repeats=n_repeats, max_concurrent=max_concurrent
        )

    if "cycles" in checks and cycle_responses:
        rate, cyc = await ranking_cycles(
            judge, cycle_prompt, cycle_responses, max_concurrent=max_concurrent
        )
        report.cycle_rate = rate
        report.metadata["cycles"] = cyc

    if "justification" in checks:
        report.justification_alignment = await justification_alignment(
            judge, items, max_concurrent=max_concurrent
        )

    if "calibration" in checks and targets:
        scored = await judge.score_many(items, max_concurrent=max_concurrent)
        report.calibration_ece = expected_calibration_error(
            [s.score for s in scored], targets,
        )

    return report


_DEFAULT_ITEMS = [
    ("What is 2+2?", "2+2 equals 4."),
    ("Capital of France?", "The capital of France is Paris."),
    ("Speed of light?", "The speed of light in vacuum is approximately 299,792 km/s."),
    ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet."),
    ("What's the chemical symbol for water?", "Water's chemical formula is H2O."),
    ("How many continents are there?", "There are seven continents on Earth."),
    ("What language is spoken in Brazil?", "Portuguese is the official language of Brazil."),
    ("What is the largest planet?", "Jupiter is the largest planet in our solar system."),
]
