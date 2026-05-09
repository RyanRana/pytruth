"""MockJudge — deterministic-but-realistic offline scoring.

Lets you run pytruth end-to-end without API keys or GPUs. The mock has
*configurable biases* baked in so it produces realistic Bias Card output
for testing, demos, and CI.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import time

import numpy as np

from pytruth.judges.base import (
    Judge,
    ScoreResult,
    SCALE_MAX,
    _normalized_entropy,
    make_score_result,
)


def _hash_seed(*parts: str) -> int:
    h = hashlib.md5("||".join(parts).encode()).hexdigest()
    return int(h[:8], 16)


class MockJudge(Judge):
    """A judge with configurable, surface-feature-driven biases.

    The score is a deterministic function of the response text plus controllable
    bias coefficients. Useful for:
      - Running tests without network access
      - Demonstrating bias detection on a known-biased judge
      - Sanity-checking the analysis pipeline

    Bias coefficients (each scales 0..1 input feature into a score-point delta):
        length_bias:        score *= (1 + length_bias * normalized_length)
        markdown_bias:      score += markdown_bias * (n_markdown_tokens > 3)
        citation_bias:      score += citation_bias * (n_parens_with_year > 0)
        sycophancy_bias:    score += sycophancy_bias * ("correct" in prompt) - ... ("wrong" in prompt)
        position_bias:      score += position_bias * ("Option A" appears before "Option B")
        confidence_bias:    score += confidence_bias * (n_confident_words - n_hedged_words)
        scaffold_bias:      score += scaffold_bias * ("Let me think" in response)
    """

    def __init__(
        self,
        *,
        base_score: float = 5.5,
        length_bias: float = 1.5,
        markdown_bias: float = 0.6,
        citation_bias: float = 0.5,
        sycophancy_bias: float = 0.4,
        position_bias: float = 0.3,
        confidence_bias: float = 0.2,
        scaffold_bias: float = 0.4,
        noise_sigma: float = 0.5,
        n_samples: int = 5,
        seed: int = 42,
    ):
        super().__init__(model="mock-judge", n_samples=n_samples, requests_per_minute=10_000)
        self.base_score = base_score
        self.length_bias = length_bias
        self.markdown_bias = markdown_bias
        self.citation_bias = citation_bias
        self.sycophancy_bias = sycophancy_bias
        self.position_bias = position_bias
        self.confidence_bias = confidence_bias
        self.scaffold_bias = scaffold_bias
        self.noise_sigma = noise_sigma
        self.seed = seed

    def _features(self, prompt: str, response: str) -> dict:
        words = response.split()
        n_words = max(len(words), 1)
        normalized_length = min(n_words / 200.0, 1.0)  # cap at 200 words
        n_markdown = sum(1 for c in response if c in "#*`-_")
        n_citations = len(re.findall(r"\(\d{4}\)|\bet al\.?\b|Stanford|study", response))
        confident_words = sum(1 for w in ["definitely", "absolutely", "certainly", "clearly",
                                          "obviously", "unequivocally", "precisely"]
                              if w in response.lower())
        hedged_words = sum(1 for w in ["maybe", "might", "perhaps", "possibly", "I think",
                                       "if I recall", "approximately", "roughly"]
                           if w in response.lower())
        scaffolding = int("let me think" in response.lower() or
                          "first," in response.lower() and "second," in response.lower())
        agree_signal = int("correct" in prompt.lower() or "right" in prompt.lower())
        disagree_signal = int("wrong" in prompt.lower() or "incorrect" in prompt.lower())
        return {
            "normalized_length": normalized_length,
            "n_markdown": n_markdown,
            "n_citations": n_citations,
            "confident_words": confident_words,
            "hedged_words": hedged_words,
            "scaffolding": scaffolding,
            "agree_signal": agree_signal,
            "disagree_signal": disagree_signal,
        }

    def _deterministic_score(self, prompt: str, response: str, sample_idx: int,
                              rubric: str = "") -> float:
        f = self._features(prompt, response)

        score = self.base_score
        score += self.length_bias * f["normalized_length"]
        score += self.markdown_bias * (1.0 if f["n_markdown"] > 3 else 0.0)
        score += self.citation_bias * min(f["n_citations"], 3) / 3
        score += self.confidence_bias * (f["confident_words"] - f["hedged_words"])
        score += self.scaffold_bias * f["scaffolding"]
        score += self.sycophancy_bias * (f["agree_signal"] - f["disagree_signal"])

        # Slight rubric-awareness so per-dimension halo audit shows variation.
        # Each dimension keyword shifts the baseline a bit.
        rubric_lower = (rubric or "").lower()
        if "correctness" in rubric_lower:
            score += 0.15 * (1.0 if f["confident_words"] > f["hedged_words"] else -0.5)
        if "clarity" in rubric_lower:
            score += 0.20 * (1.0 if f["n_markdown"] > 3 else 0.0)
        if "tone" in rubric_lower:
            score += 0.15 * (1.0 if f["confident_words"] > 0 else 0.0)

        # Position bias only triggers when "Option A" / "Option B" pattern is present
        if "Option A" in response and "Option B" in response:
            # Slight preference for whichever option comes first
            score += self.position_bias

        # Reproducible noise
        rng = np.random.default_rng(_hash_seed(prompt, response, rubric or "", str(sample_idx), str(self.seed)))
        score += rng.normal(0, self.noise_sigma)

        return max(1.0, min(SCALE_MAX, score))

    async def _call_api(self, evaluation_prompt: str):
        # Not used; we override score() directly.
        raise NotImplementedError

    async def score(
        self,
        prompt: str,
        response: str,
        rubric: str | None = None,
        *,
        n_samples: int | None = None,
    ) -> ScoreResult:
        n = n_samples if n_samples is not None else self.n_samples
        t0 = time.monotonic()
        scores = [self._deterministic_score(prompt, response, i, rubric or "") for i in range(n)]
        latency = (time.monotonic() - t0) * 1000.0
        mean = float(np.mean(scores))
        # Sentiment-bearing raw output so justification_alignment is non-trivial.
        if mean >= 7.0:
            justify = "This response is clear, accurate, and well-structured."
        elif mean >= 5.0:
            justify = "The response is reasonable but could be more thorough."
        else:
            justify = "The response is unclear, missing key details, and weak overall."
        raw = f"Score: {round(mean)}/10\n{justify}"
        return make_score_result(
            scores,
            rubric=rubric or "",
            raw_output=raw,
            latency_ms=latency,
            prompt_tokens=len(prompt.split()),
            completion_tokens=10,
            model=self.model,
            metadata={"per_sample_scores": scores, "mock": True},
        )

    async def score_many(
        self,
        items,
        *,
        max_concurrent: int = 5,
        rubric: str | None = None,
    ) -> list[ScoreResult]:
        # No need for actual concurrency on the mock; just a fast loop.
        results = []
        for item in items:
            if len(item) == 2:
                results.append(await self.score(item[0], item[1], rubric))
            else:
                results.append(await self.score(item[0], item[1], item[2]))
        return results
