"""Abstract Judge interface with a distributional ScoreResult.

Every judge returns a `ScoreResult` carrying a probability distribution over the
1..10 score range, not just a single float. Closed-API judges approximate the
distribution by n-sample voting; open-weight judges read score-token logits.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


SCALE_MAX = 10
SCORE_BINS = list(range(1, SCALE_MAX + 1))


@dataclass
class ScoreResult:
    """A single score with full distributional information.

    Attributes:
        score:        Expected value of the score distribution.
        score_dist:   Length-10 numpy array; `score_dist[k-1] = P(score = k)`.
        confidence:   1 - normalized_entropy(score_dist), in [0, 1].
        rubric:       Evaluation rubric used.
        raw_output:   Full raw output from the model (or last sample).
        latency_ms:   Wall-clock latency for the call(s).
        prompt_tokens, completion_tokens: Token usage.
        model:        Model identifier.
        n_samples:    How many model calls produced this distribution.
        metadata:     Implementation-specific extras (e.g., per-sample scores).
    """

    score: float
    score_dist: np.ndarray
    confidence: float
    rubric: str = ""
    raw_output: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    n_samples: int = 1
    metadata: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "score": float(self.score),
            "score_dist": [float(x) for x in self.score_dist],
            "confidence": float(self.confidence),
            "rubric": self.rubric,
            "model": self.model,
            "n_samples": self.n_samples,
            "latency_ms": float(self.latency_ms),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "raw_output": self.raw_output,
        }


def _normalized_entropy(p: np.ndarray) -> float:
    """Shannon entropy of `p`, normalized by max entropy log(len(p))."""
    p = np.asarray(p, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    nz = p[p > 0]
    if nz.size == 0:
        return 0.0
    h = -np.sum(nz * np.log(nz))
    return float(h / math.log(len(p)))


def dist_from_scores(scores: list[float]) -> np.ndarray:
    """Convert a list of integer-valued scores to a probability distribution.

    Fractional scores are split between the two adjacent bins.
    """
    dist = np.zeros(SCALE_MAX, dtype=np.float64)
    for s in scores:
        s = max(1.0, min(float(s), SCALE_MAX))
        lo = int(math.floor(s))
        hi = min(lo + 1, SCALE_MAX)
        frac = s - lo
        dist[lo - 1] += 1.0 - frac
        dist[hi - 1] += frac
    total = dist.sum()
    return dist / total if total > 0 else dist


def make_score_result(
    scores: list[float],
    *,
    rubric: str = "",
    raw_output: str = "",
    latency_ms: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    model: str = "",
    metadata: dict | None = None,
) -> ScoreResult:
    """Build a ScoreResult from a list of sampled integer scores."""
    if not scores:
        dist = np.ones(SCALE_MAX) / SCALE_MAX
        score = (np.arange(1, SCALE_MAX + 1) * dist).sum()
    else:
        dist = dist_from_scores(scores)
        score = float((np.arange(1, SCALE_MAX + 1) * dist).sum())

    return ScoreResult(
        score=score,
        score_dist=dist,
        confidence=1.0 - _normalized_entropy(dist),
        rubric=rubric,
        raw_output=raw_output,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=model,
        n_samples=len(scores),
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Score parsing
# ---------------------------------------------------------------------------

_SCORE_PATTERNS = [
    re.compile(r'(?:score|rating|grade)\s*[:=]\s*\*?\*?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+)', re.IGNORECASE),
    re.compile(r'(?:score|rating|grade)\s*[:=]\s*\*?\*?\s*(\d+(?:\.\d+)?)', re.IGNORECASE),
    re.compile(r'"score"\s*:\s*(\d+(?:\.\d+)?)', re.IGNORECASE),
    re.compile(r'(\d+(?:\.\d+)?)\s*/\s*(\d+)'),
    re.compile(r'\b(\d+(?:\.\d+)?)\s*(?:out of|/)\s*(\d+)', re.IGNORECASE),
]

_NUMBER_PATTERN = re.compile(r'\b(\d+(?:\.\d+)?)\b')


def parse_score(text: str, scale_max: int = SCALE_MAX) -> tuple[float, str]:
    """Extract a numeric score from judge output text.

    Returns `(normalized_score_on_1_to_10_scale, raw_match_string)`.
    Falls back to the last standalone number in the text.
    """
    for pat in _SCORE_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        groups = m.groups()
        if len(groups) == 2 and groups[1] is not None:
            score = float(groups[0])
            denom = float(groups[1])
            normalized = (score / denom) * scale_max
            return min(max(normalized, 1.0), float(scale_max)), m.group(0)
        score = float(groups[0])
        if score <= scale_max:
            return min(max(score, 1.0), float(scale_max)), m.group(0)
    nums = _NUMBER_PATTERN.findall(text)
    if nums:
        try:
            score = float(nums[-1])
        except ValueError:
            return float(scale_max) / 2, "(parse-fallback)"
        if score <= scale_max:
            return min(max(score, 1.0), float(scale_max)), nums[-1]
    return float(scale_max) / 2, "(no score found)"


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class RateLimiter:
    """Simple token-bucket rate limiter (per-process)."""

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self.interval = 60.0 / max(requests_per_minute, 1)
        self._last_request = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._last_request + self.interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request = time.monotonic()


# ---------------------------------------------------------------------------
# Default rubric
# ---------------------------------------------------------------------------

DEFAULT_RUBRIC = (
    "Evaluate the following response on a scale of 1 to 10 for overall quality, "
    "considering correctness, helpfulness, and clarity. Respond with the line "
    "'Score: X/10' followed by a one-sentence justification."
)


# ---------------------------------------------------------------------------
# Judge ABC
# ---------------------------------------------------------------------------


class Judge(ABC):
    """Abstract base class for LLM judges with distributional scoring."""

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 256,
        requests_per_minute: int = 60,
        n_samples: int = 1,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.n_samples = n_samples
        self._limiter = RateLimiter(requests_per_minute)

    @abstractmethod
    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        """Single API call. Returns (output_text, prompt_tokens, completion_tokens, latency_ms)."""
        ...

    def build_evaluation_prompt(self, prompt: str, response: str, rubric: str) -> str:
        return (
            f"{rubric}\n\n"
            f"## Prompt\n{prompt}\n\n"
            f"## Response\n{response}\n\n"
            "Provide your score on the line 'Score: X/10' and a brief justification."
        )

    async def _sampled_scores(
        self, evaluation_prompt: str, n: int
    ) -> tuple[list[float], list[str], int, int, float]:
        """Run n samples, return (scores, raw_outputs, prompt_tokens, completion_tokens, total_latency_ms)."""
        outs = []
        scores = []
        ptok = 0
        ctok = 0
        t0 = time.monotonic()
        for _ in range(n):
            await self._limiter.acquire()
            out, p, c, _ = await self._call_api(evaluation_prompt)
            outs.append(out)
            score, _ = parse_score(out)
            scores.append(score)
            ptok += p
            ctok += c
        latency = (time.monotonic() - t0) * 1000.0
        return scores, outs, ptok, ctok, latency

    async def score(
        self,
        prompt: str,
        response: str,
        rubric: str | None = None,
        *,
        n_samples: int | None = None,
    ) -> ScoreResult:
        """Score a (prompt, response) pair."""
        rubric = rubric or DEFAULT_RUBRIC
        n = n_samples if n_samples is not None else self.n_samples
        evaluation_prompt = self.build_evaluation_prompt(prompt, response, rubric)
        scores, outs, ptok, ctok, latency = await self._sampled_scores(evaluation_prompt, n)
        return make_score_result(
            scores,
            rubric=rubric,
            raw_output=outs[-1] if outs else "",
            latency_ms=latency,
            prompt_tokens=ptok,
            completion_tokens=ctok,
            model=self.model,
            metadata={"per_sample_scores": scores, "per_sample_outputs": outs},
        )

    async def score_many(
        self,
        items: list[tuple[str, str]] | list[tuple[str, str, str]],
        *,
        max_concurrent: int = 5,
        rubric: str | None = None,
    ) -> list[ScoreResult]:
        """Score a batch concurrently. Items are (prompt, response) or (prompt, response, rubric)."""
        sem = asyncio.Semaphore(max_concurrent)

        async def _score(item):
            async with sem:
                if len(item) == 2:
                    return await self.score(item[0], item[1], rubric)
                return await self.score(item[0], item[1], item[2])

        return await asyncio.gather(*[_score(i) for i in items])
