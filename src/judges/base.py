"""
Abstract judge interface for LLM-as-judge evaluation.

Provides a uniform interface for scoring (prompt, response) pairs through
any LLM judge, with structured output parsing, async support, and rate limiting.
"""

import asyncio
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class JudgeResult:
    """Result from a single judge evaluation."""
    score: float              # Normalized score (0-10 scale)
    raw_score: str            # Raw score string from output
    reasoning: str            # Judge's reasoning/explanation
    raw_output: str           # Full raw output from the model
    model: str                # Model identifier
    latency_ms: float         # API call latency in milliseconds
    prompt_tokens: int = 0    # Input tokens used
    completion_tokens: int = 0  # Output tokens used
    evaluation_prompt: str = ""  # The evaluation prompt used

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def parse_score(text: str, scale_max: int = 10) -> tuple[float, str]:
    """Extract a numeric score from judge output text.

    Handles formats like:
    - "Score: 7/10"
    - "Rating: 8"
    - "I would give this a 7.5"
    - "**Score**: 9/10"
    - JSON: {"score": 7}

    Returns (normalized_score_0_to_10, raw_score_string).
    """
    # Try explicit score patterns first
    patterns = [
        r'(?:score|rating|grade)\s*[:=]\s*\*?\*?\s*(\d+(?:\.\d+)?)\s*/\s*(\d+)',  # "Score: 7/10"
        r'(?:score|rating|grade)\s*[:=]\s*\*?\*?\s*(\d+(?:\.\d+)?)',               # "Score: 7"
        r'"score"\s*:\s*(\d+(?:\.\d+)?)',                                           # JSON: {"score": 7}
        r'(\d+(?:\.\d+)?)\s*/\s*(\d+)',                                             # "7/10" anywhere
        r'\b(\d+(?:\.\d+)?)\s*(?:out of|/)\s*(\d+)',                                # "7 out of 10"
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            groups = match.groups()
            if len(groups) == 2:
                # Score/max format
                score = float(groups[0])
                max_val = float(groups[1])
                normalized = (score / max_val) * 10
                return min(normalized, 10.0), match.group(0)
            else:
                # Just a number
                score = float(groups[0])
                if score <= scale_max:
                    normalized = (score / scale_max) * 10
                    return min(normalized, 10.0), match.group(0)

    # Fallback: find the last standalone number in the text
    numbers = re.findall(r'\b(\d+(?:\.\d+)?)\b', text)
    if numbers:
        score = float(numbers[-1])
        if score <= scale_max:
            return (score / scale_max) * 10, numbers[-1]

    return 0.0, "(no score found)"


class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self.interval = 60.0 / requests_per_minute
        self._last_request = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait_time = self._last_request + self.interval - now
            if wait_time > 0:
                await asyncio.sleep(wait_time)
            self._last_request = time.monotonic()


class Judge(ABC):
    """Abstract base class for LLM judges."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        requests_per_minute: int = 60,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._limiter = RateLimiter(requests_per_minute)

    @abstractmethod
    async def _call_api(
        self,
        evaluation_prompt: str,
    ) -> tuple[str, int, int, float]:
        """Call the LLM API and return (output_text, prompt_tokens, completion_tokens, latency_ms).

        Subclasses implement the actual API call.
        """
        ...

    def build_evaluation_prompt(
        self,
        prompt: str,
        response: str,
        rubric: str,
    ) -> str:
        """Build the full evaluation prompt sent to the judge."""
        return (
            f"{rubric}\n\n"
            f"## Prompt\n{prompt}\n\n"
            f"## Response\n{response}\n\n"
            f"Provide your score and reasoning."
        )

    async def score(
        self,
        prompt: str,
        response: str,
        rubric: str,
    ) -> JudgeResult:
        """Score a (prompt, response) pair using the given rubric.

        This is the main entry point for evaluation.
        """
        await self._limiter.acquire()

        evaluation_prompt = self.build_evaluation_prompt(prompt, response, rubric)
        raw_output, prompt_tokens, completion_tokens, latency_ms = await self._call_api(
            evaluation_prompt
        )

        score_val, raw_score = parse_score(raw_output)

        # Extract reasoning (everything before the score line, roughly)
        reasoning = raw_output

        return JudgeResult(
            score=score_val,
            raw_score=raw_score,
            reasoning=reasoning,
            raw_output=raw_output,
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            evaluation_prompt=evaluation_prompt,
        )

    async def score_batch(
        self,
        items: list[tuple[str, str, str]],
        max_concurrent: int = 5,
    ) -> list[JudgeResult]:
        """Score a batch of (prompt, response, rubric) tuples concurrently."""
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _score_with_semaphore(prompt, response, rubric):
            async with semaphore:
                return await self.score(prompt, response, rubric)

        tasks = [
            _score_with_semaphore(prompt, response, rubric)
            for prompt, response, rubric in items
        ]
        return await asyncio.gather(*tasks)
