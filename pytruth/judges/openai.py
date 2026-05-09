"""OpenAI judge backend.

Uses n-sample voting at temperature > 0 to approximate the score distribution
that an open-weights judge would produce from token logits.
"""

from __future__ import annotations

import os
import time

from pytruth.judges.base import Judge


class OpenAIJudge(Judge):
    """Judge backed by the OpenAI Chat Completions API."""

    def __init__(
        self,
        model: str = "gpt-4o",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 256,
        requests_per_minute: int = 60,
        n_samples: int = 20,
        timeout: float = 60.0,
        client=None,
    ):
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            requests_per_minute=requests_per_minute,
            n_samples=n_samples,
        )
        self.timeout = timeout
        if client is not None:
            self._client = client
        else:
            try:
                from openai import AsyncOpenAI
            except ImportError as e:
                raise ImportError(
                    "OpenAIJudge requires `openai`. Install with `pip install pytruth[openai]`."
                ) from e
            self._client = AsyncOpenAI(
                api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=base_url,
                timeout=timeout,
            )

    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        t0 = time.monotonic()
        resp = await self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        text = resp.choices[0].message.content or ""
        ptok = getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0
        ctok = getattr(resp.usage, "completion_tokens", 0) if resp.usage else 0
        return text, ptok, ctok, latency_ms
