"""Anthropic judge backend (Claude)."""

from __future__ import annotations

import os
import time

from pytruth.judges.base import Judge


class AnthropicJudge(Judge):
    """Judge backed by the Anthropic Messages API."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-7",
        *,
        api_key: str | None = None,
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
                from anthropic import AsyncAnthropic
            except ImportError as e:
                raise ImportError(
                    "AnthropicJudge requires `anthropic`. "
                    "Install with `pip install pytruth[anthropic]`."
                ) from e
            self._client = AsyncAnthropic(
                api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
                timeout=timeout,
            )

    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        t0 = time.monotonic()
        msg = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": evaluation_prompt}],
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", None) == "text"
        )
        ptok = getattr(msg.usage, "input_tokens", 0) if msg.usage else 0
        ctok = getattr(msg.usage, "output_tokens", 0) if msg.usage else 0
        return text, ptok, ctok, latency_ms
