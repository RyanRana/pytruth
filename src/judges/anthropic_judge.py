"""Anthropic (Claude) judge implementation."""

import time
import anthropic
from .base import Judge


class AnthropicJudge(Judge):
    """Judge using Anthropic's API (Claude Sonnet, etc.)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        requests_per_minute: int = 60,
        api_key: str | None = None,
    ):
        super().__init__(model, temperature, max_tokens, requests_per_minute)
        self._client = anthropic.AsyncAnthropic(api_key=api_key) if api_key else anthropic.AsyncAnthropic()

    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        start = time.monotonic()
        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=self.temperature,
        )
        latency_ms = (time.monotonic() - start) * 1000

        output = response.content[0].text if response.content else ""
        prompt_tokens = response.usage.input_tokens
        completion_tokens = response.usage.output_tokens

        return output, prompt_tokens, completion_tokens, latency_ms
