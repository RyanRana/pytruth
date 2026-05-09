"""OpenAI (GPT-4o) judge implementation."""

import time
from openai import AsyncOpenAI
from .base import Judge


class OpenAIJudge(Judge):
    """Judge using OpenAI's API (GPT-4o, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        requests_per_minute: int = 60,
        api_key: str | None = None,
    ):
        super().__init__(model, temperature, max_tokens, requests_per_minute)
        self._client = AsyncOpenAI(api_key=api_key) if api_key else AsyncOpenAI()

    async def _call_api(self, evaluation_prompt: str) -> tuple[str, int, int, float]:
        start = time.monotonic()
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": evaluation_prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.monotonic() - start) * 1000

        output = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        return output, prompt_tokens, completion_tokens, latency_ms
