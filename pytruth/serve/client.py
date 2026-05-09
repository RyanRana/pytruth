"""Tiny HTTP client for a remote pytruth service."""

from __future__ import annotations


class Client:
    """`pt.serve.Client("http://localhost:8000").score(prompt, response)`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")
        try:
            import httpx
        except ImportError as e:
            raise ImportError("httpx required for the client.") from e
        self._httpx = httpx
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=120.0)

    async def score(self, prompt: str, response: str, **kwargs) -> dict:
        r = await self._client.post("/v1/score",
                                    json={"prompt": prompt, "response": response, **kwargs})
        r.raise_for_status()
        return r.json()

    async def compare(self, prompt: str, a: str, b: str, **kwargs) -> dict:
        r = await self._client.post("/v1/compare",
                                    json={"prompt": prompt, "a": a, "b": b, **kwargs})
        r.raise_for_status()
        return r.json()

    async def probe(self, domain: str = "general", suite: str = "standard", **kwargs) -> dict:
        r = await self._client.post("/v1/probe",
                                    json={"domain": domain, "suite": suite, **kwargs})
        r.raise_for_status()
        return r.json()

    async def health(self) -> dict:
        r = await self._client.get("/v1/health")
        r.raise_for_status()
        return r.json()
