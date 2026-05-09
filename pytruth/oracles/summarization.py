"""Summarization oracle: faithfulness against source document via NLI."""

from __future__ import annotations

from pytruth.oracles.base import (
    EquivalenceResult,
    Oracle,
    OracleConfidence,
    QualityResult,
)
from pytruth.oracles.nli import NLIOracle


class SummarizationOracle(Oracle):
    """Equivalence: NLI between summary variants. Quality: faithfulness to source."""

    domain = "summarization"

    def __init__(self, **kwargs):
        self._nli = NLIOracle(**kwargs)

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        return self._nli.equivalent(a, b)

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        """Quality = faithfulness of `response` to `prompt` (the source document)."""
        eq = self._nli.equivalent(prompt, response)  # source entails summary?
        return QualityResult(
            prompt=prompt, response=response,
            quality=eq.score, confidence=eq.confidence, passed=eq.score > 0.7,
            reason=f"source-faithfulness {eq.score:.3f}",
        )
