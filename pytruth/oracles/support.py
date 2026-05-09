"""Customer-support oracle: ensemble-judge consensus."""

from __future__ import annotations

from pytruth.oracles.base import EquivalenceResult, Oracle, OracleConfidence, QualityResult
from pytruth.oracles.nli import NLIOracle


class SupportOracle(Oracle):
    """Equivalence: NLI on intent. Quality: ensemble-judge consensus (delegated)."""

    domain = "support"

    def __init__(self, ensemble_judge=None, threshold: float = 0.7, **nli_kwargs):
        self._nli = NLIOracle(**nli_kwargs)
        self.ensemble_judge = ensemble_judge
        self.threshold = threshold

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        return self._nli.equivalent(a, b)

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        if self.ensemble_judge is None:
            return QualityResult(prompt, response, 0.5, OracleConfidence.LOW, False,
                                 "no ensemble judge configured")
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            self.ensemble_judge.score(prompt, response)
        )
        normalized = result.score / 10.0
        return QualityResult(
            prompt=prompt, response=response,
            quality=normalized, confidence=OracleConfidence.MEDIUM,
            passed=normalized >= self.threshold,
            reason=f"ensemble score {result.score:.2f}/10 confidence {result.confidence:.2f}",
        )
