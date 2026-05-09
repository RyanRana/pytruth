"""Ensemble oracle: combine multiple oracles with majority/weighted voting."""

from __future__ import annotations

import statistics

from pytruth.oracles.base import EquivalenceResult, Oracle, OracleConfidence, QualityResult


class EnsembleOracle(Oracle):
    """Combine multiple oracles by voting / averaging."""

    domain = "ensemble"

    def __init__(self, oracles: list[Oracle], strategy: str = "majority"):
        if not oracles:
            raise ValueError("EnsembleOracle requires at least one oracle.")
        self.oracles = oracles
        self.strategy = strategy

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        results = [o.equivalent(a, b) for o in self.oracles]
        votes = sum(1 for r in results if r.equivalent)
        eq = votes > len(results) / 2 if self.strategy == "majority" else \
             statistics.mean([1.0 if r.equivalent else 0.0 for r in results]) > 0.5
        avg_score = statistics.mean(r.score for r in results)
        return EquivalenceResult(
            a, b, eq, OracleConfidence.HIGH, avg_score,
            f"ensemble({self.strategy}): {votes}/{len(results)} say equivalent",
            metadata={"per_oracle": [r.reason for r in results]},
        )

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        results = []
        for o in self.oracles:
            try:
                results.append(o.quality(prompt, response, reference=reference))
            except (NotImplementedError, TypeError):
                continue
        if not results:
            return QualityResult(prompt, response, 0.0, OracleConfidence.LOW, False,
                                 "no oracle implements quality()")
        avg = statistics.mean(r.quality for r in results)
        return QualityResult(
            prompt=prompt, response=response,
            quality=avg, confidence=OracleConfidence.MEDIUM,
            passed=avg >= 0.5,
            reason=f"ensemble mean {avg:.3f} over {len(results)} oracles",
        )
