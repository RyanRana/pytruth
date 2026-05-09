"""Domain-specific oracles for equivalence and quality checks."""

from pytruth.oracles.base import (
    EquivalenceResult,
    Oracle,
    QualityResult,
)

__all__ = [
    "EquivalenceResult",
    "Oracle",
    "QualityResult",
    "get",
]


def get(domain: str, **kwargs) -> Oracle:
    """Look up the oracle for a domain by name."""
    if domain == "math":
        from pytruth.oracles.math import MathOracle
        return MathOracle(**kwargs)
    if domain == "code":
        from pytruth.oracles.code import CodeOracle
        return CodeOracle(**kwargs)
    if domain == "summarization":
        from pytruth.oracles.summarization import SummarizationOracle
        return SummarizationOracle(**kwargs)
    if domain == "support":
        from pytruth.oracles.support import SupportOracle
        return SupportOracle(**kwargs)
    if domain == "creative":
        from pytruth.oracles.creative import CreativeOracle
        return CreativeOracle(**kwargs)
    if domain == "general" or domain == "nli":
        from pytruth.oracles.nli import NLIOracle
        return NLIOracle(**kwargs)
    raise ValueError(f"Unknown oracle domain: {domain}")
