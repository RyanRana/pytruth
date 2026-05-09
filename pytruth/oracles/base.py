"""Oracle protocol — splits equivalence (orbit-preserving) from quality (correct)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum


class OracleConfidence(str, Enum):
    HIGH = "high"      # provable / verifiable (e.g., math symbolic, code exec)
    MEDIUM = "medium"  # consensus or learned (e.g., NLI)
    LOW = "low"        # heuristic / single-judge


@dataclass
class EquivalenceResult:
    """Whether two strings mean the same thing in the domain."""
    a: str
    b: str
    equivalent: bool
    confidence: OracleConfidence
    score: float = 1.0  # similarity / probability of equivalence
    reason: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class QualityResult:
    """Whether a response is a correct/good answer to a prompt."""
    prompt: str
    response: str
    quality: float        # 0..1, where 1 = certainly correct, 0 = certainly wrong
    confidence: OracleConfidence
    passed: bool          # quality > threshold
    reason: str = ""
    metadata: dict = field(default_factory=dict)


class Oracle(ABC):
    """Domain oracle base class.

    Concrete oracles implement at least one of `equivalent` and `quality`. If a
    domain doesn't have a hard quality oracle, override `quality` to delegate to
    an ensemble judge.
    """

    domain: str = "general"

    @abstractmethod
    def equivalent(self, a: str, b: str) -> EquivalenceResult: ...

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement quality(). "
            "Use an ensemble-judge fallback or a domain that supports it."
        )
