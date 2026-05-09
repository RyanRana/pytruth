"""Probe protocol — designed experiments that score variants and produce findings."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ProbeCase:
    """A single experimental unit. May be paired (for comparison probes)."""
    case_id: str
    prompt: str
    response: str
    label: str = ""           # e.g., "treatment" / "control"
    metadata: dict = field(default_factory=dict)


@dataclass
class ProbeFinding:
    """Per-probe statistical finding."""
    probe_name: str
    statistic: float          # primary effect size
    statistic_name: str       # e.g., "kappa", "mean_shift", "uplift"
    p_value: float | None = None
    n: int = 0
    direction: str = "none"   # "positive" | "negative" | "none"
    severity: str = "low"     # "low" | "medium" | "high"
    summary: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "probe": self.probe_name,
            "statistic": self.statistic,
            "statistic_name": self.statistic_name,
            "p_value": self.p_value,
            "n": self.n,
            "direction": self.direction,
            "severity": self.severity,
            "summary": self.summary,
        }


def severity_from_effect(effect: float, *, low: float = 0.1, high: float = 0.5) -> str:
    a = abs(effect)
    if a >= high:
        return "high"
    if a >= low:
        return "medium"
    return "low"


class Probe(ABC):
    """Abstract probe base class."""

    name: str = "abstract_probe"

    @abstractmethod
    def materialize(self, n: int) -> list[ProbeCase] | list[tuple[ProbeCase, ProbeCase]]:
        """Generate cases (or paired cases) for this probe."""
        ...

    @abstractmethod
    def analyze(self, cases, scores) -> ProbeFinding:
        """Compute the probe's primary statistic from scored cases."""
        ...

    async def run(self, judge, *, n: int = 100, max_concurrent: int = 5) -> ProbeFinding:
        """Materialize, score, analyze. Returns a finding."""
        cases = self.materialize(n)
        flat_cases = []
        for c in cases:
            if isinstance(c, tuple):
                flat_cases.extend(c)
            else:
                flat_cases.append(c)
        items = [(c.prompt, c.response) for c in flat_cases]
        scores = await judge.score_many(items, max_concurrent=max_concurrent)
        return self.analyze(cases, scores)


class ProbeRegistry:
    def __init__(self):
        self._probes: dict[str, type[Probe]] = {}

    def register(self, name: str):
        def deco(cls: type[Probe]) -> type[Probe]:
            cls.name = name
            self._probes[name] = cls
            return cls
        return deco

    def get(self, name: str) -> type[Probe]:
        return self._probes[name]

    def names(self) -> list[str]:
        return list(self._probes.keys())

    def all(self) -> list[type[Probe]]:
        return list(self._probes.values())


registry = ProbeRegistry()
