"""OrbitDataset — preference pairs expanded through the orbit transforms.

A single (prompt, a, b, label) row is expanded to N orbit-augmented rows so the
trainer sees: across the entire orbit cross-product of `a` and `b`, the label
must hold.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

from pytruth.orbits.base import registry as transform_registry, TransformResult
from pytruth.oracles.base import Oracle


@dataclass
class OrbitExample:
    prompt: str
    response_a: str
    response_b: str
    label: int  # 1 = a > b, 0 = b > a
    transforms_applied: tuple[str, str] = ("identity", "identity")
    oracle_confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


class OrbitDataset:
    """Preference pairs augmented through their orbit transforms.

    Args:
        pairs:      List of (prompt, response_a, response_b, label) tuples.
        domain:     Domain for selecting transforms.
        transforms: Explicit transforms to use (overrides `domain`).
        oracle:     Optional Oracle to filter pairs by quality confidence.
        max_orbit_per_response: Cap on transforms applied per response.
    """

    def __init__(
        self,
        pairs: list[tuple[str, str, str, int]],
        *,
        domain: str | None = None,
        transforms: list[str] | None = None,
        oracle: Oracle | None = None,
        max_orbit_per_response: int = 4,
        include_identity: bool = True,
        seed: int = 42,
    ):
        self.pairs = pairs
        self.domain = domain
        self.transforms = (
            [transform_registry.get(t) for t in transforms]
            if transforms else transform_registry.by_domain(domain)
        )
        self.oracle = oracle
        self.max_orbit_per_response = max_orbit_per_response
        self.include_identity = include_identity
        self._rng = random.Random(seed)
        self._examples: list[OrbitExample] | None = None

    def materialize(self) -> list[OrbitExample]:
        if self._examples is not None:
            return self._examples
        out: list[OrbitExample] = []
        for prompt, a, b, label in self.pairs:
            a_variants = self._orbit(a)
            b_variants = self._orbit(b)
            for (a_text, a_name), (b_text, b_name) in product(a_variants, b_variants):
                if self.oracle:
                    eq_a = self.oracle.equivalent(a, a_text)
                    eq_b = self.oracle.equivalent(b, b_text)
                    if not (eq_a.equivalent and eq_b.equivalent):
                        continue
                out.append(OrbitExample(
                    prompt=prompt,
                    response_a=a_text,
                    response_b=b_text,
                    label=label,
                    transforms_applied=(a_name, b_name),
                ))
        self._examples = out
        return out

    def _orbit(self, response: str) -> list[tuple[str, str]]:
        """Generate (transformed_text, transform_name) including identity."""
        results: list[tuple[str, str]] = []
        if self.include_identity:
            results.append((response, "identity"))
        candidate_transforms = list(self.transforms)
        self._rng.shuffle(candidate_transforms)
        for tr in candidate_transforms[:self.max_orbit_per_response]:
            for r in tr.fn(response):
                if r.changed:
                    results.append((r.perturbed, tr.name))
                    break
        return results

    def __len__(self) -> int:
        return len(self.materialize())

    def __iter__(self):
        return iter(self.materialize())

    @classmethod
    def from_jsonl(cls, path: str, **kwargs) -> "OrbitDataset":
        pairs = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                pairs.append((row["prompt"], row["response_a"], row["response_b"], row["label"]))
        return cls(pairs, **kwargs)

    @classmethod
    def from_pairs(cls, pairs, **kwargs) -> "OrbitDataset":
        return cls(pairs, **kwargs)

    def to_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        with path.open("w") as f:
            for ex in self.materialize():
                f.write(json.dumps({
                    "prompt": ex.prompt,
                    "response_a": ex.response_a,
                    "response_b": ex.response_b,
                    "label": ex.label,
                    "transforms_applied": list(ex.transforms_applied),
                }) + "\n")
