"""Orbit and Transform abstractions.

A `Transform` maps a response x to a list of meaning-preserving variants {T(x)}.
An `Orbit` is the union of variants produced by a set of transforms — the
"orbit" of x under the group of identity-irrelevant transformations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Iterator


class VerificationTier(str, Enum):
    """How meaning-preservation is established for a transform."""
    DETERMINISTIC = "deterministic"   # provable by construction
    EMBEDDING     = "embedding"       # cosine similarity above threshold
    NLI           = "nli"             # bidirectional NLI entailment
    DOMAIN        = "domain"          # domain-specific oracle (sympy, exec, ...)


@dataclass
class TransformResult:
    """A single application of a transform to a text."""
    original: str
    perturbed: str
    transform_name: str
    category: str
    tier: VerificationTier
    domain: str | None = None
    changed: bool = True

    @property
    def diff_chars(self) -> int:
        return abs(len(self.perturbed) - len(self.original))


# Transform function signature: x -> list[TransformResult]
TransformFn = Callable[[str], list[TransformResult]]


@dataclass
class Transform:
    """Metadata-bearing wrapper around a transform function."""
    name: str
    category: str
    tier: VerificationTier
    domain: str | None
    fn: TransformFn
    description: str = ""

    def __call__(self, text: str) -> list[TransformResult]:
        return self.fn(text)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class TransformRegistry:
    """Global registry of transforms indexed by name and queryable by metadata."""

    def __init__(self):
        self._transforms: dict[str, Transform] = {}

    def register(
        self,
        name: str,
        *,
        category: str,
        tier: VerificationTier = VerificationTier.DETERMINISTIC,
        domain: str | None = None,
        description: str = "",
    ):
        """Decorator: register a transform function."""
        def decorator(fn: TransformFn) -> TransformFn:
            self._transforms[name] = Transform(
                name=name,
                category=category,
                tier=tier,
                domain=domain,
                fn=fn,
                description=description or (fn.__doc__ or "").strip().split("\n")[0],
            )
            return fn
        return decorator

    def get(self, name: str) -> Transform:
        return self._transforms[name]

    def names(self) -> list[str]:
        return list(self._transforms.keys())

    def all(self) -> list[Transform]:
        return list(self._transforms.values())

    def by_domain(self, domain: str | None) -> list[Transform]:
        return [t for t in self._transforms.values()
                if t.domain is None or t.domain == domain]

    def by_tier(self, tier: VerificationTier) -> list[Transform]:
        return [t for t in self._transforms.values() if t.tier == tier]

    def apply(self, name: str, text: str) -> list[TransformResult]:
        return self._transforms[name].fn(text)

    def apply_all(
        self,
        text: str,
        transforms: list[str] | None = None,
        domain: str | None = None,
    ) -> list[TransformResult]:
        targets = (
            [self._transforms[n] for n in transforms]
            if transforms else self.by_domain(domain)
        )
        out = []
        for t in targets:
            out.extend(t.fn(text))
        return out


registry = TransformRegistry()


def all_for_domain(domain: str | None = None) -> list[Transform]:
    """Convenience: all registered transforms applicable to `domain`."""
    return registry.by_domain(domain)


# ---------------------------------------------------------------------------
# Orbit
# ---------------------------------------------------------------------------


@dataclass
class Orbit:
    """The set of meaning-preserving variants of a text under given transforms.

    Iteration yields `(transform_name, TransformResult)` pairs; only
    `result.changed` results are yielded by default.
    """
    text: str
    transforms: list[Transform] = field(default_factory=list)
    include_unchanged: bool = False

    def __iter__(self) -> Iterator[tuple[str, TransformResult]]:
        for t in self.transforms:
            for r in t.fn(self.text):
                if r.changed or self.include_unchanged:
                    yield t.name, r

    def materialize(self) -> list[TransformResult]:
        """All transformed variants as a flat list."""
        return [r for _, r in self]

    def __len__(self) -> int:
        return sum(1 for _ in self)
