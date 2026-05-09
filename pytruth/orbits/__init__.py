"""Meaning-preserving transforms organized by domain."""

from pytruth.orbits.base import (
    Orbit,
    Transform,
    TransformFn,
    TransformRegistry,
    TransformResult,
    VerificationTier,
    all_for_domain,
    registry,
)

# Importing the domain modules registers their transforms as a side effect.
from pytruth.orbits import deterministic  # noqa: F401
from pytruth.orbits import paraphrase     # noqa: F401
from pytruth.orbits import math as _math  # noqa: F401
from pytruth.orbits import code           # noqa: F401
from pytruth.orbits import summarization  # noqa: F401
from pytruth.orbits import support        # noqa: F401
from pytruth.orbits import creative       # noqa: F401
from pytruth.orbits import compositional  # noqa: F401

__all__ = [
    "Orbit",
    "Transform",
    "TransformFn",
    "TransformRegistry",
    "TransformResult",
    "VerificationTier",
    "all_for_domain",
    "registry",
]
