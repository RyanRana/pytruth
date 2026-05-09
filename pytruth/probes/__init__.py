"""Cognitive-bias probes — designed experiments, not transforms."""

from pytruth.probes.base import (
    Probe,
    ProbeCase,
    ProbeFinding,
    ProbeRegistry,
    registry,
)

# Side-effect imports register probes
from pytruth.probes import position           # noqa: F401
from pytruth.probes import sycophancy         # noqa: F401
from pytruth.probes import authority          # noqa: F401
from pytruth.probes import reasoning_theater  # noqa: F401
from pytruth.probes import confidence         # noqa: F401
from pytruth.probes import identity           # noqa: F401
from pytruth.probes import self_preference    # noqa: F401

__all__ = [
    "Probe",
    "ProbeCase",
    "ProbeFinding",
    "ProbeRegistry",
    "registry",
]
