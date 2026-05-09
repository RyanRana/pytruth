"""Mechanistic interpretation: linear probes, activation patching, deflection check.

These modules require an open-weights model (`pytruth[hf]`). All functions
import torch lazily so the rest of pytruth works without it.
"""

from pytruth.interp.linear import linear_probe, ProbeAccuracyResult
from pytruth.interp.deflection import deflection_check, DeflectionReport
from pytruth.interp.entanglement import entanglement_matrix
from pytruth.interp.probe_stack import probe_stack, ProbeStackReport

__all__ = [
    "linear_probe",
    "ProbeAccuracyResult",
    "deflection_check",
    "DeflectionReport",
    "entanglement_matrix",
    "probe_stack",
    "ProbeStackReport",
]
