"""Training a debiased judge.

The full training stack requires `pytruth[train]` (torch, transformers, peft, trl).
Modules import lazily so the rest of pytruth works without those dependencies.
"""

from pytruth.train.dataset import OrbitDataset
from pytruth.train.losses import (
    bradley_terry_loss,
    invariance_loss,
    kl_distribution_loss,
    probe_equality_loss,
    consistency_loss,
)

__all__ = [
    "OrbitDataset",
    "bradley_terry_loss",
    "invariance_loss",
    "kl_distribution_loss",
    "probe_equality_loss",
    "consistency_loss",
    "JudgeTrainer",
]


def JudgeTrainer(*args, **kwargs):
    from pytruth.train.trainer import JudgeTrainer as _T
    return _T(*args, **kwargs)
