"""Score distribution utilities."""

from __future__ import annotations

import numpy as np


def dist_to_ev(dist: np.ndarray, scale_max: int = 10) -> float:
    """Expected value of a probability distribution over 1..scale_max."""
    return float((np.arange(1, scale_max + 1) * np.asarray(dist)).sum())


def dist_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    """KL(p || q)."""
    p = np.asarray(p) + eps
    q = np.asarray(q) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def dist_jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (symmetric, bounded)."""
    m = 0.5 * (np.asarray(p) + np.asarray(q))
    return 0.5 * dist_kl(p, m) + 0.5 * dist_kl(q, m)
