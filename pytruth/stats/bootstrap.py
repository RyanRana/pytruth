"""Bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(
    data: np.ndarray,
    *,
    statistic=np.mean,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Returns (point_estimate, lower, upper)."""
    rng = rng or np.random.default_rng()
    arr = np.asarray(data)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    point = float(statistic(arr))
    samples = []
    for _ in range(n_resamples):
        idx = rng.integers(0, arr.size, size=arr.size)
        samples.append(float(statistic(arr[idx])))
    alpha = (1 - confidence_level) / 2
    lo, hi = np.percentile(samples, [100 * alpha, 100 * (1 - alpha)])
    return point, float(lo), float(hi)
