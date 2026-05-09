"""Feature entanglement — measure cosine similarity between probe weight vectors."""

from __future__ import annotations

import numpy as np


def entanglement_matrix(
    weight_vectors: dict[str, np.ndarray],
) -> dict:
    """Cosine similarity matrix between probe weight vectors.

    Off-diagonal magnitudes near 0 = features are encoded in orthogonal
    directions (good); near 1 = features are entangled (bad).
    """
    names = list(weight_vectors.keys())
    n = len(names)
    matrix = np.zeros((n, n))
    for i in range(n):
        wi = weight_vectors[names[i]]
        for j in range(n):
            wj = weight_vectors[names[j]]
            denom = float(np.linalg.norm(wi) * np.linalg.norm(wj))
            matrix[i, j] = float(wi @ wj / denom) if denom > 1e-9 else 0.0

    off_diag = matrix.copy()
    np.fill_diagonal(off_diag, 0)
    return {
        "names": names,
        "matrix": matrix.tolist(),
        "max_off_diagonal": float(np.abs(off_diag).max()),
        "mean_off_diagonal": float(np.abs(off_diag).mean()),
    }
