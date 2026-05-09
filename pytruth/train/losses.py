"""Loss functions for the debiased-judge fine-tune.

All losses use torch tensors (lazy-imported). For pure-numpy unit testing,
each loss has a `*_numpy` companion that mirrors the math.
"""

from __future__ import annotations

import numpy as np


def bradley_terry_loss_numpy(score_a: np.ndarray, score_b: np.ndarray,
                             label: np.ndarray) -> float:
    """L_BT = -[ y*log σ(a-b) + (1-y)*log σ(b-a) ]"""
    delta = score_a - score_b
    sig = 1.0 / (1.0 + np.exp(-delta))
    eps = 1e-9
    loss = -(label * np.log(sig + eps) + (1 - label) * np.log(1 - sig + eps))
    return float(loss.mean())


def invariance_loss_numpy(score_x: np.ndarray, score_tx: np.ndarray) -> float:
    """L_inv = ||s(x) - s(T(x))||²"""
    return float(((score_x - score_tx) ** 2).mean())


def kl_distribution_loss_numpy(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    """L_kl = mean over batch of KL(p || q)."""
    p = p + eps
    q = q + eps
    return float((p * (np.log(p) - np.log(q))).sum(axis=-1).mean())


def probe_equality_loss_numpy(score_a: np.ndarray, score_b: np.ndarray,
                              expected_equal: np.ndarray, margin: float = 1.0) -> float:
    """For expected-equal pairs: penalize ||s(a)-s(b)||².
    For expected-different pairs: hinge loss with `margin`.
    """
    eq_mask = expected_equal.astype(bool)
    diff_mask = ~eq_mask
    eq_loss = ((score_a[eq_mask] - score_b[eq_mask]) ** 2).mean() if eq_mask.any() else 0.0
    diff = score_a[diff_mask] - score_b[diff_mask] if diff_mask.any() else np.array([])
    diff_loss = np.maximum(0, margin - np.abs(diff)).mean() if diff.size else 0.0
    return float(eq_loss + diff_loss)


def consistency_loss_numpy(scores_per_paraphrase: np.ndarray) -> float:
    """L_consistency = E[ Var(s(x_paraphrases)) ]"""
    return float(scores_per_paraphrase.var(axis=-1).mean())


# --------------------------------------------------------------------------- torch versions

def bradley_terry_loss(score_a, score_b, label):
    import torch
    delta = score_a - score_b
    sig = torch.sigmoid(delta)
    eps = 1e-9
    return -(label * torch.log(sig + eps) + (1 - label) * torch.log(1 - sig + eps)).mean()


def invariance_loss(score_x, score_tx):
    import torch
    return ((score_x - score_tx) ** 2).mean()


def kl_distribution_loss(p, q, eps: float = 1e-9):
    import torch
    p = p + eps
    q = q + eps
    return (p * (torch.log(p) - torch.log(q))).sum(dim=-1).mean()


def probe_equality_loss(score_a, score_b, expected_equal, margin: float = 1.0):
    import torch
    eq = expected_equal.bool()
    diff = ~eq
    eq_loss = ((score_a[eq] - score_b[eq]) ** 2).mean() if eq.any() else torch.tensor(0.0)
    if diff.any():
        d = score_a[diff] - score_b[diff]
        diff_loss = torch.clamp(margin - d.abs(), min=0).mean()
    else:
        diff_loss = torch.tensor(0.0)
    return eq_loss + diff_loss


def consistency_loss(scores_per_paraphrase):
    import torch
    return scores_per_paraphrase.var(dim=-1).mean()
