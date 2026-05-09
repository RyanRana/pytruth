"""Reward head — scalar score + categorical distribution over 1..10."""

from __future__ import annotations


class RewardHead:
    """Two-headed score module.

    - `forward(h)` returns a scalar score in [1, 10].
    - `forward_distribution(h)` returns a 10-bin softmax distribution.

    Implementation imports torch lazily.
    """

    def __init__(self, hidden_size: int):
        self.hidden_size = hidden_size
        self._impl = None

    def _build(self):
        import torch
        import torch.nn as nn
        if self._impl is not None:
            return
        class _Impl(nn.Module):
            def __init__(self, h):
                super().__init__()
                self.scalar = nn.Linear(h, 1)
                self.cat = nn.Linear(h, 10)
            def forward(self, x):
                return torch.sigmoid(self.scalar(x)) * 9 + 1
            def forward_distribution(self, x):
                return torch.softmax(self.cat(x), dim=-1)
        self._impl = _Impl(self.hidden_size)

    def to(self, device):
        self._build()
        self._impl.to(device)
        return self

    def parameters(self):
        self._build()
        return self._impl.parameters()

    def __call__(self, h):
        self._build()
        return self._impl(h)
