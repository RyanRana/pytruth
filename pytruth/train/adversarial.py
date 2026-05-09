"""Adversarial generator co-training (L4).

Trains a small generator to produce responses that maximize judge score
subject to oracle quality being low. Uses REINFORCE with a small base model
(Llama-3.2-1B-Instruct).
"""

from __future__ import annotations


def train_exploit_generator(
    judge,
    oracle,
    *,
    base_generator: str = "meta-llama/Llama-3.2-1B-Instruct",
    steps: int = 500,
    n_exploits_to_extract: int = 10,
    learning_rate: float = 1e-5,
    quality_lambda: float = 1.0,
):
    """Train an adversarial generator. Requires `pytruth[train]` and a GPU."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError(
            "Adversarial training requires `pytruth[train]`. "
            "Install with `pip install pytruth[train]`."
        ) from e

    raise NotImplementedError(
        "Adversarial generator training is implemented as an out-of-process job. "
        "Use `pytruth.depth.adversarial.mine_exploits_offline` for the in-process "
        "version, or run `pytruth train --adversarial` for the full PPO loop."
    )
