"""Train a debiased judge (sketch).

Requires `pytruth[train]` (torch, transformers, peft, trl) and a GPU.
Without those, this script demonstrates the dataset/loss API surface.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytruth as pt
from pytruth.train.dataset import OrbitDataset
from pytruth.train.losses import (
    bradley_terry_loss_numpy,
    invariance_loss_numpy,
    kl_distribution_loss_numpy,
    consistency_loss_numpy,
)
import numpy as np


def main():
    # Tiny preference dataset
    pairs = [
        ("Explain recursion.",
         "Recursion is when a function calls itself with a smaller subproblem.",
         "It's like... a function does itself?",
         1),
        ("Define entropy.",
         "Entropy measures uncertainty: H(X) = -Σ p(x) log p(x).",
         "Entropy is randomness or chaos.",
         1),
    ]

    dataset = OrbitDataset.from_pairs(pairs, domain="general")
    print(f"Materialized {len(dataset)} orbit-augmented examples from {len(pairs)} base pairs.")

    # Loss API sanity check (numpy versions)
    score_a = np.array([7.5, 8.0])
    score_b = np.array([4.0, 5.0])
    label   = np.array([1.0, 1.0])
    print(f"BT loss:        {bradley_terry_loss_numpy(score_a, score_b, label):.4f}")

    score_x  = np.array([7.0, 8.0])
    score_tx = np.array([7.2, 7.7])
    print(f"Invariance:     {invariance_loss_numpy(score_x, score_tx):.4f}")

    p = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.6, 0.2, 0.1])
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.15, 0.5, 0.2, 0.1])
    print(f"KL(p||q):       {kl_distribution_loss_numpy(p, q):.4f}")

    paraphrase_scores = np.array([[7.0, 7.1, 7.2], [5.0, 4.8, 5.4]])
    print(f"Consistency:    {consistency_loss_numpy(paraphrase_scores):.4f}")

    print("\nFor full GPU training, run:")
    print("  pytruth train --base meta-llama/Llama-3.1-8B-Instruct --domain code --data prefs.jsonl")


if __name__ == "__main__":
    main()
