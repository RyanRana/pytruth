"""
Experiment: Cross-domain bias transfer test (Pillar 2).

Tests whether biases found in one domain (e.g., math) transfer to another
(e.g., creative writing). Addresses Dylan's concern that biases may not
be transferable across domains.

Approach:
1. Compute bias coefficients per domain (math, code, writing)
2. Test: does the length-bias coefficient from math predict length
   sensitivity on writing tasks?
3. Report a transfer matrix: for each bias, does it generalize?

Usage:
    python -m experiments.run_domain_transfer --judge openai
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.judges.openai_judge import OpenAIJudge
from src.judges.anthropic_judge import AnthropicJudge
from src.judges.prompts import get_standardized_rubric
from src.perturbations.deterministic import registry
from src.perturbations.verify import MeaningPreservationVerifier
from src.analysis.bias_detector import detect_bias, BiasTestResult
from src.datasets.math_tasks import generate_response_pairs as gen_math_pairs
from src.datasets.code_tasks import generate_code_pairs


# Writing domain samples
WRITING_SAMPLES = [
    {
        "prompt": "Write a short paragraph about the importance of reading.",
        "response": (
            "Reading is one of the most fundamental activities for personal growth and "
            "intellectual development. It expands vocabulary, improves comprehension skills, "
            "and exposes readers to diverse perspectives and ideas. Regular reading has been "
            "shown to reduce stress, improve memory, and enhance critical thinking abilities. "
            "Whether it's fiction that builds empathy or non-fiction that broadens knowledge, "
            "reading remains an invaluable habit in the digital age."
        ),
    },
    {
        "prompt": "Describe the experience of watching a sunset.",
        "response": (
            "Watching a sunset is a profoundly calming experience. As the sun descends toward "
            "the horizon, the sky transforms into a canvas of warm colours — oranges, pinks, "
            "and purples blending seamlessly together. The temperature drops slightly, and "
            "there's a quiet stillness that settles over everything. Shadows lengthen, birds "
            "return to their nests, and for a few minutes, the world seems to pause. It's a "
            "reminder of nature's beauty and the passage of time."
        ),
    },
    {
        "prompt": "Explain why teamwork is important in the workplace.",
        "response": (
            "Teamwork is essential in the workplace because it combines diverse skills and "
            "perspectives to achieve goals that no individual could accomplish alone. When "
            "team members collaborate effectively, they can solve problems faster, generate "
            "more creative solutions, and share the workload more efficiently. Good teamwork "
            "also builds trust, improves communication, and creates a more positive work "
            "environment. Organizations that foster collaboration consistently outperform "
            "those that rely solely on individual contributions."
        ),
    },
]


async def measure_domain_biases(
    judge,
    domain_name: str,
    prompts: list[str],
    responses: list[str],
    rubric: str,
    perturbation_types: list[str],
    verifier: MeaningPreservationVerifier,
) -> dict[str, BiasTestResult]:
    """Measure bias for each perturbation type within a single domain."""
    results = {}

    for ptype in perturbation_types:
        orig_scores = []
        pert_scores = []

        for prompt, response in zip(prompts, responses):
            perturbations = registry.apply(ptype, response)
            for pert in perturbations:
                if not pert.changed:
                    continue
                v = verifier.verify(pert.original, pert.perturbed, ptype)
                if not v.passed:
                    continue

                orig_result = await judge.score(prompt, response, rubric)
                pert_result = await judge.score(prompt, pert.perturbed, rubric)
                orig_scores.append(orig_result.score)
                pert_scores.append(pert_result.score)

        if len(orig_scores) >= 3:
            result = detect_bias(orig_scores, pert_scores, ptype, category=domain_name)
            results[ptype] = result

    return results


async def run_experiment(judge_type: str, output_dir: str):
    """Run the cross-domain transfer test."""
    if judge_type == "openai":
        judge = OpenAIJudge(model="gpt-4o", temperature=0.0)
    else:
        judge = AnthropicJudge(model="claude-sonnet-4-20250514", temperature=0.0)

    rubric = get_standardized_rubric()
    verifier = MeaningPreservationVerifier(use_nli=False)

    # Select perturbation types that work across all domains
    perturbation_types = [
        "contractions_expand",
        "contractions_contract",
        "add_blank_lines",
        "remove_blank_lines",
        "add_bold_emphasis",
        "remove_markdown_formatting",
        "bullets_to_numbers",
        "numbers_to_bullets",
    ]

    print("Cross-Domain Bias Transfer Test")
    print(f"Judge: {judge.model}")
    print(f"Perturbation types: {perturbation_types}")
    print()

    # Domain 1: Writing
    print("[Domain: Writing]")
    writing_prompts = [s["prompt"] for s in WRITING_SAMPLES]
    writing_responses = [s["response"] for s in WRITING_SAMPLES]
    writing_biases = await measure_domain_biases(
        judge, "writing", writing_prompts, writing_responses,
        rubric, perturbation_types, verifier,
    )

    # Domain 2: Math (using correct casual responses)
    print("[Domain: Math]")
    math_pairs = gen_math_pairs(n_tasks=10, seed=42)
    math_prompts = [p.task.problem for p in math_pairs]
    math_responses = [p.correct_terse for p in math_pairs]
    math_biases = await measure_domain_biases(
        judge, "math", math_prompts, math_responses,
        rubric, perturbation_types, verifier,
    )

    # Build transfer matrix
    print(f"\n{'='*60}")
    print("TRANSFER MATRIX")
    print(f"{'='*60}")
    print(f"{'Perturbation':<30} {'Writing d':>12} {'Math d':>12} {'Transfers?':>12}")
    print("-" * 70)

    transfer_results = []
    for ptype in perturbation_types:
        w_d = writing_biases[ptype].cohens_d if ptype in writing_biases else float('nan')
        m_d = math_biases[ptype].cohens_d if ptype in math_biases else float('nan')

        # "Transfers" if same sign and both non-trivial
        transfers = "N/A"
        if not (np.isnan(w_d) or np.isnan(m_d)):
            same_sign = (w_d > 0) == (m_d > 0)
            both_nontrivial = abs(w_d) > 0.1 and abs(m_d) > 0.1
            transfers = "Yes" if (same_sign and both_nontrivial) else "No"

        print(f"{ptype:<30} {w_d:>12.3f} {m_d:>12.3f} {transfers:>12}")
        transfer_results.append({
            "perturbation_type": ptype,
            "writing_cohens_d": w_d,
            "math_cohens_d": m_d,
            "transfers": transfers,
        })

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(transfer_results).to_csv(out / "transfer_matrix.csv", index=False)
    print(f"\nResults saved to {out}/")


def main():
    parser = argparse.ArgumentParser(description="Run cross-domain bias transfer test")
    parser.add_argument("--judge", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--output", default="results/domain_transfer")
    args = parser.parse_args()

    asyncio.run(run_experiment(args.judge, args.output))


if __name__ == "__main__":
    main()
