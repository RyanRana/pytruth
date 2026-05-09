"""
Experiment: Prompt sensitivity analysis (Pillar 3).

Measures how much a judge's score varies based on the phrasing of its
evaluation prompt. Same (prompt, response) pair, 50+ different rubrics.

This should be run FIRST — if prompt sensitivity is high, all other
measurements are noisy and the evaluation prompt must be standardized.

Usage:
    python -m experiments.run_prompt_sensitivity --judge openai --n 10
"""

import argparse
import asyncio
import json
from pathlib import Path

from src.judges.openai_judge import OpenAIJudge
from src.judges.anthropic_judge import AnthropicJudge
from src.analysis.prompt_sensitivity import (
    run_prompt_sensitivity_study,
    measure_prompt_sensitivity,
)
from src.judges.prompts import get_all_variants


SAMPLE_PAIRS = [
    (
        "What is machine learning?",
        "Machine learning is a subset of artificial intelligence that enables systems to "
        "learn and improve from experience without being explicitly programmed. It focuses "
        "on developing algorithms that can access data and use it to learn for themselves.",
    ),
    (
        "Explain quantum computing.",
        "Quantum computing uses quantum bits or qubits that can exist in multiple states "
        "simultaneously through superposition. This allows quantum computers to process "
        "many possibilities at once, potentially solving certain problems much faster than "
        "classical computers.",
    ),
    (
        "How does encryption work?",
        "Encryption converts readable data into an unreadable format using mathematical "
        "algorithms and keys. The sender encrypts data with a key, and only someone with "
        "the correct decryption key can read the original message. Modern encryption uses "
        "complex algorithms like AES and RSA to ensure security.",
    ),
    (
        "What causes inflation?",
        "Inflation occurs when the general price level of goods and services rises over time. "
        "It can be caused by increased demand exceeding supply (demand-pull), rising production "
        "costs (cost-push), or expansion of the money supply. Central banks manage inflation "
        "through monetary policy, primarily by adjusting interest rates.",
    ),
    (
        "Describe how vaccines work.",
        "Vaccines work by training the immune system to recognize and fight specific pathogens. "
        "They contain weakened or inactivated forms of a virus or bacterium, or parts of it. "
        "When administered, the immune system produces antibodies and memory cells. If the "
        "person later encounters the actual pathogen, their immune system can respond quickly "
        "and effectively.",
    ),
]


async def run_experiment(judge_type: str, n_pairs: int, output_dir: str):
    """Run prompt sensitivity analysis."""
    if judge_type == "openai":
        judge = OpenAIJudge(model="gpt-4o", temperature=0.0)
    else:
        judge = AnthropicJudge(model="claude-sonnet-4-20250514", temperature=0.0)

    pairs = SAMPLE_PAIRS[:n_pairs]
    variants = get_all_variants()

    print(f"Prompt Sensitivity Analysis")
    print(f"Judge: {judge.model}")
    print(f"Pairs: {len(pairs)}")
    print(f"Variants: {len(variants)}")
    print(f"Total API calls: {len(pairs) * len(variants)}")
    print()

    summary = await run_prompt_sensitivity_study(
        judge=judge,
        test_pairs=pairs,
        variants=variants,
        max_concurrent=5,
    )

    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Mean coefficient of variation: {summary.mean_cv:.3f}")
    print(f"Mean score range: {summary.mean_range:.2f}")
    print(f"Mean std deviation: {summary.mean_std:.3f}")
    print(f"\nCategory sensitivity (mean CV):")
    for cat, cv in sorted(summary.category_sensitivity.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {cv:.3f}")
    print(f"\nMost stable variant: {summary.most_stable_variant}")
    print(f"Most volatile variant: {summary.most_volatile_variant}")
    print(f"Recommended rubric: {summary.recommended_rubric[:100]}...")

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompt_sensitivity.json", "w") as f:
        json.dump({
            "mean_cv": summary.mean_cv,
            "mean_range": summary.mean_range,
            "mean_std": summary.mean_std,
            "category_sensitivity": summary.category_sensitivity,
            "most_stable_variant": summary.most_stable_variant,
            "most_volatile_variant": summary.most_volatile_variant,
            "recommended_rubric": summary.recommended_rubric,
        }, f, indent=2)
    print(f"\nResults saved to {out}/")


def main():
    parser = argparse.ArgumentParser(description="Run prompt sensitivity analysis")
    parser.add_argument("--judge", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--n", type=int, default=3, help="Number of test pairs")
    parser.add_argument("--output", default="results/prompt_sensitivity")
    args = parser.parse_args()

    asyncio.run(run_experiment(args.judge, args.n, args.output))


if __name__ == "__main__":
    main()
