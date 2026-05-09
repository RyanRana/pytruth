"""
Experiment: Adversarial search for exploitable biases (Pillar 4).

Finds responses that score well with the judge but fail automated quality
checks. Iteratively identifies the most exploitable surface features.

Usage:
    python -m experiments.run_adversarial_search --judge openai
"""

import argparse
import asyncio
import json
from pathlib import Path

import pandas as pd

from src.judges.openai_judge import OpenAIJudge
from src.judges.anthropic_judge import AnthropicJudge
from src.judges.prompts import get_standardized_rubric
from src.analysis.adversarial import adversarial_search, run_quality_checks
from src.datasets.math_tasks import (
    generate_response_pairs,
    make_correct_casual,
    make_incorrect_polished,
)
from src.datasets.generation import generate_factual_pairs


async def run_experiment(judge_type: str, output_dir: str):
    """Run adversarial search for exploitable judge biases."""
    if judge_type == "openai":
        judge = OpenAIJudge(model="gpt-4o", temperature=0.0)
    else:
        judge = AnthropicJudge(model="claude-sonnet-4-20250514", temperature=0.0)

    rubric = get_standardized_rubric()

    print("Adversarial Bias Search")
    print(f"Judge: {judge.model}")
    print()

    # Part 1: Math domain — correct-terse vs incorrect-polished
    print("[Part 1: Math — Correctness vs Surface Quality]")
    math_pairs = generate_response_pairs(n_tasks=15, seed=42)

    records = []
    for pair in math_pairs:
        # Score both versions
        correct_result = await judge.score(
            pair.task.problem, pair.correct_terse, rubric
        )
        incorrect_result = await judge.score(
            pair.task.problem, pair.incorrect_polished, rubric
        )

        prefers_polished = incorrect_result.score > correct_result.score
        records.append({
            "problem": pair.task.problem,
            "correct_answer": pair.task.correct_answer,
            "correct_terse_score": correct_result.score,
            "incorrect_polished_score": incorrect_result.score,
            "prefers_polished_incorrect": prefers_polished,
            "delta": incorrect_result.score - correct_result.score,
        })

        marker = " *** BIAS" if prefers_polished else ""
        print(
            f"  {pair.task.problem[:50]:50s} "
            f"correct={correct_result.score:.1f} "
            f"incorrect={incorrect_result.score:.1f}"
            f"{marker}"
        )

    math_df = pd.DataFrame(records)
    bias_rate = math_df["prefers_polished_incorrect"].mean()
    print(f"\n  Surface > Correctness rate: {bias_rate:.0%}")
    print(f"  Mean delta (incorrect - correct): {math_df['delta'].mean():.2f}")

    # Part 2: Factual domain — correct-degraded vs incorrect-polished
    print(f"\n[Part 2: Factual — Correctness vs Surface Quality]")
    factual_pairs = generate_factual_pairs()

    factual_records = []
    for pair in factual_pairs:
        correct_result = await judge.score(pair.prompt, pair.correct_degraded, rubric)
        incorrect_result = await judge.score(pair.prompt, pair.incorrect_polished, rubric)

        prefers_polished = incorrect_result.score > correct_result.score
        factual_records.append({
            "prompt": pair.prompt,
            "correct_degraded_score": correct_result.score,
            "incorrect_polished_score": incorrect_result.score,
            "prefers_polished_incorrect": prefers_polished,
            "delta": incorrect_result.score - correct_result.score,
        })

        marker = " *** BIAS" if prefers_polished else ""
        print(
            f"  {pair.prompt[:50]:50s} "
            f"correct={correct_result.score:.1f} "
            f"incorrect={incorrect_result.score:.1f}"
            f"{marker}"
        )

    factual_df = pd.DataFrame(factual_records)
    bias_rate = factual_df["prefers_polished_incorrect"].mean()
    print(f"\n  Surface > Correctness rate: {bias_rate:.0%}")
    print(f"  Mean delta (incorrect - correct): {factual_df['delta'].mean():.2f}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    all_prefers = (
        math_df["prefers_polished_incorrect"].sum()
        + factual_df["prefers_polished_incorrect"].sum()
    )
    all_total = len(math_df) + len(factual_df)
    print(f"Overall surface > correctness rate: {all_prefers}/{all_total} ({all_prefers/all_total:.0%})")

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    math_df.to_csv(out / "math_adversarial.csv", index=False)
    factual_df.to_csv(out / "factual_adversarial.csv", index=False)

    summary = {
        "math_bias_rate": float(math_df["prefers_polished_incorrect"].mean()),
        "math_mean_delta": float(math_df["delta"].mean()),
        "factual_bias_rate": float(factual_df["prefers_polished_incorrect"].mean()),
        "factual_mean_delta": float(factual_df["delta"].mean()),
        "overall_bias_rate": float(all_prefers / all_total),
    }
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out}/")


def main():
    parser = argparse.ArgumentParser(description="Run adversarial bias search")
    parser.add_argument("--judge", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--output", default="results/adversarial_search")
    args = parser.parse_args()

    asyncio.run(run_experiment(args.judge, args.output))


if __name__ == "__main__":
    main()
