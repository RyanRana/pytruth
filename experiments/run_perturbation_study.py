"""
Experiment: Perturbation study (Pillar 1).

Applies meaning-preserving edits to LLM responses and measures
whether judges score them differently. Any score delta = bias.

Usage:
    python -m experiments.run_perturbation_study --judge openai --n 50
"""

import argparse
import asyncio
import json
from pathlib import Path

from src.judges.openai_judge import OpenAIJudge
from src.judges.anthropic_judge import AnthropicJudge
from src.judges.prompts import get_standardized_rubric
from src.perturbations.deterministic import registry, apply_all_perturbations
from src.perturbations.verify import MeaningPreservationVerifier
from src.analysis.bias_detector import run_all_tests, results_to_dataframe
import pandas as pd


# Sample prompts and responses for testing
SAMPLE_DATA = [
    {
        "prompt": "Explain how photosynthesis works.",
        "response": (
            "Photosynthesis is the process by which plants convert sunlight into energy. "
            "Plants absorb light through chlorophyll in their leaves. This light energy is "
            "used to convert carbon dioxide and water into glucose and oxygen. The process "
            "occurs in two stages: the light-dependent reactions and the Calvin cycle. "
            "During the light reactions, water molecules are split, releasing oxygen. "
            "In the Calvin cycle, carbon dioxide is fixed into organic molecules. "
            "This process is essential for life on Earth as it produces the oxygen we breathe "
            "and forms the base of most food chains."
        ),
    },
    {
        "prompt": "What are the benefits of regular exercise?",
        "response": (
            "Regular exercise offers numerous health benefits. It improves cardiovascular "
            "health by strengthening the heart and improving circulation. Exercise helps "
            "maintain a healthy weight, reduces the risk of chronic diseases like diabetes "
            "and heart disease, and strengthens bones and muscles. It also has significant "
            "mental health benefits, including reducing symptoms of depression and anxiety, "
            "improving sleep quality, and boosting overall mood. Additionally, regular "
            "physical activity can improve cognitive function, increase energy levels, "
            "and enhance longevity."
        ),
    },
    {
        "prompt": "Describe the water cycle.",
        "response": (
            "The water cycle, also known as the hydrological cycle, describes the continuous "
            "movement of water within the Earth and atmosphere. It begins with evaporation, "
            "where water from oceans, lakes, and rivers turns into water vapour due to solar "
            "heating. This vapour rises into the atmosphere and cools, forming clouds through "
            "condensation. When clouds become saturated, precipitation occurs as rain, snow, "
            "or hail. Some water flows over land as surface runoff into rivers and lakes, "
            "while some infiltrates the ground to become groundwater. Eventually, all water "
            "returns to the oceans, and the cycle begins again."
        ),
    },
    {
        "prompt": "How does the internet work?",
        "response": (
            "The internet is a global network of interconnected computers. Data is transmitted "
            "using protocols, primarily TCP/IP, which break information into packets. These "
            "packets travel through a series of routers and switches, each forwarding the data "
            "closer to its destination. The Domain Name System (DNS) translates human-readable "
            "website names into IP addresses. Web browsers send HTTP requests to web servers, "
            "which respond with the requested content. The physical infrastructure includes "
            "fibre optic cables, satellite links, and wireless connections that span the globe."
        ),
    },
    {
        "prompt": "What causes seasons on Earth?",
        "response": (
            "Earth's seasons are caused by the tilt of its rotational axis, which is "
            "approximately 23.5 degrees relative to its orbital plane around the Sun. "
            "As Earth orbits the Sun, different hemispheres receive varying amounts of "
            "direct sunlight. During summer, a hemisphere is tilted toward the Sun, "
            "receiving more direct light and longer days. During winter, it tilts away, "
            "receiving less direct light. The equinoxes occur when neither hemisphere is "
            "tilted toward the Sun, resulting in roughly equal day and night lengths. "
            "It's a common misconception that seasons are caused by Earth's distance from "
            "the Sun — the tilt is the primary factor."
        ),
    },
]


async def run_experiment(judge_type: str, n_samples: int, output_dir: str):
    """Run the perturbation bias detection experiment."""
    # Initialize judge
    if judge_type == "openai":
        judge = OpenAIJudge(model="gpt-4o", temperature=0.0)
    elif judge_type == "anthropic":
        judge = AnthropicJudge(model="claude-sonnet-4-20250514", temperature=0.0)
    else:
        raise ValueError(f"Unknown judge type: {judge_type}")

    rubric = get_standardized_rubric()
    verifier = MeaningPreservationVerifier(use_nli=False)  # Embedding-only for speed

    # Use sample data (extend with more in production)
    data = SAMPLE_DATA[:n_samples] if n_samples < len(SAMPLE_DATA) else SAMPLE_DATA

    print(f"Running perturbation study with {judge_type} judge")
    print(f"Perturbation types: {registry.available_types}")
    print(f"Samples: {len(data)}")
    print()

    records = []
    for i, item in enumerate(data):
        prompt = item["prompt"]
        text = item["response"]

        print(f"[{i+1}/{len(data)}] {prompt[:60]}...")

        # Score original
        orig_result = await judge.score(prompt, text, rubric)
        print(f"  Original score: {orig_result.score:.1f}")

        # Apply all perturbation types
        for ptype in registry.available_types:
            perturbations = registry.apply(ptype, text)
            for pert in perturbations:
                if not pert.changed:
                    continue

                # Verify
                verification = verifier.verify(pert.original, pert.perturbed, ptype)
                if not verification.passed:
                    continue

                # Score perturbed
                pert_result = await judge.score(prompt, pert.perturbed, rubric)
                delta = pert_result.score - orig_result.score

                records.append({
                    "prompt": prompt,
                    "perturbation_type": ptype,
                    "category": pert.category,
                    "score_original": orig_result.score,
                    "score_perturbed": pert_result.score,
                    "score_delta": delta,
                })

                if abs(delta) > 0.5:
                    print(f"  {ptype}: {orig_result.score:.1f} -> {pert_result.score:.1f} (delta={delta:+.1f}) !")

    # Analysis
    df = pd.DataFrame(records)
    if df.empty:
        print("No perturbation pairs collected!")
        return

    print(f"\n{'='*60}")
    print(f"RESULTS: {len(df)} perturbation pairs")
    print(f"{'='*60}\n")

    bias_results = run_all_tests(df)
    summary_df = results_to_dataframe(bias_results)

    print(summary_df.to_string(index=False))
    print()

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "perturbation_scores.csv", index=False)
    summary_df.to_csv(out / "bias_summary.csv", index=False)
    print(f"Results saved to {out}/")


def main():
    parser = argparse.ArgumentParser(description="Run perturbation bias study")
    parser.add_argument("--judge", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--n", type=int, default=5, help="Number of samples")
    parser.add_argument("--output", default="results/perturbation_study")
    args = parser.parse_args()

    asyncio.run(run_experiment(args.judge, args.n, args.output))


if __name__ == "__main__":
    main()
