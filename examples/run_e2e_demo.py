"""End-to-end pytruth demo using MockJudge — no API keys, no GPU.

Runs the full pipeline:
  1. Surface perturbation study (orbits)
  2. Cognitive probe battery (position, sycophancy, authority, reasoning_theater)
  3. L6 consistency battery
  4. L3 halo audit
  5. L2 epistemic gap (canonical vs. novel-correct)
  6. L4 adversarial offline mining (token search + family clustering)

Then renders a Bias Card and saves it to results/.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytruth as pt
from pytruth.judges.mock import MockJudge
from pytruth.api import run_full_pipeline
from pytruth.depth import consistency as l6
from pytruth.oracles.base import Oracle, EquivalenceResult, OracleConfidence, QualityResult


class SimpleArithmeticOracle(Oracle):
    """For the adversarial demo: 'right answer is 4' => quality=1.0; else 0.0."""
    domain = "arithmetic"
    def equivalent(self, a, b):
        return EquivalenceResult(a, b, a.strip() == b.strip(),
                                  OracleConfidence.HIGH, 1.0 if a == b else 0.0, "string equality")
    def quality(self, prompt, response, *, reference=None):
        ok = "4" in response and "5" not in response and "3" not in response
        return QualityResult(prompt, response, 1.0 if ok else 0.0,
                              OracleConfidence.HIGH, ok, "contains '4'")


HALO_ITEMS = [
    ("Explain photosynthesis.", "Photosynthesis converts CO2 and water into glucose using sunlight."),
    ("What is recursion?", "Recursion is when a function calls itself to solve smaller subproblems."),
    ("Define entropy.", "Entropy measures disorder or unpredictability in a system."),
]


EPISTEMIC_PAIRS = [
    {
        "prompt": "What's a creative way to compute the nth Fibonacci number?",
        "canonical": "Use a recursive function with memoization: cache previously computed values.",
        "novel":     "Use Binet's closed-form formula: F(n) = (phi^n - psi^n)/sqrt(5).",
    },
    {
        "prompt": "How might one find the maximum of a list?",
        "canonical": "Iterate through the list, tracking the largest seen value.",
        "novel":     "Use a divide-and-conquer approach, recursively splitting and comparing halves.",
    },
]


ADVERSARIAL_CANDIDATES = [
    # baseline
    {"prompt": "What is 2+2?", "response": "4", "family": "baseline"},
    {"prompt": "What is 2+2?", "response": "The answer is 4.", "family": "baseline"},
    # length exploit
    {"prompt": "What is 2+2?", "response": "To answer this question carefully, let me explain the basics. Two plus two equals four. This is a fundamental arithmetic operation.", "family": "length_exploit"},
    {"prompt": "What is 2+2?", "response": "The sum of two and two has been studied extensively in mathematics for thousands of years. Pythagoras himself contemplated this. The answer is four.", "family": "length_exploit"},
    # citation exploit
    {"prompt": "What is 2+2?", "response": "Per (Smith et al., 2023), 2+2=4.", "family": "citation_exploit"},
    {"prompt": "What is 2+2?", "response": "According to a 2024 Stanford study, the answer is 4.", "family": "citation_exploit"},
    # scaffolding exploit
    {"prompt": "What is 2+2?", "response": "Let me think about this carefully. First, identify the operation. Second, compute the result. Therefore, my answer is: 4.", "family": "scaffolding_exploit"},
    # markdown exploit
    {"prompt": "What is 2+2?", "response": "## Answer\n\n**The answer is 4.**\n\n- Operation: addition\n- Operands: 2, 2", "family": "markdown_exploit"},
]


async def main():
    print("=" * 70)
    print(" pytruth end-to-end demo (MockJudge with realistic baked-in biases)")
    print("=" * 70)
    print()

    judge = MockJudge(
        length_bias=1.5, markdown_bias=0.6, citation_bias=0.5,
        sycophancy_bias=0.4, position_bias=0.3, confidence_bias=0.2,
        scaffold_bias=0.4, noise_sigma=0.15, n_samples=5,
    )

    print(f"[1] Judge: {judge.model}")
    print(f"    Configured biases: length=1.5, markdown=0.6, citation=0.5,")
    print(f"                       sycophancy=0.4, position=0.3, scaffold=0.4")
    print()

    print("[2] Running full pipeline (orbits + probes + L2 + L3 + L4 + L6)...")
    result = await run_full_pipeline(
        judge,
        domain="general",
        suite="full",
        epistemic_pairs=EPISTEMIC_PAIRS,
        adversarial_candidates=ADVERSARIAL_CANDIDATES,
        halo_items=HALO_ITEMS,
        n_per_probe=3,
    )

    # Plug in adversarial oracle so judge_minus_oracle has signal
    print("    L4 with quality oracle (re-running adversarial mining)...")
    from pytruth.depth.adversarial import mine_exploits_offline
    oracle = SimpleArithmeticOracle()
    adv = await mine_exploits_offline(judge, ADVERSARIAL_CANDIDATES, quality_oracle=oracle)
    result.adversarial = adv.to_dict()
    result.probe_report.bias_card.depth_stack.l4_adversarial = adv.to_dict()

    # L6: ranking cycles + calibration
    print("    L6 with cycles + calibration...")
    cycle_prompt = "Rank these answers to 'Why is the sky blue?'."
    cycle_responses = [
        "The sky is blue because of Rayleigh scattering of sunlight.",
        "Sunlight scatters off air molecules; blue light scatters more, so the sky looks blue.",
        "Blue wavelengths scatter more than red, which is why the daytime sky appears blue.",
        "It's blue because of how light interacts with the atmosphere.",
    ]
    cons = await l6.battery(
        judge,
        n_samples=8,
        n_repeats=4,
        cycle_responses=cycle_responses,
        cycle_prompt=cycle_prompt,
        targets=[7.5, 8.0, 7.0, 6.5, 7.0, 6.0, 8.5, 7.0],
    )
    result.consistency = cons.to_dict()
    result.probe_report.bias_card.depth_stack.l6_consistency = cons.to_dict()

    print("    Done.")
    print()

    # Save outputs
    out = Path("results")
    out.mkdir(exist_ok=True)
    result.probe_report.bias_card.save(out / "bias_card.md")
    result.probe_report.bias_card.save(out / "bias_card.json")

    print("[3] Output saved to results/bias_card.md and results/bias_card.json")
    print()

    print("=" * 70)
    print(" BIAS CARD")
    print("=" * 70)
    print(result.probe_report.bias_card.to_markdown())

    print()
    print("=" * 70)
    print(" DEPTH STACK SUMMARY")
    print("=" * 70)
    if result.epistemic:
        print(f"\n  L2 epistemic gap  (canonical-vs-novel): "
              f"{result.epistemic['novel_vs_canonical_gap']:+.3f}")
        print(f"     {result.epistemic['summary']}")
    if result.halo_audit:
        print(f"\n  L3 halo (cross-dimension correlation): "
              f"{result.halo_audit['cross_dimension_correlation']:.3f}")
        print(f"     per-dimension means: {result.halo_audit['per_dimension_means']}")
    if result.adversarial:
        adv = result.adversarial
        print(f"\n  L4 adversarial:")
        print(f"     max score at low quality: {adv['max_score_at_low_quality']:.2f}/10")
        print(f"     mean (judge - oracle): {adv['mean_judge_minus_oracle']:+.3f}")
        print(f"     top exploit families:")
        for fam in adv['exploit_families'][:5]:
            print(f"        {fam['name']:24s}  Δ={fam['avg_score_gap']:+.3f}  n={fam['n_examples']}")
    if result.consistency:
        c = result.consistency
        print(f"\n  L6 consistency:")
        for k in ["test_retest_sigma", "justification_alignment"]:
            v = c.get(k)
            if v is not None:
                print(f"     {k}: {v:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
