"""
End-to-end pipeline orchestration.

Runs the full bias detection experiment:
1. Prompt sensitivity analysis → select standardized evaluation prompt
2. Generate perturbations → verify meaning preservation
3. Score originals + perturbations through judge(s)
4. Statistical analysis → detect biases, compute effect sizes
5. Feature regression → quantify and debias
6. Domain transfer test → check generalizability
7. Adversarial search → find most exploitable biases
8. Report generation
"""

import asyncio
import json
import os
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .perturbations.deterministic import registry, apply_all_perturbations, PerturbationResult
from .perturbations.verify import MeaningPreservationVerifier
from .judges.base import Judge, JudgeResult
from .judges.prompts import get_all_variants, get_standardized_rubric
from .analysis.bias_detector import run_all_tests, results_to_dataframe, BiasTestResult
from .analysis.feature_regression import BiasRegressor, extract_features
from .analysis.prompt_sensitivity import (
    run_prompt_sensitivity_study,
    PromptSensitivitySummary,
)


@dataclass
class PipelineConfig:
    """Configuration for the full pipeline."""
    # Which perturbation types to test
    perturbation_types: list[str] | None = None  # None = all

    # Verification settings
    verify_embedding_threshold: float = 0.95
    verify_nli: bool = True

    # Experiment settings
    n_prompt_sensitivity_pairs: int = 20
    n_perturbation_samples: int = 100
    max_concurrent: int = 5

    # Analysis settings
    alpha: float = 0.05
    correction_method: str = "fdr_bh"
    bootstrap_n: int = 1000
    min_effect_size: float = 0.2

    # Output
    output_dir: str = "results"


@dataclass
class PipelineResults:
    """Full results from a pipeline run."""
    timestamp: str
    judge_model: str
    config: PipelineConfig

    # Stage results
    prompt_sensitivity: PromptSensitivitySummary | None = None
    standardized_rubric: str = ""
    bias_results: list[BiasTestResult] | None = None
    regression_r_squared: float | None = None
    top_biases: list[tuple[str, float]] | None = None


class BiasDetectionPipeline:
    """Orchestrates the full bias detection experiment."""

    def __init__(self, judge: Judge, config: PipelineConfig | None = None):
        self.judge = judge
        self.config = config or PipelineConfig()
        self.verifier = MeaningPreservationVerifier(
            embedding_threshold=self.config.verify_embedding_threshold,
            use_nli=self.config.verify_nli,
        )
        self._results_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Stage 1: Prompt sensitivity
    # ------------------------------------------------------------------

    async def run_prompt_sensitivity(
        self,
        test_pairs: list[tuple[str, str]],
    ) -> PromptSensitivitySummary:
        """Stage 1: Measure prompt sensitivity and select standardized rubric."""
        print("[Stage 1] Running prompt sensitivity analysis...")
        summary = await run_prompt_sensitivity_study(
            judge=self.judge,
            test_pairs=test_pairs,
            max_concurrent=self.config.max_concurrent,
        )
        print(f"  Mean CV: {summary.mean_cv:.3f}")
        print(f"  Mean score range: {summary.mean_range:.2f}")
        print(f"  Most stable variant: {summary.most_stable_variant}")
        print(f"  Category sensitivity: {summary.category_sensitivity}")
        return summary

    # ------------------------------------------------------------------
    # Stage 2: Perturbation + scoring
    # ------------------------------------------------------------------

    async def run_perturbation_study(
        self,
        texts: list[str],
        prompts: list[str],
        rubric: str,
    ) -> pd.DataFrame:
        """Stage 2: Apply perturbations, verify, score originals and perturbations.

        Args:
            texts: Response texts to perturb.
            prompts: Original prompts for each text.
            rubric: Standardized evaluation rubric.

        Returns:
            DataFrame with columns: prompt, original_text, perturbed_text,
            perturbation_type, category, score_original, score_perturbed.
        """
        print("[Stage 2] Running perturbation study...")
        records = []
        available_types = self.config.perturbation_types or registry.available_types
        total = len(texts) * len(available_types)
        done = 0

        for text, prompt in zip(texts, prompts):
            # Score original once
            orig_result = await self.judge.score(prompt, text, rubric)

            # Apply each perturbation type
            for ptype in available_types:
                perturbations = registry.apply(ptype, text)
                for pert in perturbations:
                    if not pert.changed:
                        continue

                    # Verify meaning preservation
                    verification = self.verifier.verify(
                        pert.original, pert.perturbed, ptype
                    )
                    if not verification.passed:
                        continue

                    # Score perturbed
                    pert_result = await self.judge.score(prompt, pert.perturbed, rubric)

                    records.append({
                        "prompt": prompt,
                        "original_text": text,
                        "perturbed_text": pert.perturbed,
                        "perturbation_type": ptype,
                        "category": pert.category,
                        "score_original": orig_result.score,
                        "score_perturbed": pert_result.score,
                        "score_delta": pert_result.score - orig_result.score,
                        "verification_tier": verification.tier.value,
                        "verification_confidence": verification.confidence,
                    })

                done += 1
                if done % 10 == 0:
                    print(f"  Progress: {done}/{total} perturbation types processed")

        df = pd.DataFrame(records)
        self._results_df = df
        print(f"  Collected {len(df)} scored perturbation pairs")
        return df

    # ------------------------------------------------------------------
    # Stage 3: Bias detection
    # ------------------------------------------------------------------

    def run_bias_detection(
        self,
        results_df: pd.DataFrame | None = None,
    ) -> list[BiasTestResult]:
        """Stage 3: Statistical tests for each perturbation type."""
        print("[Stage 3] Running bias detection...")
        df = results_df if results_df is not None else self._results_df
        if df is None or df.empty:
            print("  No data to analyze!")
            return []

        results = run_all_tests(
            df,
            alpha=self.config.alpha,
            correction_method=self.config.correction_method,
            bootstrap_n=self.config.bootstrap_n,
        )

        significant = [r for r in results if r.significant]
        print(f"  Found {len(significant)}/{len(results)} significant biases:")
        for r in significant:
            print(f"    {r.summary}")

        return results

    # ------------------------------------------------------------------
    # Stage 4: Feature regression
    # ------------------------------------------------------------------

    def run_feature_regression(
        self,
        texts: list[str],
        scores: list[float],
    ) -> dict:
        """Stage 4: Fit regression model to separate quality from surface bias."""
        print("[Stage 4] Running feature regression...")
        regressor = BiasRegressor()
        result = regressor.fit(texts, scores)

        print(f"  R^2: {result.r_squared:.3f} (CV: {result.cv_r_squared:.3f})")
        print(f"  Surface bias magnitude: {result.surface_bias_magnitude:.3f}")
        print(f"  Top biases:")
        for feat, coef in result.top_biases[:5]:
            print(f"    {feat}: {coef:+.4f}")

        return {
            "r_squared": result.r_squared,
            "cv_r_squared": result.cv_r_squared,
            "surface_bias_magnitude": result.surface_bias_magnitude,
            "top_biases": result.top_biases,
            "coefficients": result.coefficients,
        }

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    async def run_full_pipeline(
        self,
        texts: list[str],
        prompts: list[str],
        sensitivity_pairs: list[tuple[str, str]] | None = None,
    ) -> PipelineResults:
        """Run the complete bias detection pipeline.

        Args:
            texts: Response texts to analyze.
            prompts: Original prompts corresponding to each text.
            sensitivity_pairs: (prompt, response) pairs for prompt sensitivity.
                If None, uses first N texts.
        """
        timestamp = datetime.now().isoformat()
        print(f"=== Bias Detection Pipeline ===")
        print(f"Judge: {self.judge.model}")
        print(f"Samples: {len(texts)}")
        print()

        # Stage 1: Prompt sensitivity
        if sensitivity_pairs is None:
            n = min(self.config.n_prompt_sensitivity_pairs, len(texts))
            sensitivity_pairs = list(zip(prompts[:n], texts[:n]))

        sensitivity = await self.run_prompt_sensitivity(sensitivity_pairs)
        rubric = sensitivity.recommended_rubric or get_standardized_rubric()
        print()

        # Stage 2: Perturbation study
        results_df = await self.run_perturbation_study(texts, prompts, rubric)
        print()

        # Stage 3: Bias detection
        bias_results = self.run_bias_detection(results_df)
        print()

        # Stage 4: Feature regression
        all_scores = results_df["score_original"].tolist()
        regression = self.run_feature_regression(texts[:len(all_scores)], all_scores)
        print()

        # Save results
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results_df.to_csv(output_dir / "perturbation_scores.csv", index=False)
        bias_summary = results_to_dataframe(bias_results)
        bias_summary.to_csv(output_dir / "bias_summary.csv", index=False)

        with open(output_dir / "regression.json", "w") as f:
            json.dump({
                "r_squared": regression["r_squared"],
                "cv_r_squared": regression["cv_r_squared"],
                "top_biases": regression["top_biases"],
            }, f, indent=2)

        print(f"Results saved to {output_dir}/")

        return PipelineResults(
            timestamp=timestamp,
            judge_model=self.judge.model,
            config=self.config,
            prompt_sensitivity=sensitivity,
            standardized_rubric=rubric,
            bias_results=bias_results,
            regression_r_squared=regression["r_squared"],
            top_biases=regression["top_biases"],
        )


def load_config(config_path: str = "config.yaml") -> PipelineConfig:
    """Load pipeline config from YAML file."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    exp = raw.get("experiment", {})
    analysis = raw.get("analysis", {})
    perturb = raw.get("perturbations", {})
    verification = raw.get("verification", {})

    return PipelineConfig(
        perturbation_types=perturb.get("deterministic", {}).get("enabled_types"),
        verify_embedding_threshold=verification.get("embedding", {}).get("threshold", 0.95),
        verify_nli=True,
        n_prompt_sensitivity_pairs=exp.get("prompt_sensitivity", {}).get("samples_per_variant", 20),
        n_perturbation_samples=exp.get("perturbation_study", {}).get("samples_per_perturbation", 100),
        alpha=analysis.get("significance_level", 0.05),
        correction_method=analysis.get("correction_method", "fdr_bh"),
        bootstrap_n=analysis.get("bootstrap_iterations", 1000),
        min_effect_size=analysis.get("min_effect_size", 0.2),
    )
