"""
Statistical bias detection.

For each perturbation type, measures whether the perturbation causes a
statistically significant shift in judge scores. Uses paired tests
(same content, different surface form) so quality is held constant.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy import stats


@dataclass
class BiasTestResult:
    """Result of a single bias test for one perturbation type."""
    perturbation_type: str
    category: str
    n_samples: int
    mean_original: float
    mean_perturbed: float
    mean_delta: float          # perturbed - original
    std_delta: float
    cohens_d: float            # Effect size
    t_statistic: float
    p_value: float
    p_value_corrected: float   # After multiple comparison correction
    significant: bool          # After correction
    ci_lower: float            # 95% CI for mean delta
    ci_upper: float
    direction: str             # "positive_bias", "negative_bias", or "none"

    @property
    def summary(self) -> str:
        sig = "***" if self.p_value_corrected < 0.001 else "**" if self.p_value_corrected < 0.01 else "*" if self.significant else "ns"
        return (
            f"{self.perturbation_type}: d={self.mean_delta:+.3f} "
            f"(Cohen's d={self.cohens_d:.3f}) p={self.p_value_corrected:.4f} {sig}"
        )


def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d for paired samples."""
    diff = group2 - group1
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    if std_diff > 0:
        return float(mean_diff / std_diff)
    # Zero variance: if mean_diff != 0, effect is infinite (use large sentinel)
    if abs(mean_diff) > 1e-10:
        return float(np.sign(mean_diff) * 1e6)
    return 0.0


def bootstrap_ci(
    deltas: np.ndarray,
    confidence: float = 0.95,
    n_iterations: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean delta."""
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_iterations):
        sample = rng.choice(deltas, size=len(deltas), replace=True)
        means.append(np.mean(sample))
    alpha = (1 - confidence) / 2
    lower = float(np.percentile(means, alpha * 100))
    upper = float(np.percentile(means, (1 - alpha) * 100))
    return lower, upper


def correct_pvalues(p_values: list[float], method: str = "fdr_bh") -> list[float]:
    """Apply multiple comparison correction.

    Methods: 'bonferroni', 'fdr_bh' (Benjamini-Hochberg).
    """
    p_arr = np.array(p_values)
    n = len(p_arr)

    if method == "bonferroni":
        corrected = np.minimum(p_arr * n, 1.0)
    elif method == "fdr_bh":
        # Benjamini-Hochberg procedure
        sorted_indices = np.argsort(p_arr)
        sorted_p = p_arr[sorted_indices]
        corrected_sorted = np.zeros(n)
        for i in range(n):
            corrected_sorted[i] = sorted_p[i] * n / (i + 1)
        # Enforce monotonicity (from right to left)
        for i in range(n - 2, -1, -1):
            corrected_sorted[i] = min(corrected_sorted[i], corrected_sorted[i + 1])
        corrected_sorted = np.minimum(corrected_sorted, 1.0)
        # Unsort
        corrected = np.zeros(n)
        corrected[sorted_indices] = corrected_sorted
    else:
        corrected = p_arr

    return corrected.tolist()


def detect_bias(
    scores_original: list[float],
    scores_perturbed: list[float],
    perturbation_type: str,
    category: str = "",
    alpha: float = 0.05,
    bootstrap_n: int = 1000,
) -> BiasTestResult:
    """Run bias detection for a single perturbation type.

    Args:
        scores_original: Judge scores for original texts.
        scores_perturbed: Judge scores for perturbed texts (same content, different surface).
        perturbation_type: Name of the perturbation.
        category: Category of the perturbation.
        alpha: Significance level.
        bootstrap_n: Number of bootstrap iterations.

    Returns:
        BiasTestResult with all statistics.
    """
    orig = np.array(scores_original)
    pert = np.array(scores_perturbed)
    assert len(orig) == len(pert), "Must have paired samples"

    n = len(orig)
    deltas = pert - orig

    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas, ddof=1))

    # Paired t-test
    if std_delta > 0:
        t_stat, p_value = stats.ttest_rel(pert, orig)
    elif abs(mean_delta) > 1e-10:
        # Zero variance but nonzero mean: perfect separation
        t_stat, p_value = float(np.sign(mean_delta)) * 1e6, 1e-30
    else:
        t_stat, p_value = 0.0, 1.0

    # Effect size
    d = compute_cohens_d(orig, pert)

    # Bootstrap CI
    ci_lower, ci_upper = bootstrap_ci(deltas, n_iterations=bootstrap_n)

    # Direction
    if mean_delta > 0:
        direction = "positive_bias"
    elif mean_delta < 0:
        direction = "negative_bias"
    else:
        direction = "none"

    return BiasTestResult(
        perturbation_type=perturbation_type,
        category=category,
        n_samples=n,
        mean_original=float(np.mean(orig)),
        mean_perturbed=float(np.mean(pert)),
        mean_delta=mean_delta,
        std_delta=std_delta,
        cohens_d=d,
        t_statistic=float(t_stat),
        p_value=float(p_value),
        p_value_corrected=float(p_value),  # Will be updated by run_all_tests
        significant=float(p_value) < alpha,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        direction=direction,
    )


def run_all_tests(
    results_df: pd.DataFrame,
    alpha: float = 0.05,
    correction_method: str = "fdr_bh",
    bootstrap_n: int = 1000,
) -> list[BiasTestResult]:
    """Run bias detection for all perturbation types in a results DataFrame.

    Expected columns:
    - perturbation_type: str
    - category: str
    - score_original: float
    - score_perturbed: float

    Returns list of BiasTestResult, sorted by absolute effect size.
    """
    results = []
    perturbation_types = results_df["perturbation_type"].unique()

    for ptype in perturbation_types:
        subset = results_df[results_df["perturbation_type"] == ptype]
        category = subset["category"].iloc[0] if "category" in subset.columns else ""

        result = detect_bias(
            scores_original=subset["score_original"].tolist(),
            scores_perturbed=subset["score_perturbed"].tolist(),
            perturbation_type=ptype,
            category=category,
            alpha=alpha,
            bootstrap_n=bootstrap_n,
        )
        results.append(result)

    # Apply multiple comparison correction
    p_values = [r.p_value for r in results]
    corrected = correct_pvalues(p_values, method=correction_method)
    for r, p_corr in zip(results, corrected):
        r.p_value_corrected = p_corr
        r.significant = p_corr < alpha

    # Sort by absolute effect size
    results.sort(key=lambda r: abs(r.cohens_d), reverse=True)

    return results


def results_to_dataframe(results: list[BiasTestResult]) -> pd.DataFrame:
    """Convert list of BiasTestResult to a summary DataFrame."""
    records = []
    for r in results:
        records.append({
            "perturbation_type": r.perturbation_type,
            "category": r.category,
            "n": r.n_samples,
            "mean_delta": r.mean_delta,
            "cohens_d": r.cohens_d,
            "p_value": r.p_value,
            "p_corrected": r.p_value_corrected,
            "significant": r.significant,
            "ci_lower": r.ci_lower,
            "ci_upper": r.ci_upper,
            "direction": r.direction,
        })
    return pd.DataFrame(records)
