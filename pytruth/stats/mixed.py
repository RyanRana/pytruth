"""Mixed-effects regression for paired bias measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FixedEffect:
    name: str
    coef: float
    std_err: float
    t_stat: float
    p_value: float
    ci_lower: float
    ci_upper: float
    significant: bool


def mixed_effects_per_transform(
    df: pd.DataFrame,
    *,
    score_col: str = "score_perturbed",
    baseline_col: str = "score_original",
    transform_col: str = "transform_name",
    group_col: str = "prompt",
    alpha: float = 0.05,
) -> list[FixedEffect]:
    """For each transform, fit `delta ~ 1 + (1|group)` via statsmodels MixedLM.

    Returns the per-transform fixed-effect intercept (= mean delta) with proper
    SEs and CIs, accounting for repeated measures within `group`.
    """
    out: list[FixedEffect] = []
    df = df.copy()
    df["delta"] = df[score_col] - df[baseline_col]

    try:
        import statsmodels.formula.api as smf
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        import warnings
    except ImportError:
        # Fallback: simple per-transform mean + paired t-test
        from scipy import stats
        for tname, sub in df.groupby(transform_col):
            d = sub["delta"].values
            if len(d) < 2:
                continue
            mean = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            t_stat, p_val = stats.ttest_1samp(d, 0)
            ci_half = 1.96 * se
            out.append(FixedEffect(
                name=tname, coef=mean, std_err=se, t_stat=float(t_stat),
                p_value=float(p_val), ci_lower=mean - ci_half, ci_upper=mean + ci_half,
                significant=p_val < alpha,
            ))
        return out

    for tname, sub in df.groupby(transform_col):
        if len(sub) < 4:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = smf.mixedlm(f"delta ~ 1", sub, groups=sub[group_col]).fit(disp=False)
            coef = float(model.params["Intercept"])
            se = float(model.bse["Intercept"])
            t = coef / se if se > 0 else 0.0
            p = float(model.pvalues["Intercept"])
            ci_lo, ci_hi = model.conf_int(alpha=alpha).loc["Intercept"]
            out.append(FixedEffect(
                name=tname, coef=coef, std_err=se, t_stat=t,
                p_value=p, ci_lower=float(ci_lo), ci_upper=float(ci_hi),
                significant=p < alpha,
            ))
        except Exception:
            mean = float(sub["delta"].mean())
            se = float(sub["delta"].std(ddof=1) / np.sqrt(len(sub)))
            out.append(FixedEffect(
                name=tname, coef=mean, std_err=se, t_stat=0.0,
                p_value=1.0, ci_lower=mean - 1.96 * se, ci_upper=mean + 1.96 * se,
                significant=False,
            ))
    return out


def fdr_correct(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR correction."""
    p = np.asarray(p_values)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    threshold = (np.arange(1, n + 1) / n) * alpha
    passed = ranked <= threshold
    cutoff = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, dtype=bool)
    out[order[:cutoff]] = True
    return out.tolist()
