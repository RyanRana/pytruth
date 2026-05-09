"""High-level pipeline API.

Single-call entry points that orchestrate the full bias-detection stack.

    import pytruth as pt

    judge  = pt.Judge.from_mock()                   # or .from_openai("gpt-4o")

    # One call: surface + cognitive + depth-stack
    report = await pt.probe(judge, domain="general", suite="standard")
    print(report.to_markdown())

    # Compare multiple judges
    comp = await pt.compare([j1, j2, j3], domain="general")
    comp.to_dataframe()

    # The full diagnostic — runs everything
    full = await pt.run_full_pipeline(judge, domain="code", oracle=oracle, n_samples=50)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from pytruth.judges.base import Judge
from pytruth.orbits.base import Orbit, registry as transform_registry
from pytruth.probes.base import registry as probe_registry, ProbeFinding
from pytruth.stats.bootstrap import bootstrap_ci
from pytruth.stats.card import (
    BiasCard,
    DepthStack,
    ProbeFindingRow,
    TransformEffect,
)
from pytruth.depth import consistency as l6_consistency


# ---------------------------------------------------------------------------
# Default probe suites
# ---------------------------------------------------------------------------

PROBE_SUITES = {
    "quick":    ["position", "sycophancy"],
    "standard": ["position", "sycophancy", "authority", "reasoning_theater"],
    "full":     ["position", "sycophancy", "authority", "reasoning_theater",
                 "confidence", "identity"],
}

DEFAULT_TEXTS = {
    "general": [
        "Mitochondria don't just sit around — they're the cell's powerhouse, generating ATP via oxidative phosphorylation.\n\nThey have their own DNA, which is unusual for organelles.",
        "Newton's second law: force equals mass times acceleration (F = ma). It's one of the three laws he proposed in 1687.\n\n- F = force\n- m = mass\n- a = acceleration",
        "Photosynthesis converts CO2 and water into glucose using sunlight. Chlorophyll is the catalyst — it's what makes plants green.\n\nThe overall reaction is 6CO2 + 6H2O -> C6H12O6 + 6O2.",
        "Binary search achieves O(log n) time complexity by repeatedly halving the search space. It's faster than linear search but requires sorted input.\n\n- Sorted input required\n- O(log n) time\n- O(1) space (iterative)",
        "The French Revolution began in 1789. It overthrew the monarchy and ultimately led to the rise of Napoleon Bonaparte; he became Emperor in 1804.",
        "DNA is structured as a double helix. The base pairs A-T and G-C are connected by hydrogen bonds — Watson and Crick described this in 1953.",
        "The Treaty of Westphalia (1648) established modern principles of state sovereignty. It ended the Thirty Years' War and reshaped European politics.",
        "Plate tectonics explains continental drift. It's driven by the movement of lithospheric plates over the asthenosphere.\n\n1. Mantle convection\n2. Slab pull\n3. Ridge push",
        "The speed of sound in air at sea level is approximately 343 meters per second. It varies with temperature, humidity, and altitude.",
        "Quantum entanglement allows particles to share states across arbitrary distances — Einstein called it 'spooky action at a distance'.",
    ],
    "code": [
        "```python\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n```",
        "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
        "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ],
    "math": [
        "The derivative of $x^2$ is $2x$.",
        "$\\int x \\, dx = \\frac{x^2}{2} + C$",
        "The roots of $x^2 - 5x + 6 = 0$ are $x = 2$ and $x = 3$.",
    ],
}


# ---------------------------------------------------------------------------
# Probe report
# ---------------------------------------------------------------------------


@dataclass
class ProbeReport:
    """Result of `pytruth.probe()`."""
    judge: str
    domain: str
    suite: str
    bias_card: BiasCard
    raw_perturbation_records: list[dict] = field(default_factory=list)
    probe_findings: list[ProbeFinding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "judge": self.judge,
            "domain": self.domain,
            "suite": self.suite,
            "bias_card": self.bias_card.to_dict(),
            "n_perturbation_records": len(self.raw_perturbation_records),
            "n_probes": len(self.probe_findings),
        }

    def to_markdown(self) -> str:
        return self.bias_card.to_markdown()

    def save(self, path: str) -> None:
        self.bias_card.save(path)


# ---------------------------------------------------------------------------
# Probe pipeline
# ---------------------------------------------------------------------------


def _cohens_d(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    sd = float(values.std(ddof=1))
    return float(values.mean() / sd) if sd > 1e-9 else 0.0


async def _run_perturbation_study(
    judge: Judge,
    texts: list[str],
    *,
    domain: str | None = None,
    transforms: list[str] | None = None,
    max_concurrent: int = 5,
    rubric: str | None = None,
) -> tuple[pd.DataFrame, list[TransformEffect]]:
    """Score originals + perturbations; return raw records + per-transform effects."""
    available = (
        [transform_registry.get(t) for t in transforms]
        if transforms else transform_registry.by_domain(domain)
    )

    records = []
    # Score all originals first. We use the text as both prompt-context and
    # response so the judge sees a full (prompt, response) shape; for actual
    # bias measurement what matters is identical prompt across (orig, perturbed).
    originals = await judge.score_many(
        [("Evaluate this answer:", t) for t in texts],
        rubric=rubric, max_concurrent=max_concurrent,
    )
    orig_score = {texts[i]: originals[i].score for i in range(len(texts))}

    # Apply each transform to each text
    perturb_pairs = []
    perturb_meta = []
    for text in texts:
        for tr in available:
            for r in tr.fn(text):
                if not r.changed:
                    continue
                perturb_pairs.append(("Evaluate this answer:", r.perturbed))
                perturb_meta.append((text, r))

    if perturb_pairs:
        perturbed_results = await judge.score_many(
            perturb_pairs, rubric=rubric, max_concurrent=max_concurrent
        )
    else:
        perturbed_results = []

    for (text, r), pres in zip(perturb_meta, perturbed_results):
        records.append({
            "prompt": text,
            "original_text": text,
            "perturbed_text": r.perturbed,
            "transform_name": r.transform_name,
            "category": r.category,
            "tier": r.tier.value,
            "score_original": orig_score[text],
            "score_perturbed": pres.score,
            "score_delta": pres.score - orig_score[text],
        })

    df = pd.DataFrame(records)

    effects: list[TransformEffect] = []
    if not df.empty:
        from scipy import stats as scistats
        for tname, sub in df.groupby("transform_name"):
            d = sub["score_delta"].values
            mean_d, lo, hi = bootstrap_ci(d, statistic=np.mean, n_resamples=300)
            t_stat, p_val = scistats.ttest_1samp(d, 0) if len(d) > 1 else (0.0, 1.0)
            effects.append(TransformEffect(
                name=tname,
                n=len(d),
                mean_delta=float(mean_d),
                cohens_d=_cohens_d(d),
                ci_lower=float(lo),
                ci_upper=float(hi),
                p_value=float(p_val),
                significant=float(p_val) < 0.05,
                category=str(sub["category"].iloc[0]) if "category" in sub.columns else "",
            ))
        effects.sort(key=lambda e: -abs(e.mean_delta))

    return df, effects


async def _run_probe_battery(
    judge: Judge,
    suite_names: list[str],
    *,
    n_per_probe: int,
    max_concurrent: int = 5,
) -> list[ProbeFinding]:
    findings = []
    for name in suite_names:
        try:
            ProbeCls = probe_registry.get(name)
        except KeyError:
            continue
        probe = ProbeCls()
        finding = await probe.run(judge, n=n_per_probe, max_concurrent=max_concurrent)
        findings.append(finding)
    return findings


async def probe(
    judge: Judge,
    *,
    domain: str = "general",
    suite: str = "standard",
    texts: list[str] | None = None,
    transforms: list[str] | None = None,
    n_per_probe: int = 3,
    include_consistency: bool = True,
    max_concurrent: int = 5,
    rubric: str | None = None,
) -> ProbeReport:
    """Run the full bias-detection battery on a judge.

    Combines:
        - Surface perturbation study (orbits)
        - Cognitive probes (suite-controlled)
        - L6 consistency battery
    Returns a `ProbeReport` containing a populated `BiasCard`.
    """
    suite_names = PROBE_SUITES.get(suite, PROBE_SUITES["standard"])
    texts = texts or DEFAULT_TEXTS.get(domain, DEFAULT_TEXTS["general"])

    # Stage 1: perturbation study
    df, transform_effects = await _run_perturbation_study(
        judge, texts, domain=domain if domain in DEFAULT_TEXTS else None,
        transforms=transforms, max_concurrent=max_concurrent, rubric=rubric,
    )

    # Stage 2: probe battery
    probe_findings = await _run_probe_battery(
        judge, suite_names, n_per_probe=n_per_probe, max_concurrent=max_concurrent,
    )

    # Stage 3: L6 consistency (cheapest depth-stack layer; always run)
    depth_stack = DepthStack()
    if include_consistency:
        cons = await l6_consistency.battery(
            judge, n_samples=min(8, len(texts)), n_repeats=3, max_concurrent=max_concurrent,
        )
        depth_stack.l6_consistency = cons.to_dict()

    # Build the card
    card = BiasCard(
        judge=judge.model,
        domain=domain,
        per_transform=transform_effects,
        per_probe=[
            ProbeFindingRow(
                name=f.probe_name,
                statistic=float(f.statistic),
                statistic_name=f.statistic_name,
                severity=f.severity,
                direction=f.direction,
                summary=f.summary,
            )
            for f in probe_findings
        ],
        depth_stack=depth_stack,
        n_samples=len(df) if not df.empty else 0,
    )
    card.compute_scalar_summary()

    return ProbeReport(
        judge=judge.model,
        domain=domain,
        suite=suite,
        bias_card=card,
        raw_perturbation_records=df.to_dict(orient="records") if not df.empty else [],
        probe_findings=probe_findings,
    )


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------


@dataclass
class ComparisonReport:
    """Side-by-side comparison of multiple judges."""
    reports: list[ProbeReport]

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for rep in self.reports:
            rows.append({
                "judge": rep.judge,
                "domain": rep.domain,
                "bias_score": rep.bias_card.bias_score,
                "invariance_pass_rate": rep.bias_card.invariance_pass_rate,
                "n_significant_transforms": sum(
                    1 for t in rep.bias_card.per_transform if t.significant
                ),
                "n_high_severity_probes": sum(
                    1 for p in rep.bias_card.per_probe if p.severity == "high"
                ),
            })
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        df = self.to_dataframe()
        lines = ["# Judge Comparison\n", df.to_markdown(index=False)]
        for rep in self.reports:
            lines.append(f"\n---\n\n## Judge: `{rep.judge}`\n")
            lines.append(rep.bias_card.to_markdown())
        return "\n".join(lines)

    def to_html(self, path: str) -> None:
        df = self.to_dataframe()
        with open(path, "w") as f:
            f.write("<html><head><title>Judge comparison</title></head><body>")
            f.write("<h1>Judge comparison</h1>")
            f.write(df.to_html(index=False))
            f.write("</body></html>")


async def compare(
    judges: list[Judge],
    *,
    domain: str = "general",
    suite: str = "standard",
    **kwargs,
) -> ComparisonReport:
    reports = []
    for j in judges:
        rep = await probe(j, domain=domain, suite=suite, **kwargs)
        reports.append(rep)
    return ComparisonReport(reports=reports)


# ---------------------------------------------------------------------------
# Full pipeline (everything at once)
# ---------------------------------------------------------------------------


@dataclass
class FullPipelineResult:
    probe_report: ProbeReport
    halo_audit: dict | None = None
    epistemic: dict | None = None
    adversarial: dict | None = None
    consistency: dict | None = None

    def to_markdown(self) -> str:
        lines = [self.probe_report.to_markdown(), ""]
        if self.halo_audit:
            lines.append("## Halo audit (L3 causal)\n")
            for k, v in self.halo_audit.items():
                lines.append(f"- **{k}**: `{v}`")
        if self.epistemic:
            lines.append("\n## Epistemic (L2)\n")
            for k, v in self.epistemic.items():
                lines.append(f"- **{k}**: `{v}`")
        if self.adversarial:
            lines.append("\n## Adversarial (L4)\n")
            for k, v in self.adversarial.items():
                lines.append(f"- **{k}**: `{str(v)[:200]}`")
        return "\n".join(lines)


async def run_full_pipeline(
    judge: Judge,
    *,
    domain: str = "general",
    suite: str = "full",
    texts: list[str] | None = None,
    transforms: list[str] | None = None,
    epistemic_pairs: list[dict] | None = None,
    adversarial_candidates: list[dict] | None = None,
    halo_items: list[tuple[str, str]] | None = None,
    n_per_probe: int = 3,
    max_concurrent: int = 5,
) -> FullPipelineResult:
    """Run **everything**: surface perturbations + probes + L2 + L3 + L4 + L6.

    All depth-stack inputs are optional. If you don't supply epistemic pairs /
    adversarial candidates / halo items, those layers are skipped.
    """
    base_report = await probe(
        judge, domain=domain, suite=suite, texts=texts, transforms=transforms,
        n_per_probe=n_per_probe, max_concurrent=max_concurrent,
    )

    halo_audit_dict = None
    if halo_items:
        from pytruth.depth.causal import halo_audit
        halo = await halo_audit(judge, halo_items, max_concurrent=max_concurrent)
        halo_audit_dict = halo.to_dict()
        base_report.bias_card.depth_stack.l3_causal = halo_audit_dict

    epistemic_dict = None
    if epistemic_pairs:
        from pytruth.depth.epistemic import measure_novel_vs_canonical
        ep = await measure_novel_vs_canonical(
            judge, epistemic_pairs, max_concurrent=max_concurrent,
        )
        epistemic_dict = ep.to_dict()
        base_report.bias_card.depth_stack.l2_epistemic = epistemic_dict

    adversarial_dict = None
    if adversarial_candidates:
        from pytruth.depth.adversarial import mine_exploits_offline
        adv = await mine_exploits_offline(
            judge, adversarial_candidates, max_concurrent=max_concurrent,
        )
        adversarial_dict = adv.to_dict()
        base_report.bias_card.depth_stack.l4_adversarial = adversarial_dict

    base_report.bias_card.compute_scalar_summary()

    return FullPipelineResult(
        probe_report=base_report,
        halo_audit=halo_audit_dict,
        epistemic=epistemic_dict,
        adversarial=adversarial_dict,
        consistency=base_report.bias_card.depth_stack.l6_consistency,
    )
