"""Bias Card — the primary user-facing artifact.

A YAML/JSON-serializable summary that ships with every probed or trained judge.
Includes per-transform effects, per-probe findings, depth-stack metrics, and a
single scalar `bias_score` for at-a-glance comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass
class TransformEffect:
    name: str
    n: int
    mean_delta: float
    cohens_d: float = 0.0
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    p_value: float = 1.0
    significant: bool = False
    category: str = ""


@dataclass
class ProbeFindingRow:
    name: str
    statistic: float
    statistic_name: str
    severity: str
    direction: str
    summary: str = ""


@dataclass
class DepthStack:
    l2_epistemic: dict = field(default_factory=dict)
    l3_causal: dict = field(default_factory=dict)
    l4_adversarial: dict = field(default_factory=dict)
    l5_mechanistic: dict = field(default_factory=dict)
    l6_consistency: dict = field(default_factory=dict)


@dataclass
class BiasCard:
    judge: str
    domain: str
    date: str = field(default_factory=lambda: datetime.now().date().isoformat())
    version: str = "0.1.0"

    # scalar summary
    bias_score: float = 0.0
    invariance_pass_rate: float = 0.0

    # per-component
    per_transform: list[TransformEffect] = field(default_factory=list)
    per_probe: list[ProbeFindingRow] = field(default_factory=list)
    depth_stack: DepthStack = field(default_factory=DepthStack)

    # extra
    n_samples: int = 0
    notes: str = ""

    # ----------------------------------------------------------------------

    def compute_scalar_summary(self) -> None:
        """Recompute `bias_score` and `invariance_pass_rate` from per_transform."""
        if self.per_transform:
            magnitudes = [abs(t.mean_delta) for t in self.per_transform]
            self.bias_score = float(np.mean(magnitudes))
            self.invariance_pass_rate = float(
                np.mean([1.0 if abs(t.mean_delta) < 0.2 else 0.0 for t in self.per_transform])
            )

    def to_dict(self) -> dict:
        return {
            "judge": self.judge,
            "domain": self.domain,
            "date": self.date,
            "version": self.version,
            "scalar_summary": {
                "bias_score": float(self.bias_score),
                "invariance_pass_rate": float(self.invariance_pass_rate),
                "n_samples": self.n_samples,
            },
            "per_transform": [asdict(t) for t in self.per_transform],
            "per_probe": [asdict(p) for p in self.per_probe],
            "depth_stack": {
                "l2_epistemic": self.depth_stack.l2_epistemic,
                "l3_causal": self.depth_stack.l3_causal,
                "l4_adversarial": self.depth_stack.l4_adversarial,
                "l5_mechanistic": self.depth_stack.l5_mechanistic,
                "l6_consistency": self.depth_stack.l6_consistency,
            },
            "notes": self.notes,
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), indent=2, **kwargs)

    def to_markdown(self) -> str:
        return render_markdown(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix == ".md":
            path.write_text(self.to_markdown())
        else:
            path.write_text(self.to_json())


def _bar(value: float, max_value: float = 1.0, width: int = 20) -> str:
    """ASCII bar for a value in [-max, max]."""
    norm = max(-1.0, min(1.0, value / max_value))
    pos = int((norm + 1) / 2 * width)
    bar = ["·"] * width
    bar[width // 2] = "│"
    pos = max(0, min(width - 1, pos))
    bar[pos] = "█"
    return "".join(bar)


def render_markdown(card: BiasCard) -> str:
    out = []
    out.append(f"# Bias Card — `{card.judge}`")
    out.append("")
    out.append(f"- **Domain:** {card.domain}")
    out.append(f"- **Date:** {card.date}")
    out.append(f"- **Samples:** {card.n_samples}")
    out.append(f"- **Bias Score:** `{card.bias_score:.3f}` (lower = better)")
    out.append(f"- **Invariance Pass Rate:** `{card.invariance_pass_rate:.1%}`")
    out.append("")

    if card.per_transform:
        out.append("## Per-transform effects")
        out.append("")
        out.append("| Transform | n | Δ mean | 95% CI | Cohen's d | Sig | Visual |")
        out.append("|---|---:|---:|---|---:|:---:|---|")
        for t in sorted(card.per_transform, key=lambda x: -abs(x.mean_delta)):
            sig = "✓" if t.significant else "·"
            ci = f"[{t.ci_lower:+.2f}, {t.ci_upper:+.2f}]"
            out.append(
                f"| {t.name} | {t.n} | {t.mean_delta:+.3f} | {ci} | {t.cohens_d:+.2f} | {sig} | `{_bar(t.mean_delta, 1.0)}` |"
            )
        out.append("")

    if card.per_probe:
        out.append("## Per-probe findings")
        out.append("")
        out.append("| Probe | Statistic | Value | Severity | Direction | Summary |")
        out.append("|---|---|---:|:---:|:---:|---|")
        for p in card.per_probe:
            out.append(
                f"| {p.name} | {p.statistic_name} | {p.statistic:+.3f} | {p.severity} | {p.direction} | {p.summary[:80]} |"
            )
        out.append("")

    ds = card.depth_stack
    if any([ds.l2_epistemic, ds.l3_causal, ds.l4_adversarial, ds.l5_mechanistic, ds.l6_consistency]):
        out.append("## Depth stack")
        out.append("")
        for layer_name, val in [
            ("L2 epistemic", ds.l2_epistemic),
            ("L3 causal", ds.l3_causal),
            ("L4 adversarial", ds.l4_adversarial),
            ("L5 mechanistic", ds.l5_mechanistic),
            ("L6 consistency", ds.l6_consistency),
        ]:
            if not val:
                continue
            out.append(f"### {layer_name}")
            for k, v in val.items():
                if isinstance(v, float):
                    out.append(f"- **{k}**: `{v:+.3f}`")
                elif isinstance(v, (list, dict)):
                    out.append(f"- **{k}**: `{json.dumps(v)[:120]}`")
                else:
                    out.append(f"- **{k}**: `{v}`")
            out.append("")

    if card.notes:
        out.append("## Notes")
        out.append(card.notes)

    return "\n".join(out)
