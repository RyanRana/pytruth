"""HuggingFace Hub utilities for releasing trained judges."""

from __future__ import annotations

import json
from pathlib import Path


def write_pytruth_card(
    output_dir: str | Path,
    base: str,
    domain: str,
    bias_card: dict,
    metrics: dict | None = None,
) -> None:
    """Write `pytruth.json` and `README.md` model card to the output dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "base": base,
        "domain": domain,
        "bias_card": bias_card,
        "metrics": metrics or {},
    }
    (output_dir / "pytruth.json").write_text(json.dumps(cfg, indent=2))
    (output_dir / "README.md").write_text(
        f"# pytruth judge — {domain}\n\n"
        f"Base: `{base}`\n\n"
        f"Bias score: `{bias_card.get('scalar_summary', {}).get('bias_score', 'n/a')}`\n\n"
        "See `pytruth.json` for the full Bias Card."
    )
