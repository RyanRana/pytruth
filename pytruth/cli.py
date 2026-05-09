"""pytruth CLI — `pytruth probe|compare|serve|train|certify`."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

try:
    import typer
except ImportError:  # graceful CLI failure
    print("pytruth CLI requires `typer`. Install with `pip install pytruth`.", file=sys.stderr)
    raise

from rich.console import Console
from rich.table import Table

app = typer.Typer(help="pytruth — measure & remove LLM judge bias")
console = Console()


def _build_judge(judge_id: str):
    """Resolve a judge spec like 'mock', 'openai:gpt-4o', 'anthropic:claude-...', 'hf:base'."""
    if judge_id == "mock":
        from pytruth.judges.mock import MockJudge
        return MockJudge()
    if ":" in judge_id:
        kind, name = judge_id.split(":", 1)
        if kind == "openai":
            from pytruth.judges.openai import OpenAIJudge
            return OpenAIJudge(model=name)
        if kind == "anthropic":
            from pytruth.judges.anthropic import AnthropicJudge
            return AnthropicJudge(model=name)
        if kind == "hf":
            from pytruth.judges.hf import HFJudge
            return HFJudge(base=name)
        if kind == "pretrained":
            from pytruth.judges.hf import HFJudge
            return HFJudge.from_pretrained(name)
    raise typer.BadParameter(
        f"Unknown judge spec: {judge_id!r}. "
        "Use one of: 'mock', 'openai:<model>', 'anthropic:<model>', 'hf:<base>', 'pretrained:<id>'."
    )


@app.command()
def probe(
    judge_id: str = typer.Argument(..., help="Judge spec, e.g. 'mock' or 'openai:gpt-4o'"),
    domain: str = typer.Option("general", help="Domain (general, math, code, ...)"),
    suite: str = typer.Option("standard", help="quick | standard | full"),
    n_per_probe: int = typer.Option(3, help="Cases per probe"),
    output: str | None = typer.Option(None, help="Path to write the bias card"),
    fmt: str = typer.Option("md", help="Output format: md | json"),
):
    """Run the full bias detection battery on a judge."""
    from pytruth.api import probe as run_probe
    judge = _build_judge(judge_id)
    report = asyncio.run(run_probe(judge, domain=domain, suite=suite, n_per_probe=n_per_probe))

    if fmt == "json":
        text = report.bias_card.to_json()
    else:
        text = report.bias_card.to_markdown()

    if output:
        Path(output).write_text(text)
        console.print(f"[green]wrote[/green] {output}")
    else:
        console.print(text)


@app.command()
def compare(
    judge_ids: list[str] = typer.Argument(..., help="Two or more judge specs"),
    domain: str = typer.Option("general"),
    suite: str = typer.Option("standard"),
    output: str | None = typer.Option(None, help="Path to write HTML comparison"),
):
    """Compare multiple judges side-by-side."""
    from pytruth.api import compare as run_compare
    judges = [_build_judge(j) for j in judge_ids]
    comp = asyncio.run(run_compare(judges, domain=domain, suite=suite))

    df = comp.to_dataframe()
    table = Table(title="Judge comparison")
    for col in df.columns:
        table.add_column(col)
    for _, row in df.iterrows():
        table.add_row(*[str(round(v, 3)) if isinstance(v, float) else str(v) for v in row])
    console.print(table)

    if output:
        comp.to_html(output)
        console.print(f"[green]wrote[/green] {output}")


@app.command()
def serve(
    judge_id: str = typer.Argument(..., help="Judge spec to mount"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
):
    """Serve a judge over HTTP with the minimal pytruth frontend."""
    from pytruth.serve.app import serve_judge
    judge = _build_judge(judge_id)
    serve_judge(judge, host=host, port=port)


@app.command()
def train(
    base: str = typer.Option("meta-llama/Llama-3.1-8B-Instruct"),
    domain: str = typer.Option("general"),
    data: str = typer.Option(..., help="Path to JSONL preference pairs"),
    output: str = typer.Option("./judge-out"),
    epochs: int = typer.Option(3),
):
    """Train a debiased judge (requires pytruth[train] and a GPU)."""
    from pytruth.train.dataset import OrbitDataset
    from pytruth.train.trainer import JudgeTrainer
    dataset = OrbitDataset.from_jsonl(data, domain=domain)
    trainer = JudgeTrainer(base=base, domain=domain, output_dir=output, epochs=epochs)
    trainer.fit(dataset)
    console.print(f"[green]Done.[/green] Output: {output}")


@app.command()
def certify(
    base: str = typer.Argument(..., help="Base judge spec"),
    debiased: str = typer.Argument(..., help="Debiased judge spec"),
    feature: str = typer.Option("length", help="Feature to certify"),
):
    """Run the deflection check between base and debiased judges."""
    from pytruth.interp.deflection import deflection_check
    base_j = _build_judge(base)
    deb_j  = _build_judge(debiased)
    # Deflection requires labeled hidden states; this is a stub that confirms
    # the API surface. Real certification requires user-supplied labels.
    console.print(
        f"[yellow]Stub:[/yellow] certify({base}, {debiased}, feature={feature}). "
        "Provide labeled (text, target) pairs via the Python API for real certification."
    )


if __name__ == "__main__":
    app()
