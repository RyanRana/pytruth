"""pytruth — measure and remove surface bias in LLM judges.

The top-level API exposes the most common entry points:

    import pytruth as pt

    # Score a response with any judge
    judge  = pt.Judge.from_openai("gpt-4o")
    result = await judge.score(prompt, response)

    # Probe a judge for bias
    report = await pt.probe(judge, domain="code", suite="standard")
    print(report.bias_card())

    # Compare judges
    comparison = await pt.compare([j1, j2, j3], domain="code")

    # Train a debiased judge (requires `pytruth[train]`)
    trainer = pt.JudgeTrainer(base="meta-llama/Llama-3.1-8B-Instruct", domain="code")
    trainer.fit(dataset)

    # Serve a judge as an HTTP API (requires `pytruth[serve]`)
    pt.serve(judge, port=8000)
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("pytruth")
except _metadata.PackageNotFoundError:
    __version__ = "0.1.0"

from pytruth.judges.base import Judge, ScoreResult
from pytruth.judges.ensemble import EnsembleJudge
from pytruth.orbits.base import Orbit, Transform, VerificationTier
from pytruth.probes.base import Probe, ProbeCase, ProbeFinding
from pytruth.oracles.base import Oracle, EquivalenceResult, QualityResult
from pytruth.stats.card import BiasCard
from pytruth.api import probe, compare

# Submodule re-exports for namespaced access (pt.depth.adversarial.train_exploits, etc.)
from pytruth import depth, interp, orbits, oracles, probes, stats, train, judges

__all__ = [
    "__version__",
    "Judge",
    "ScoreResult",
    "EnsembleJudge",
    "Orbit",
    "Transform",
    "VerificationTier",
    "Probe",
    "ProbeCase",
    "ProbeFinding",
    "Oracle",
    "EquivalenceResult",
    "QualityResult",
    "BiasCard",
    "probe",
    "compare",
    "depth",
    "interp",
    "orbits",
    "oracles",
    "probes",
    "stats",
    "train",
    "judges",
]


def serve(judge, host: str = "127.0.0.1", port: int = 8000, **kwargs):
    """Serve a judge as a FastAPI HTTP service.

    Convenience wrapper around `pytruth.serve.app.serve_judge`. Requires
    the optional `serve` extras (`pip install pytruth[serve]`).
    """
    from pytruth.serve.app import serve_judge
    return serve_judge(judge, host=host, port=port, **kwargs)


def JudgeTrainer(*args, **kwargs):
    """Lazily-imported alias for `pytruth.train.trainer.JudgeTrainer`."""
    from pytruth.train.trainer import JudgeTrainer as _Trainer
    return _Trainer(*args, **kwargs)


def OrbitDataset(*args, **kwargs):
    """Lazily-imported alias for `pytruth.train.dataset.OrbitDataset`."""
    from pytruth.train.dataset import OrbitDataset as _Dataset
    return _Dataset(*args, **kwargs)
