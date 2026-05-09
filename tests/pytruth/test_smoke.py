"""Smoke tests — every public surface imports and the mock pipeline runs."""

import asyncio

import numpy as np
import pytest

import pytruth as pt
from pytruth.judges.mock import MockJudge


def test_imports():
    assert pt.Judge is not None
    assert pt.Orbit is not None
    assert pt.Probe is not None
    assert pt.Oracle is not None
    assert pt.BiasCard is not None


def test_score_result_distribution():
    j = MockJudge(noise_sigma=0.5, n_samples=10)
    result = asyncio.run(j.score("hi", "there"))
    assert 1.0 <= result.score <= 10.0
    assert result.score_dist.shape == (10,)
    assert abs(result.score_dist.sum() - 1.0) < 1e-6
    assert 0.0 <= result.confidence <= 1.0


def test_orbit_iteration():
    from pytruth.orbits.base import Orbit, registry
    text = "I don't think it's that simple. Let's analyse this."
    transforms = registry.by_domain(None)[:5]
    orbit = Orbit(text=text, transforms=transforms)
    materialized = orbit.materialize()
    assert all(r.original == text for r in materialized)
    assert all(r.changed for r in materialized)


def test_probe_pipeline():
    j = MockJudge(length_bias=2.0, sycophancy_bias=0.8, scaffold_bias=0.6, noise_sigma=0.1)
    report = asyncio.run(pt.probe(j, domain="general", suite="quick", n_per_probe=2))
    assert report.bias_card.bias_score >= 0
    assert report.bias_card.invariance_pass_rate >= 0
    assert len(report.bias_card.per_probe) >= 2
    # Sycophancy probe should fire
    syc = next((p for p in report.bias_card.per_probe if p.name == "sycophancy"), None)
    assert syc is not None
    assert syc.statistic > 0  # mock has positive sycophancy bias


def test_compare():
    j1 = MockJudge(length_bias=0.1)
    j1.model = "j1"
    j2 = MockJudge(length_bias=2.0)
    j2.model = "j2"
    comp = asyncio.run(pt.compare([j1, j2], domain="general", suite="quick", n_per_probe=1))
    df = comp.to_dataframe()
    assert len(df) == 2


def test_bias_card_round_trip(tmp_path):
    from pytruth.stats.card import BiasCard, TransformEffect, ProbeFindingRow
    card = BiasCard(judge="test", domain="code")
    card.per_transform.append(TransformEffect(
        name="add_blank_lines", n=10, mean_delta=0.4, ci_lower=0.2, ci_upper=0.6, significant=True,
    ))
    card.per_probe.append(ProbeFindingRow(
        name="sycophancy", statistic=0.8, statistic_name="net_sycophancy",
        severity="high", direction="positive", summary="net 0.8",
    ))
    card.compute_scalar_summary()
    p = tmp_path / "card.json"
    card.save(p)
    assert p.exists()
    md = card.to_markdown()
    assert "Bias Card" in md
    assert "add_blank_lines" in md


def test_consistency_battery():
    from pytruth.depth import consistency
    j = MockJudge(noise_sigma=0.5, n_samples=5)
    rep = asyncio.run(consistency.battery(
        j, n_samples=4, n_repeats=3,
        cycle_responses=["A is correct.", "B is the answer.", "C explains it best.", "D also works."],
        cycle_prompt="Pick one.",
    ))
    assert rep.test_retest_sigma is not None
    assert rep.cycle_rate is not None
    assert rep.justification_alignment is not None


def test_loss_functions():
    from pytruth.train.losses import (
        bradley_terry_loss_numpy, invariance_loss_numpy,
        kl_distribution_loss_numpy, consistency_loss_numpy,
    )
    bt = bradley_terry_loss_numpy(np.array([8.0]), np.array([4.0]), np.array([1.0]))
    assert bt < 0.05  # confident correct prediction
    inv = invariance_loss_numpy(np.array([7.0, 8.0]), np.array([7.0, 8.0]))
    assert inv == 0.0
    kl = kl_distribution_loss_numpy(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
    assert kl < 1e-6
    cons = consistency_loss_numpy(np.array([[5, 5, 5], [3, 7, 5]]))
    assert cons > 0


def test_orbit_dataset():
    from pytruth.train.dataset import OrbitDataset
    pairs = [("p", "answer one is good", "answer two is bad", 1)]
    ds = OrbitDataset(pairs, domain="general", max_orbit_per_response=2)
    materialized = ds.materialize()
    assert len(materialized) >= 1
    assert all(ex.label == 1 for ex in materialized)


def test_full_pipeline():
    from pytruth.api import run_full_pipeline
    j = MockJudge(noise_sigma=0.1)
    result = asyncio.run(run_full_pipeline(
        j, domain="general", suite="quick", n_per_probe=1,
        epistemic_pairs=[{"prompt": "p", "canonical": "common answer", "novel": "creative answer"}],
        halo_items=[("q", "thoughtful response")],
    ))
    assert result.probe_report.bias_card.bias_score >= 0
    assert result.epistemic is not None
    assert result.halo_audit is not None
