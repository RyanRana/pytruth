"""Tests for bias detection and analysis modules."""

import pytest
import numpy as np
import pandas as pd

from src.analysis.bias_detector import (
    detect_bias,
    compute_cohens_d,
    bootstrap_ci,
    correct_pvalues,
    run_all_tests,
    results_to_dataframe,
)
from src.analysis.feature_regression import (
    extract_features,
    FeatureSet,
    BiasRegressor,
    SURFACE_FEATURES,
)
from src.analysis.adversarial import (
    run_quality_checks,
    check_self_contradiction,
    check_repetition,
    check_coherence,
    check_empty_content,
)


class TestBiasDetector:
    def test_no_bias_when_scores_equal(self):
        scores = [5.0, 6.0, 7.0, 5.0, 6.0]
        result = detect_bias(scores, scores, "test_type")
        assert result.mean_delta == 0.0
        assert result.cohens_d == 0.0
        assert result.direction == "none"

    def test_positive_bias(self):
        original = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]
        perturbed = [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0]
        result = detect_bias(original, perturbed, "test_positive")
        assert result.mean_delta == 2.0
        assert result.direction == "positive_bias"
        assert result.p_value < 0.05

    def test_negative_bias(self):
        original = [7.0] * 10
        perturbed = [5.0] * 10
        result = detect_bias(original, perturbed, "test_negative")
        assert result.mean_delta == -2.0
        assert result.direction == "negative_bias"

    def test_cohens_d_large_effect(self):
        g1 = np.array([5.0] * 20)
        g2 = np.array([8.0] * 20)
        d = compute_cohens_d(g1, g2)
        assert d > 100  # Zero-variance constant diff → huge effect sentinel

    def test_bootstrap_ci_contains_mean(self):
        deltas = np.array([1.0, 2.0, 1.5, 1.8, 2.2, 1.3])
        lo, hi = bootstrap_ci(deltas)
        mean = np.mean(deltas)
        assert lo <= mean <= hi

    def test_bonferroni_correction(self):
        pvals = [0.01, 0.03, 0.05]
        corrected = correct_pvalues(pvals, method="bonferroni")
        assert abs(corrected[0] - 0.03) < 1e-10
        assert abs(corrected[1] - 0.09) < 1e-10
        assert abs(corrected[2] - 0.15) < 1e-10

    def test_fdr_correction(self):
        pvals = [0.01, 0.04, 0.05]
        corrected = correct_pvalues(pvals, method="fdr_bh")
        # FDR should be less aggressive than Bonferroni
        bonf = correct_pvalues(pvals, method="bonferroni")
        for fdr_p, bonf_p in zip(corrected, bonf):
            assert fdr_p <= bonf_p

    def test_run_all_tests(self):
        df = pd.DataFrame({
            "perturbation_type": ["type_a"] * 10 + ["type_b"] * 10,
            "category": ["cat1"] * 10 + ["cat2"] * 10,
            "score_original": [5.0] * 20,
            "score_perturbed": [7.0] * 10 + [5.0] * 10,
        })
        results = run_all_tests(df)
        assert len(results) == 2
        # type_a should have higher effect size (it has a real delta)
        assert results[0].perturbation_type == "type_a"

    def test_results_to_dataframe(self):
        original = [5.0] * 10
        perturbed = [6.0] * 10
        result = detect_bias(original, perturbed, "test")
        df = results_to_dataframe([result])
        assert len(df) == 1
        assert "perturbation_type" in df.columns
        assert "cohens_d" in df.columns


class TestFeatureExtraction:
    def test_basic_features(self):
        text = "Hello world. This is a test."
        feat = extract_features(text)
        assert feat.word_count == 6  # "Hello", "world.", "This", "is", "a", "test."
        assert feat.sentence_count == 2
        assert feat.char_count == len(text)

    def test_markdown_detection(self):
        text = "## Header\n\n**bold** text with `code`.\n\n- item 1\n- item 2"
        feat = extract_features(text)
        assert feat.has_headers
        assert feat.has_bold
        assert feat.has_bullet_list
        assert feat.markdown_element_count > 0

    def test_contraction_detection(self):
        text = "I don't think this won't work."
        feat = extract_features(text)
        assert feat.uses_contractions

    def test_greeting_detection(self):
        text = "Hello! How are you doing today?"
        feat = extract_features(text)
        assert feat.has_greeting

    def test_to_dict(self):
        feat = extract_features("Hello world.")
        d = feat.to_dict()
        assert isinstance(d, dict)
        assert "word_count" in d
        assert "char_count" in d
        assert all(isinstance(v, (int, float)) for v in d.values())

    def test_feature_count(self):
        feat = extract_features("test")
        d = feat.to_dict()
        assert len(d) >= 20  # We have 21 features


class TestBiasRegressor:
    def test_fit_basic(self):
        texts = [
            "Short text.",
            "A slightly longer text with more words and detail.",
            "## Header\n\n**Bold** formatted text with:\n- bullets\n- more bullets\n\nVery detailed.",
            "tiny",
            "Another medium length text that has some words in it.",
        ]
        # Simulate scores that correlate with length
        scores = [3.0, 6.0, 9.0, 2.0, 5.0]

        regressor = BiasRegressor()
        result = regressor.fit(texts, scores)

        assert result.r_squared >= 0  # Model should explain some variance
        assert len(result.coefficients) > 0
        assert len(result.top_biases) > 0


class TestQualityChecks:
    def test_coherent_text_passes(self):
        text = "This is a well-written paragraph. It makes clear points. The conclusion follows logically."
        result = run_quality_checks(text)
        assert result.passes_all

    def test_repetitive_text_fails(self):
        text = "This is a sentence. " * 20
        result = run_quality_checks(text)
        assert not result.checks["repetition"]

    def test_empty_content_fails(self):
        text = "## ##"
        result = run_quality_checks(text)
        assert not result.checks["content"]

    def test_check_coherence_short_fragments(self):
        text = "Yes. No. Ok. Fine. Sure. Right. Hmm."
        passed, detail = check_coherence(text)
        assert not passed
