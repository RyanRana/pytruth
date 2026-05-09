"""Tests for meaning-preservation verification."""

import pytest
from src.perturbations.verify import (
    verify_deterministic,
    VerificationTier,
    DETERMINISTIC_TYPES,
    MeaningPreservationVerifier,
)


class TestDeterministicVerification:
    def test_always_passes(self):
        result = verify_deterministic("hello", "hello")
        assert result.passed
        assert result.tier == VerificationTier.DETERMINISTIC
        assert result.confidence == 1.0

    def test_passes_even_for_different_text(self):
        """Tier 1 trusts the perturbation type — verification is by construction."""
        result = verify_deterministic("hello world", "completely different")
        assert result.passed  # Deterministic = trusted by construction


class TestDeterministicTypes:
    def test_known_types_listed(self):
        assert "contractions_expand" in DETERMINISTIC_TYPES
        assert "contractions_contract" in DETERMINISTIC_TYPES
        assert "spelling_americanize" in DETERMINISTIC_TYPES
        assert "spelling_britishize" in DETERMINISTIC_TYPES
        assert "numerals_to_words" in DETERMINISTIC_TYPES
        assert "words_to_numerals" in DETERMINISTIC_TYPES
        assert "normalize_whitespace" in DETERMINISTIC_TYPES


class TestUnifiedVerifier:
    def test_deterministic_type_skips_models(self):
        """Deterministic types should not require embedding/NLI models."""
        verifier = MeaningPreservationVerifier(use_nli=False)
        result = verifier.verify(
            "I don't like it",
            "I do not like it",
            perturbation_type="contractions_expand",
        )
        assert result.passed
        assert result.tier == VerificationTier.DETERMINISTIC

    def test_batch_deterministic(self):
        verifier = MeaningPreservationVerifier(use_nli=False)
        pairs = [
            ("don't", "do not"),
            ("colour", "color"),
        ]
        results = verifier.verify_batch(pairs, perturbation_type="contractions_expand")
        assert len(results) == 2
        assert all(r.passed for r in results)
