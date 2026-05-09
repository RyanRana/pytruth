"""Tests for the deterministic perturbation engine."""

import pytest
from src.perturbations.deterministic import (
    registry,
    apply_all_perturbations,
    expand_contractions,
    contract_expansions,
    americanize_spelling,
    britishize_spelling,
    numerals_to_words,
    words_to_numerals,
    bullets_to_numbers,
    numbers_to_bullets,
    add_blank_lines,
    remove_blank_lines,
    emdash_to_parens,
    remove_markdown_formatting,
    remove_markdown_headers,
)


class TestContractions:
    def test_expand_contractions(self):
        results = expand_contractions("I don't think it's right.")
        assert len(results) == 1
        r = results[0]
        assert r.changed
        assert "do not" in r.perturbed
        assert "it is" in r.perturbed
        assert r.perturbation_type == "contractions_expand"

    def test_expand_no_contractions(self):
        results = expand_contractions("I do not think it is right.")
        r = results[0]
        assert not r.changed

    def test_contract_expansions(self):
        results = contract_expansions("I do not think it is right.")
        r = results[0]
        assert r.changed
        assert "don't" in r.perturbed
        assert "it's" in r.perturbed

    def test_case_preservation(self):
        results = expand_contractions("Don't do that.")
        r = results[0]
        assert r.perturbed.startswith("Do not")


class TestSpellingVariants:
    def test_americanize(self):
        results = americanize_spelling("The colour of the centre is grey.")
        r = results[0]
        assert r.changed
        assert "color" in r.perturbed
        assert "center" in r.perturbed
        assert "gray" in r.perturbed

    def test_britishize(self):
        results = britishize_spelling("The color of the center is gray.")
        r = results[0]
        assert r.changed
        assert "colour" in r.perturbed
        assert "centre" in r.perturbed
        assert "grey" in r.perturbed

    def test_no_change_when_already_target(self):
        results = americanize_spelling("The color is gray.")
        r = results[0]
        assert not r.changed


class TestNumeralForms:
    def test_to_words(self):
        results = numerals_to_words("There are 7 days in a week.")
        r = results[0]
        assert r.changed
        assert "seven" in r.perturbed

    def test_to_numerals(self):
        results = words_to_numerals("There are seven days in a week.")
        r = results[0]
        assert r.changed
        assert "7" in r.perturbed

    def test_roundtrip(self):
        text = "I have 3 cats and 5 dogs."
        r1 = numerals_to_words(text)[0]
        r2 = words_to_numerals(r1.perturbed)[0]
        assert r2.perturbed == text


class TestFormatting:
    def test_bullets_to_numbers(self):
        text = "- item one\n- item two\n- item three"
        results = bullets_to_numbers(text)
        r = results[0]
        assert r.changed
        assert "1. item one" in r.perturbed
        assert "2. item two" in r.perturbed

    def test_numbers_to_bullets(self):
        text = "1. item one\n2. item two\n3. item three"
        results = numbers_to_bullets(text)
        r = results[0]
        assert r.changed
        assert "- item one" in r.perturbed


class TestWhitespace:
    def test_add_blank_lines(self):
        text = "line one\nline two\nline three"
        results = add_blank_lines(text)
        r = results[0]
        assert r.changed
        assert "\n\n" in r.perturbed

    def test_remove_blank_lines(self):
        text = "line one\n\n\nline two\n\nline three"
        results = remove_blank_lines(text)
        r = results[0]
        assert r.changed
        assert "\n\n" not in r.perturbed


class TestPunctuation:
    def test_emdash_to_parens(self):
        text = "The result — which was surprising — changed everything."
        results = emdash_to_parens(text)
        r = results[0]
        assert r.changed
        assert "(" in r.perturbed
        assert ")" in r.perturbed


class TestMarkdown:
    def test_remove_formatting(self):
        text = "This is **bold** and *italic* and `code`."
        results = remove_markdown_formatting(text)
        r = results[0]
        assert r.changed
        assert "**" not in r.perturbed
        assert "*" not in r.perturbed or r.perturbed.count("*") == 0
        assert "`" not in r.perturbed

    def test_remove_headers(self):
        text = "## Section Title\nSome content.\n### Subsection\nMore content."
        results = remove_markdown_headers(text)
        r = results[0]
        assert r.changed
        assert "##" not in r.perturbed
        assert "Section Title" in r.perturbed


class TestRegistry:
    def test_all_types_registered(self):
        types = registry.available_types
        assert len(types) >= 15  # We registered 20+ types

    def test_apply_all(self):
        text = "I don't think the colour is right. There are 7 options."
        results = apply_all_perturbations(text)
        assert len(results) > 0
        # At least contractions, spelling, and numerals should produce changes
        changed = [r for r in results if r.changed]
        assert len(changed) >= 3

    def test_apply_specific_types(self):
        text = "I don't like this."
        results = apply_all_perturbations(text, types=["contractions_expand"])
        assert len(results) == 1
        assert results[0].changed

    def test_perturbation_result_fields(self):
        text = "Don't worry about it."
        results = expand_contractions(text)
        r = results[0]
        assert r.original == text
        assert r.perturbed != text
        assert r.perturbation_type == "contractions_expand"
        assert r.category == "contractions"
        assert r.changed is True
