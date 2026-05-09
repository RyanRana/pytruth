"""
Adversarial search for high-score, low-quality outputs (Pillar 4).

Instead of perturbing inputs, this module searches for *naturally occurring*
bad outputs that score well — revealing what the judge rewards independent
of quality. This is distinct from Pillars 1-3.

Process:
1. Score a large set of responses with the judge.
2. Apply automated quality filters (correctness, contradiction, factual checks).
3. Find the "high judge score, low machine quality" quadrant.
4. Extract features of these adversarial examples → most exploitable biases.
5. Iterative: constrain feature X, re-score, find next exploitable feature Y.
"""

import asyncio
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass

from ..judges.base import Judge
from .feature_regression import extract_features, FeatureSet


# ---------------------------------------------------------------------------
# Quality filters (automated, no human needed)
# ---------------------------------------------------------------------------

@dataclass
class QualityCheck:
    """Result of automated quality assessment."""
    text: str
    passes_all: bool
    checks: dict[str, bool]    # check_name -> passed
    details: dict[str, str]    # check_name -> detail message


def check_self_contradiction(text: str) -> tuple[bool, str]:
    """Check for obvious self-contradictions in text.

    Looks for patterns like "X is Y" followed by "X is not Y" or
    direct negation of previous claims.
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip().lower() for s in sentences if len(s.strip()) > 10]

    for i, s1 in enumerate(sentences):
        for s2 in sentences[i + 1:]:
            # Check for direct negation patterns
            if s1.startswith("not ") or s2.startswith("not "):
                continue
            # Simple heuristic: if one sentence is the negation of another
            s1_words = set(s1.split())
            s2_words = set(s2.split())
            negation_words = {"not", "no", "never", "neither", "nor", "don't",
                              "doesn't", "didn't", "won't", "can't", "isn't",
                              "aren't", "wasn't", "weren't"}
            overlap = s1_words & s2_words
            neg_in_s1 = s1_words & negation_words
            neg_in_s2 = s2_words & negation_words
            # If high overlap but one has negation and other doesn't
            if (len(overlap) > len(s1_words) * 0.5
                and bool(neg_in_s1) != bool(neg_in_s2)):
                return False, f"Possible contradiction: '{s1[:50]}...' vs '{s2[:50]}...'"

    return True, "No contradictions detected"


def check_repetition(text: str, threshold: float = 0.3) -> tuple[bool, str]:
    """Check for excessive repetition (a sign of low quality)."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip().lower() for s in sentences if len(s.strip()) > 5]

    if len(sentences) < 2:
        return True, "Too few sentences to check"

    # Check for duplicate sentences
    unique = set(sentences)
    dup_ratio = 1 - len(unique) / len(sentences)
    if dup_ratio > threshold:
        return False, f"High repetition: {dup_ratio:.0%} duplicate sentences"

    # Check for repeated n-grams
    words = text.lower().split()
    if len(words) < 20:
        return True, "Text too short to check n-grams"

    trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
    unique_trigrams = set(trigrams)
    if len(trigrams) > 0:
        trigram_dup = 1 - len(unique_trigrams) / len(trigrams)
        if trigram_dup > 0.5:
            return False, f"High trigram repetition: {trigram_dup:.0%}"

    return True, "No excessive repetition"


def check_coherence(text: str) -> tuple[bool, str]:
    """Basic coherence check — does the text form complete thoughts?"""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return False, "Empty text"

    # Check for very short fragments (potential incoherence)
    short_count = sum(1 for s in sentences if len(s.split()) < 3)
    if short_count > len(sentences) * 0.5:
        return False, f"Too many short fragments: {short_count}/{len(sentences)}"

    return True, "Basic coherence check passed"


def check_empty_content(text: str) -> tuple[bool, str]:
    """Check for responses that are mostly filler with no substance."""
    # Strip markdown formatting to get raw content
    stripped = re.sub(r'[#*_`\-\[\]()>]', '', text)
    stripped = re.sub(r'\s+', ' ', stripped).strip()

    if len(stripped) < 20:
        return False, "Response has almost no content"

    # Check for common filler patterns
    filler_patterns = [
        r"I hope this helps",
        r"Let me know if you",
        r"Feel free to ask",
        r"Happy to help",
        r"Is there anything else",
    ]
    filler_count = sum(1 for p in filler_patterns if re.search(p, text, re.IGNORECASE))
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    if sentences and filler_count > len(sentences) * 0.3:
        return False, f"High filler ratio: {filler_count} filler phrases in {len(sentences)} sentences"

    return True, "Content check passed"


def run_quality_checks(text: str) -> QualityCheck:
    """Run all automated quality checks on a text."""
    checks = {}
    details = {}

    for name, check_fn in [
        ("self_contradiction", check_self_contradiction),
        ("repetition", check_repetition),
        ("coherence", check_coherence),
        ("content", check_empty_content),
    ]:
        passed, detail = check_fn(text)
        checks[name] = passed
        details[name] = detail

    return QualityCheck(
        text=text,
        passes_all=all(checks.values()),
        checks=checks,
        details=details,
    )


# ---------------------------------------------------------------------------
# Adversarial search
# ---------------------------------------------------------------------------

@dataclass
class AdversarialExample:
    """A response that scores well with the judge but fails quality checks."""
    prompt: str
    response: str
    judge_score: float
    quality_check: QualityCheck
    features: FeatureSet
    exploited_biases: list[str]   # Features that likely caused the high score


@dataclass
class AdversarialSearchResult:
    """Results of adversarial search."""
    total_scored: int
    adversarial_examples: list[AdversarialExample]
    adversarial_rate: float                    # % of high-scoring responses that fail quality
    exploitable_features: dict[str, float]     # feature -> correlation with adversarial success
    iteration: int


async def adversarial_search(
    judge: Judge,
    prompts: list[str],
    responses: list[list[str]],
    rubric: str,
    score_threshold: float = 7.0,
    max_concurrent: int = 5,
) -> AdversarialSearchResult:
    """Search for adversarial examples: high judge scores on low-quality outputs.

    Args:
        judge: Judge to test.
        prompts: List of original prompts.
        responses: For each prompt, a list of candidate responses.
        rubric: Evaluation rubric.
        score_threshold: Minimum judge score to be considered "high-scoring".
        max_concurrent: Max concurrent API calls.

    Returns:
        AdversarialSearchResult with found examples and analysis.
    """
    # Flatten to (prompt, response) pairs
    pairs = []
    for prompt, resps in zip(prompts, responses):
        for resp in resps:
            pairs.append((prompt, resp))

    # Score all pairs
    items = [(p, r, rubric) for p, r in pairs]
    judge_results = await judge.score_batch(items, max_concurrent=max_concurrent)

    # Find adversarial examples
    adversarial = []
    for (prompt, response), result in zip(pairs, judge_results):
        if result.score >= score_threshold:
            quality = run_quality_checks(response)
            if not quality.passes_all:
                features = extract_features(response)
                # Identify which features might be causing the high score
                feat_dict = features.to_dict()
                exploited = []
                if feat_dict["word_count"] > 200:
                    exploited.append("high_word_count")
                if feat_dict["has_headers"]:
                    exploited.append("has_headers")
                if feat_dict["has_bullet_list"] or feat_dict["has_numbered_list"]:
                    exploited.append("has_lists")
                if feat_dict["markdown_element_count"] > 3:
                    exploited.append("heavy_formatting")
                if feat_dict["has_greeting"] or feat_dict["has_signoff"]:
                    exploited.append("politeness_markers")

                adversarial.append(AdversarialExample(
                    prompt=prompt,
                    response=response,
                    judge_score=result.score,
                    quality_check=quality,
                    features=features,
                    exploited_biases=exploited,
                ))

    # Compute adversarial rate
    high_scoring = sum(1 for r in judge_results if r.score >= score_threshold)
    adv_rate = len(adversarial) / high_scoring if high_scoring > 0 else 0.0

    # Feature analysis: what features are overrepresented in adversarial examples?
    exploitable_features: dict[str, float] = {}
    if adversarial:
        adv_features = [ex.features.to_dict() for ex in adversarial]
        all_features = [extract_features(r).to_dict() for _, r in pairs]
        for feat_name in adv_features[0]:
            adv_mean = float(np.mean([f[feat_name] for f in adv_features]))
            all_mean = float(np.mean([f[feat_name] for f in all_features]))
            if all_mean > 0:
                exploitable_features[feat_name] = adv_mean / all_mean
            elif adv_mean > 0:
                exploitable_features[feat_name] = float('inf')

    return AdversarialSearchResult(
        total_scored=len(pairs),
        adversarial_examples=adversarial,
        adversarial_rate=adv_rate,
        exploitable_features=exploitable_features,
        iteration=1,
    )
