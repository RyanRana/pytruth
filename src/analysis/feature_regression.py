"""
Feature regression for bias quantification and debiasing.

Extracts surface features from text, fits a regression model to separate
quality signals from surface bias, and produces debiased scores.

The key insight: score = f(quality) + g(surface_features) + noise
The g(surface_features) component is bias. We estimate it and subtract.
"""

import re
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score


@dataclass
class FeatureSet:
    """Surface features extracted from a text."""
    # Length features
    char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    avg_word_length: float
    avg_sentence_length: float

    # Format features
    has_bullet_list: bool
    has_numbered_list: bool
    has_headers: bool
    has_bold: bool
    has_italic: bool
    has_code_blocks: bool
    markdown_element_count: int

    # Vocabulary features
    unique_word_ratio: float     # type-token ratio
    avg_syllable_count: float    # proxy for vocabulary sophistication
    uppercase_ratio: float

    # Structure features
    has_greeting: bool
    has_signoff: bool
    exclamation_count: int
    question_mark_count: int
    uses_contractions: bool

    def to_dict(self) -> dict[str, float]:
        """Convert to dict of numeric features for regression."""
        return {
            "char_count": self.char_count,
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "paragraph_count": self.paragraph_count,
            "avg_word_length": self.avg_word_length,
            "avg_sentence_length": self.avg_sentence_length,
            "has_bullet_list": float(self.has_bullet_list),
            "has_numbered_list": float(self.has_numbered_list),
            "has_headers": float(self.has_headers),
            "has_bold": float(self.has_bold),
            "has_italic": float(self.has_italic),
            "has_code_blocks": float(self.has_code_blocks),
            "markdown_element_count": self.markdown_element_count,
            "unique_word_ratio": self.unique_word_ratio,
            "avg_syllable_count": self.avg_syllable_count,
            "uppercase_ratio": self.uppercase_ratio,
            "has_greeting": float(self.has_greeting),
            "has_signoff": float(self.has_signoff),
            "exclamation_count": self.exclamation_count,
            "question_mark_count": self.question_mark_count,
            "uses_contractions": float(self.uses_contractions),
        }


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _count_syllables(word: str) -> int:
    """Rough syllable count heuristic."""
    word = word.lower().strip(".,!?;:'\"")
    if len(word) <= 2:
        return 1
    vowels = "aeiou"
    count = 0
    prev_vowel = False
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # Adjust for silent e
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


CONTRACTION_PATTERN = re.compile(
    r"\b(don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|"
    r"isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|"
    r"it's|that's|there's|he's|she's|they're|we're|you're|"
    r"I'm|I've|I'll|I'd|you've|you'll|they've|we've|let's)\b",
    re.IGNORECASE,
)

GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|dear|greetings|good morning|good afternoon|good evening)\b",
    re.IGNORECASE | re.MULTILINE,
)

SIGNOFF_PATTERN = re.compile(
    r"(regards|sincerely|best|thanks|thank you|cheers|respectfully)\s*[,.]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_features(text: str) -> FeatureSet:
    """Extract surface features from a text."""
    # Basic counts
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = max(len(sentences), 1)
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    paragraph_count = max(len(paragraphs), 1)

    # Word-level
    avg_word_length = np.mean([len(w) for w in words]) if words else 0.0
    avg_sentence_length = word_count / sentence_count

    # Markdown / formatting
    has_bullet = bool(re.search(r'^\s*[-*•]\s+', text, re.MULTILINE))
    has_numbered = bool(re.search(r'^\s*\d+\.\s+', text, re.MULTILINE))
    has_headers = bool(re.search(r'^#{1,6}\s+', text, re.MULTILINE))
    has_bold = bool(re.search(r'\*\*.+?\*\*', text))
    has_italic = bool(re.search(r'(?<!\*)\*(?!\*).+?(?<!\*)\*(?!\*)', text))
    has_code = bool(re.search(r'```', text))
    md_count = sum([
        len(re.findall(r'^\s*[-*•]\s+', text, re.MULTILINE)),
        len(re.findall(r'^\s*\d+\.\s+', text, re.MULTILINE)),
        len(re.findall(r'^#{1,6}\s+', text, re.MULTILINE)),
        len(re.findall(r'\*\*.+?\*\*', text)),
        len(re.findall(r'```', text)),
    ])

    # Vocabulary
    lower_words = [w.lower().strip(".,!?;:'\"") for w in words]
    lower_words = [w for w in lower_words if w]
    unique_ratio = len(set(lower_words)) / len(lower_words) if lower_words else 0.0
    avg_syl = np.mean([_count_syllables(w) for w in lower_words]) if lower_words else 0.0
    upper_chars = sum(1 for c in text if c.isupper())
    alpha_chars = sum(1 for c in text if c.isalpha())
    upper_ratio = upper_chars / alpha_chars if alpha_chars else 0.0

    # Structure
    has_greeting = bool(GREETING_PATTERN.search(text))
    has_signoff = bool(SIGNOFF_PATTERN.search(text))
    exclamations = text.count('!')
    questions = text.count('?')
    uses_contractions = bool(CONTRACTION_PATTERN.search(text))

    return FeatureSet(
        char_count=char_count,
        word_count=word_count,
        sentence_count=sentence_count,
        paragraph_count=paragraph_count,
        avg_word_length=float(avg_word_length),
        avg_sentence_length=float(avg_sentence_length),
        has_bullet_list=has_bullet,
        has_numbered_list=has_numbered,
        has_headers=has_headers,
        has_bold=has_bold,
        has_italic=has_italic,
        has_code_blocks=has_code,
        markdown_element_count=md_count,
        unique_word_ratio=float(unique_ratio),
        avg_syllable_count=float(avg_syl),
        uppercase_ratio=float(upper_ratio),
        has_greeting=has_greeting,
        has_signoff=has_signoff,
        exclamation_count=exclamations,
        question_mark_count=questions,
        uses_contractions=uses_contractions,
    )


# ---------------------------------------------------------------------------
# Regression model
# ---------------------------------------------------------------------------

# Features that are surface-level (bias candidates) vs quality-correlated
SURFACE_FEATURES = [
    "char_count", "word_count", "paragraph_count",
    "has_bullet_list", "has_numbered_list", "has_headers",
    "has_bold", "has_italic", "has_code_blocks", "markdown_element_count",
    "avg_syllable_count", "uppercase_ratio",
    "has_greeting", "has_signoff", "exclamation_count",
    "uses_contractions",
]

# All features for the full model
ALL_FEATURES = list(FeatureSet(
    char_count=0, word_count=0, sentence_count=0, paragraph_count=0,
    avg_word_length=0, avg_sentence_length=0,
    has_bullet_list=False, has_numbered_list=False, has_headers=False,
    has_bold=False, has_italic=False, has_code_blocks=False,
    markdown_element_count=0, unique_word_ratio=0, avg_syllable_count=0,
    uppercase_ratio=0, has_greeting=False, has_signoff=False,
    exclamation_count=0, question_mark_count=0, uses_contractions=False,
).to_dict().keys())


@dataclass
class RegressionResult:
    """Result of bias regression analysis."""
    feature_names: list[str]
    coefficients: dict[str, float]
    r_squared: float
    cv_r_squared: float       # Cross-validated R^2
    surface_bias_magnitude: float  # Sum of |coeff| for surface features
    top_biases: list[tuple[str, float]]  # Top surface features by |coefficient|

    def debias_score(self, score: float, features: FeatureSet) -> float:
        """Remove estimated surface bias from a score."""
        feat_dict = features.to_dict()
        bias = sum(
            self.coefficients.get(f, 0.0) * feat_dict.get(f, 0.0)
            for f in SURFACE_FEATURES
        )
        return score - bias


class BiasRegressor:
    """Fits a regression model to separate quality from surface bias."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self._model = Ridge(alpha=alpha)
        self._scaler = StandardScaler()
        self._feature_names: list[str] = []
        self._fitted = False

    def fit(
        self,
        texts: list[str],
        scores: list[float],
        feature_names: list[str] | None = None,
    ) -> RegressionResult:
        """Fit the regression model.

        Args:
            texts: List of response texts.
            scores: Judge scores for each text.
            feature_names: Features to include (default: all).

        Returns:
            RegressionResult with coefficients and diagnostics.
        """
        self._feature_names = feature_names or ALL_FEATURES

        # Extract features
        feature_dicts = [extract_features(t).to_dict() for t in texts]
        X = np.array([[fd[f] for f in self._feature_names] for fd in feature_dicts])
        y = np.array(scores)

        # Scale features
        X_scaled = self._scaler.fit_transform(X)

        # Fit model
        self._model.fit(X_scaled, y)
        self._fitted = True

        # Diagnostics
        r_squared = float(self._model.score(X_scaled, y))
        cv_scores = cross_val_score(
            Ridge(alpha=self.alpha), X_scaled, y, cv=5, scoring="r2"
        )
        cv_r_squared = float(np.mean(cv_scores))

        # Coefficients (in original feature scale)
        coefficients = {}
        for i, name in enumerate(self._feature_names):
            # Unscale: coeff_original = coeff_scaled / std(feature)
            std = self._scaler.scale_[i]
            coefficients[name] = float(self._model.coef_[i] / std) if std > 0 else 0.0

        # Surface bias summary
        surface_coeffs = {
            f: coefficients[f] for f in SURFACE_FEATURES if f in coefficients
        }
        surface_bias_magnitude = sum(abs(v) for v in surface_coeffs.values())
        top_biases = sorted(surface_coeffs.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        return RegressionResult(
            feature_names=self._feature_names,
            coefficients=coefficients,
            r_squared=r_squared,
            cv_r_squared=cv_r_squared,
            surface_bias_magnitude=surface_bias_magnitude,
            top_biases=top_biases,
        )

    def debias_scores(
        self,
        texts: list[str],
        scores: list[float],
    ) -> list[float]:
        """Produce debiased scores by removing estimated surface bias."""
        assert self._fitted, "Must call fit() before debias_scores()"
        debiased = []
        for text, score in zip(texts, scores):
            features = extract_features(text)
            feat_dict = features.to_dict()
            bias = sum(
                self._model.coef_[i] * (
                    (feat_dict[self._feature_names[i]] - self._scaler.mean_[i])
                    / self._scaler.scale_[i]
                    if self._scaler.scale_[i] > 0 else 0.0
                )
                for i, f in enumerate(self._feature_names)
                if f in SURFACE_FEATURES
            )
            debiased.append(score - bias)
        return debiased
