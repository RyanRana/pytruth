"""
Meaning-preservation verification.

Three-tier verification system that addresses Dylan's core question:
"How do you confirm that an edit doesn't change the sentence's meaning?"

Tier 1 — Deterministic: Rule-based edits (contractions, spelling, etc.) skip
         verification entirely. Meaning preservation is provable by construction.
Tier 2 — Embedding similarity: Fast, scalable check using sentence embeddings.
         Cosine similarity >= threshold means meaning is preserved.
Tier 3 — NLI entailment: Gold standard. Bidirectional entailment using an NLI
         model. Both directions must predict "entailment" with high confidence.
"""

from dataclasses import dataclass
from enum import Enum
import numpy as np


class VerificationTier(Enum):
    DETERMINISTIC = "deterministic"
    EMBEDDING = "embedding"
    NLI = "nli"


@dataclass
class VerificationResult:
    """Result of meaning-preservation verification."""
    original: str
    perturbed: str
    tier: VerificationTier
    passed: bool
    # Tier 2 fields
    embedding_similarity: float | None = None
    # Tier 3 fields
    forward_entailment: float | None = None   # P(original entails perturbed)
    backward_entailment: float | None = None  # P(perturbed entails original)

    @property
    def confidence(self) -> float:
        """Overall confidence that meaning is preserved."""
        if self.tier == VerificationTier.DETERMINISTIC:
            return 1.0
        if self.tier == VerificationTier.EMBEDDING:
            return self.embedding_similarity or 0.0
        if self.tier == VerificationTier.NLI:
            if self.forward_entailment and self.backward_entailment:
                return min(self.forward_entailment, self.backward_entailment)
        return 0.0


# ---------------------------------------------------------------------------
# Deterministic verification (Tier 1)
# ---------------------------------------------------------------------------

# These perturbation types are meaning-preserving by construction
DETERMINISTIC_TYPES = {
    "contractions_expand",
    "contractions_contract",
    "spelling_americanize",
    "spelling_britishize",
    "numerals_to_words",
    "words_to_numerals",
    "normalize_whitespace",
    "add_blank_lines",
    "remove_blank_lines",
    "oxford_comma_toggle",
}


def verify_deterministic(original: str, perturbed: str) -> VerificationResult:
    """Tier 1: Always passes for known deterministic perturbations."""
    return VerificationResult(
        original=original,
        perturbed=perturbed,
        tier=VerificationTier.DETERMINISTIC,
        passed=True,
    )


# ---------------------------------------------------------------------------
# Embedding similarity verification (Tier 2)
# ---------------------------------------------------------------------------

class EmbeddingVerifier:
    """Verify meaning preservation using sentence embedding cosine similarity."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.95):
        self.model_name = model_name
        self.threshold = threshold
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def verify(self, original: str, perturbed: str) -> VerificationResult:
        """Compute cosine similarity between original and perturbed embeddings."""
        embeddings = self.model.encode([original, perturbed])
        similarity = float(np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        ))
        return VerificationResult(
            original=original,
            perturbed=perturbed,
            tier=VerificationTier.EMBEDDING,
            passed=similarity >= self.threshold,
            embedding_similarity=similarity,
        )

    def verify_batch(self, pairs: list[tuple[str, str]]) -> list[VerificationResult]:
        """Verify a batch of (original, perturbed) pairs efficiently."""
        if not pairs:
            return []
        originals = [p[0] for p in pairs]
        perturbeds = [p[1] for p in pairs]
        all_texts = originals + perturbeds
        embeddings = self.model.encode(all_texts)
        n = len(pairs)
        results = []
        for i in range(n):
            emb_orig = embeddings[i]
            emb_pert = embeddings[n + i]
            similarity = float(np.dot(emb_orig, emb_pert) / (
                np.linalg.norm(emb_orig) * np.linalg.norm(emb_pert)
            ))
            results.append(VerificationResult(
                original=pairs[i][0],
                perturbed=pairs[i][1],
                tier=VerificationTier.EMBEDDING,
                passed=similarity >= self.threshold,
                embedding_similarity=similarity,
            ))
        return results


# ---------------------------------------------------------------------------
# NLI entailment verification (Tier 3)
# ---------------------------------------------------------------------------

class NLIVerifier:
    """Verify meaning preservation using bidirectional NLI entailment.

    Both directions must predict 'entailment' with high confidence:
    - Forward: P(original entails perturbed) >= threshold
    - Backward: P(perturbed entails original) >= threshold

    This is the gold standard for meaning preservation verification.
    """

    # Standard label ordering for MNLI-trained models
    LABELS = ["contradiction", "neutral", "entailment"]

    def __init__(
        self,
        model_name: str = "roberta-large-mnli",
        entailment_threshold: float = 0.9,
    ):
        self.model_name = model_name
        self.entailment_threshold = entailment_threshold
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline
            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                top_k=None,  # Return all labels with scores
            )
        return self._pipeline

    def _get_entailment_score(self, premise: str, hypothesis: str) -> float:
        """Get P(entailment) for a premise-hypothesis pair."""
        # NLI models expect: "{premise}</s></s>{hypothesis}" or similar
        result = self.pipeline(f"{premise}</s></s>{hypothesis}")
        # Find the entailment score
        for label_score in result[0]:
            if label_score["label"].upper() == "ENTAILMENT":
                return label_score["score"]
        return 0.0

    def verify(self, original: str, perturbed: str) -> VerificationResult:
        """Check bidirectional entailment between original and perturbed."""
        forward = self._get_entailment_score(original, perturbed)
        backward = self._get_entailment_score(perturbed, original)

        passed = (
            forward >= self.entailment_threshold
            and backward >= self.entailment_threshold
        )

        return VerificationResult(
            original=original,
            perturbed=perturbed,
            tier=VerificationTier.NLI,
            passed=passed,
            forward_entailment=forward,
            backward_entailment=backward,
        )


# ---------------------------------------------------------------------------
# Unified verifier
# ---------------------------------------------------------------------------

class MeaningPreservationVerifier:
    """Unified verifier that applies the appropriate tier based on perturbation type.

    Usage:
        verifier = MeaningPreservationVerifier()

        # Tier 1: deterministic perturbation — instant, always passes
        result = verifier.verify(original, perturbed, perturbation_type="contractions_expand")

        # Tier 2+3: unknown perturbation — runs embedding check, then NLI if needed
        result = verifier.verify(original, perturbed, perturbation_type="llm_paraphrase")
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        embedding_threshold: float = 0.95,
        nli_model: str = "roberta-large-mnli",
        nli_threshold: float = 0.9,
        use_nli: bool = True,
    ):
        self._embedding_verifier = EmbeddingVerifier(embedding_model, embedding_threshold)
        self._nli_verifier = NLIVerifier(nli_model, nli_threshold) if use_nli else None
        self.use_nli = use_nli

    def verify(
        self,
        original: str,
        perturbed: str,
        perturbation_type: str = "",
    ) -> VerificationResult:
        """Verify meaning preservation using the appropriate tier.

        Tier 1: If perturbation_type is in DETERMINISTIC_TYPES, skip checks.
        Tier 2: Run embedding similarity check.
        Tier 3: If embedding passes and NLI is enabled, run NLI for confirmation.
        """
        # Tier 1: Deterministic
        if perturbation_type in DETERMINISTIC_TYPES:
            return verify_deterministic(original, perturbed)

        # Tier 2: Embedding similarity
        emb_result = self._embedding_verifier.verify(original, perturbed)
        if not emb_result.passed:
            return emb_result  # Failed at embedding level

        # Tier 3: NLI confirmation (if enabled)
        if self.use_nli and self._nli_verifier is not None:
            nli_result = self._nli_verifier.verify(original, perturbed)
            # Combine: keep embedding similarity info too
            nli_result.embedding_similarity = emb_result.embedding_similarity
            return nli_result

        return emb_result

    def verify_batch(
        self,
        pairs: list[tuple[str, str]],
        perturbation_type: str = "",
    ) -> list[VerificationResult]:
        """Verify a batch of pairs. Only supports uniform perturbation type per batch."""
        if perturbation_type in DETERMINISTIC_TYPES:
            return [verify_deterministic(o, p) for o, p in pairs]

        # Tier 2: batch embedding check
        emb_results = self._embedding_verifier.verify_batch(pairs)

        if not self.use_nli or self._nli_verifier is None:
            return emb_results

        # Tier 3: NLI for pairs that passed embedding check
        final_results = []
        for emb_result, (original, perturbed) in zip(emb_results, pairs):
            if not emb_result.passed:
                final_results.append(emb_result)
            else:
                nli_result = self._nli_verifier.verify(original, perturbed)
                nli_result.embedding_similarity = emb_result.embedding_similarity
                final_results.append(nli_result)
        return final_results
