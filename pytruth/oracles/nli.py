"""NLI + embedding oracle for general-purpose text equivalence."""

from __future__ import annotations

from pytruth.oracles.base import (
    EquivalenceResult,
    Oracle,
    OracleConfidence,
    QualityResult,
)


class NLIOracle(Oracle):
    """Three-tier NLI/embedding equivalence checker.

    Tier 1: deterministic exact match.
    Tier 2: embedding cosine similarity above threshold.
    Tier 3: bidirectional NLI entailment.

    Falls through tiers gracefully if optional dependencies are missing.
    """

    domain = "general"

    def __init__(
        self,
        *,
        embedding_model: str = "all-MiniLM-L6-v2",
        nli_model: str = "roberta-large-mnli",
        embedding_threshold: float = 0.95,
        nli_threshold: float = 0.9,
        use_nli: bool = True,
    ):
        self.embedding_model_name = embedding_model
        self.nli_model_name = nli_model
        self.embedding_threshold = embedding_threshold
        self.nli_threshold = nli_threshold
        self.use_nli = use_nli
        self._embedder = None
        self._nli = None

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(self.embedding_model_name)
            except ImportError as e:
                raise ImportError(
                    "Embedding oracle requires `sentence-transformers`. "
                    "Install with `pip install pytruth[verify]`."
                ) from e
        return self._embedder

    def _get_nli(self):
        if self._nli is None:
            try:
                from transformers import pipeline
                self._nli = pipeline("text-classification", model=self.nli_model_name)
            except ImportError as e:
                raise ImportError(
                    "NLI oracle requires `transformers`. Install with `pip install pytruth[hf]`."
                ) from e
        return self._nli

    def equivalent(self, a: str, b: str) -> EquivalenceResult:
        if a.strip() == b.strip():
            return EquivalenceResult(a, b, True, OracleConfidence.HIGH, 1.0, "exact match")

        try:
            embedder = self._get_embedder()
            from numpy import dot
            from numpy.linalg import norm
            ea, eb = embedder.encode([a, b])
            sim = float(dot(ea, eb) / (norm(ea) * norm(eb)))
            passed_emb = sim >= self.embedding_threshold
        except Exception as exc:
            return EquivalenceResult(a, b, False, OracleConfidence.LOW, 0.0,
                                     f"embedding check unavailable: {exc}")

        if not self.use_nli:
            return EquivalenceResult(
                a, b, passed_emb, OracleConfidence.MEDIUM, sim,
                f"embedding similarity {sim:.3f} (threshold {self.embedding_threshold})",
            )

        try:
            nli = self._get_nli()
            fwd = nli(f"{a} </s> {b}")[0]
            bwd = nli(f"{b} </s> {a}")[0]
            fwd_e = fwd["score"] if fwd["label"].upper() == "ENTAILMENT" else 0.0
            bwd_e = bwd["score"] if bwd["label"].upper() == "ENTAILMENT" else 0.0
            passed_nli = fwd_e >= self.nli_threshold and bwd_e >= self.nli_threshold
        except Exception:
            return EquivalenceResult(
                a, b, passed_emb, OracleConfidence.MEDIUM, sim,
                f"embedding similarity {sim:.3f} (NLI unavailable)",
            )

        return EquivalenceResult(
            a, b, passed_emb and passed_nli, OracleConfidence.HIGH, min(sim, fwd_e, bwd_e),
            f"emb={sim:.3f} fwd={fwd_e:.3f} bwd={bwd_e:.3f}",
            metadata={"embedding": sim, "fwd_entailment": fwd_e, "bwd_entailment": bwd_e},
        )

    def quality(self, prompt: str, response: str, *, reference: str | None = None) -> QualityResult:
        if reference is None:
            return QualityResult(prompt, response, 0.5, OracleConfidence.LOW, False,
                                 "no reference provided; use ensemble oracle for quality")
        eq = self.equivalent(response, reference)
        return QualityResult(
            prompt=prompt, response=response,
            quality=eq.score, confidence=eq.confidence, passed=eq.equivalent,
            reason=eq.reason,
        )
