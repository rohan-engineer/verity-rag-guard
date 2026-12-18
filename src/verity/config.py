"""Configuration for the Verity gateway."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerityConfig:
    """Tunable knobs for retrieval, confidence and abstention.

    Attributes:
        top_k: Chunks retrieved before pruning.
        min_retrieval_score: Normalised hybrid score below which a chunk is
            considered irrelevant and pruned from context.
        prune_ratio: Chunks scoring below ``prune_ratio * best_score`` are
            pruned as distractors.
        abstain_threshold: Calibrated confidence below which Verity abstains
            instead of answering.
        citation_overlap: Minimum token-overlap (Jaccard-style containment)
            for a claim to count as supported by its cited chunk.
        max_claims: Maximum extractive claim sentences per answer.
        bm25_weight: Weight of BM25 in hybrid fusion (dense/TF-IDF gets the
            remainder).
    """

    top_k: int = 6
    min_retrieval_score: float = 0.08
    prune_ratio: float = 0.35
    abstain_threshold: float = 0.55
    citation_overlap: float = 0.45
    max_claims: int = 3
    bm25_weight: float = 0.5
    min_coverage: float = 0.34  # query-term coverage gate for answering
