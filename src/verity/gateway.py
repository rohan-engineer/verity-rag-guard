"""The Verity gateway: retrieve -> prune -> answer -> verify -> decide."""

from __future__ import annotations

import difflib
import time
from dataclasses import dataclass, field
from enum import Enum

from verity.answering import Answerer, ExtractiveAnswerer
from verity.confidence import ConfidenceFeatures, estimate_confidence
from verity.config import VerityConfig
from verity.corpus import Chunk, tokenize
from verity.retrieval import HybridRetriever, ScoredChunk
from verity.verification import Claim, verify_claims


class Decision(str, Enum):
    """Gateway decision for a query."""

    ANSWER = "answer"
    ABSTAIN = "abstain"


class AbstainReason(str, Enum):
    """Why Verity refused to answer."""

    NO_EVIDENCE = "no_evidence"
    LOW_CONFIDENCE = "low_confidence"
    UNSUPPORTED_CLAIMS = "unsupported_claims"
    AMBIGUOUS_EVIDENCE = "ambiguous_evidence"


@dataclass
class AskResult:
    """Full result of one gateway call."""

    query: str
    decision: Decision
    confidence: float
    answer: str | None
    claims: list[Claim] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    abstain_reason: AbstainReason | None = None
    retrieved: list[dict] = field(default_factory=list)
    pruned_count: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        """JSON-serialisable view (used by the API and CLI)."""
        return {
            "query": self.query,
            "decision": self.decision.value,
            "confidence": round(self.confidence, 4),
            "answer": self.answer,
            "claims": [
                {
                    "text": c.text,
                    "chunk_id": c.chunk_id,
                    "support": round(c.support, 3),
                    "verified": c.verified,
                }
                for c in self.claims
            ],
            "citations": self.citations,
            "abstain_reason": self.abstain_reason.value if self.abstain_reason else None,
            "retrieved": self.retrieved,
            "pruned_count": self.pruned_count,
            "latency_ms": round(self.latency_ms, 2),
        }


class VerityGateway:
    """Reliability layer in front of a RAG pipeline."""

    def __init__(
        self,
        chunks: list[Chunk],
        config: VerityConfig | None = None,
        answerer: Answerer | None = None,
    ) -> None:
        self.config = config or VerityConfig()
        self.retriever = HybridRetriever(chunks, bm25_weight=self.config.bm25_weight)
        self.answerer = answerer or ExtractiveAnswerer()

    def _prune(self, scored: list[ScoredChunk]) -> tuple[list[ScoredChunk], int]:
        if not scored:
            return [], 0
        best = scored[0].score
        kept = [
            s
            for s in scored
            if s.score >= self.config.min_retrieval_score
            and s.score >= self.config.prune_ratio * best
        ]
        return kept, len(scored) - len(kept)

    def ask(self, query: str) -> AskResult:
        """Answer ``query`` if evidence supports it, else abstain with a reason."""
        start = time.perf_counter()
        scored = self.retriever.search(query, top_k=self.config.top_k)
        context, pruned = self._prune(scored)
        retrieved = [
            {"chunk_id": s.chunk.chunk_id, "doc_id": s.chunk.doc_id,
             "title": s.chunk.title, "score": round(s.score, 4)}
            for s in scored
        ]

        def finish(**kwargs) -> AskResult:  # type: ignore[no-untyped-def]
            return AskResult(
                query=query, retrieved=retrieved, pruned_count=pruned,
                latency_ms=(time.perf_counter() - start) * 1000, **kwargs,
            )

        if not context:
            return finish(decision=Decision.ABSTAIN, confidence=0.0, answer=None,
                          abstain_reason=AbstainReason.NO_EVIDENCE)

        raw_claims = self.answerer.answer(query, context, self.config.max_claims)
        chunk_texts = {s.chunk.chunk_id: s.chunk.text for s in context}
        claims = verify_claims(raw_claims, chunk_texts, self.config.citation_overlap)
        verified = [c for c in claims if c.verified]

        query_tokens = set(tokenize(query))
        context_tokens: set[str] = set()
        for s in context:
            context_tokens.update(tokenize(s.chunk.text))
        coverage = _fuzzy_coverage(query_tokens, context_tokens)
        margin = context[0].score - (context[1].score if len(context) > 1 else 0.0)
        support = (
            sum(c.support for c in claims) / len(claims) if claims else 0.0
        )
        confidence = estimate_confidence(
            ConfidenceFeatures(
                top_score=context[0].score, margin=margin, coverage=coverage,
                citation_support=support, n_chunks=len(context),
            )
        )

        if not verified:
            return finish(decision=Decision.ABSTAIN, confidence=confidence, answer=None,
                          claims=claims, abstain_reason=AbstainReason.UNSUPPORTED_CLAIMS)
        if coverage < self.config.min_coverage:
            return finish(decision=Decision.ABSTAIN, confidence=confidence, answer=None,
                          claims=claims, abstain_reason=AbstainReason.LOW_CONFIDENCE)
        if confidence < self.config.abstain_threshold:
            reason = (
                AbstainReason.AMBIGUOUS_EVIDENCE
                if margin < 0.05 and len(context) > 1
                else AbstainReason.LOW_CONFIDENCE
            )
            return finish(decision=Decision.ABSTAIN, confidence=confidence, answer=None,
                          claims=claims, abstain_reason=reason)

        answer = " ".join(f"{c.text} [{c.chunk_id}]" for c in verified)
        citations = [
            {"chunk_id": s.chunk.chunk_id, "doc_id": s.chunk.doc_id,
             "title": s.chunk.title, "score": round(s.score, 4), "text": s.chunk.text}
            for s in context
            if s.chunk.chunk_id in {c.chunk_id for c in verified}
        ]
        return finish(decision=Decision.ANSWER, confidence=confidence, answer=answer,
                      claims=claims, citations=citations)


def _fuzzy_coverage(query_tokens: set[str], context_tokens: set[str]) -> float:
    """Query-term coverage tolerant of typos (edit-similarity >= 0.8)."""
    if not query_tokens:
        return 0.0
    covered = 0
    for token in query_tokens:
        if token in context_tokens or len(token) >= 5 and difflib.get_close_matches(
            token, context_tokens, n=1, cutoff=0.8
        ):
            covered += 1
    return covered / len(query_tokens)
