"""Extractive answering with per-claim citations.

The default answerer is extractive: it selects the sentences from pruned
context that best cover the query, so every claim is verbatim-supported by
construction and the whole system runs offline. To plug in an LLM, implement
the :class:`Answerer` protocol — generate claims, cite chunk ids, and let
Verity's verification + abstention layer judge the result the same way.
"""

from __future__ import annotations

import re
from typing import Protocol

from verity.corpus import tokenize
from verity.retrieval import ScoredChunk


class Answerer(Protocol):
    """Anything that turns a query + context into cited claims."""

    def answer(
        self, query: str, context: list[ScoredChunk], max_claims: int
    ) -> list[tuple[str, str]]:
        """Return [(claim_text, chunk_id), ...]."""
        ...


class ExtractiveAnswerer:
    """Selects best-covering sentences from retrieved chunks."""

    def answer(
        self, query: str, context: list[ScoredChunk], max_claims: int = 3
    ) -> list[tuple[str, str]]:
        query_tokens = set(tokenize(query))
        candidates: list[tuple[float, str, str]] = []
        for scored in context:
            for sentence in re.split(r"(?<=[.!?])\s+", scored.chunk.text.strip()):
                sentence = sentence.strip()
                if len(sentence) < 25:
                    continue
                overlap = len(query_tokens & set(tokenize(sentence)))
                if overlap == 0:
                    continue
                score = overlap / max(len(query_tokens), 1) + 0.5 * scored.score
                candidates.append((score, sentence, scored.chunk.chunk_id))
        candidates.sort(key=lambda c: -c[0])
        claims: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, sentence, chunk_id in candidates:
            key = sentence.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            claims.append((sentence, chunk_id))
            if len(claims) >= max_claims:
                break
        return claims
