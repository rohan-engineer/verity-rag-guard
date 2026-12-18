"""Hybrid retrieval: BM25 + dense embeddings (TF-IDF fallback).

If ``sentence-transformers`` is installed it is used for dense vectors;
otherwise a TF-IDF vectoriser provides the semantic-ish second signal so the
project runs fully offline with no model downloads or API keys. Scores from
both rankers are min-max normalised and fused with a configurable weight.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from verity.corpus import Chunk, tokenize


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with its fused hybrid score in [0, 1]."""

    chunk: Chunk
    score: float
    bm25_score: float
    dense_score: float


def _squash_bm25(scores: np.ndarray) -> np.ndarray:
    """Map raw BM25 to [0, 1) with a saturating squash.

    Absolute (not max-normalised) so a weak match on an off-topic query
    stays weak — max-normalisation would inflate the best of a bad lot
    to 1.0 and destroy abstention.
    """
    return scores / (scores + 3.0)


class HybridRetriever:
    """BM25 + dense/TF-IDF hybrid retriever over a fixed chunk set."""

    def __init__(self, chunks: list[Chunk], bm25_weight: float = 0.5) -> None:
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        self.chunks = chunks
        self.bm25_weight = bm25_weight
        self._tokens = [tokenize(c.text) for c in chunks]
        self._doc_len = np.array([max(len(t), 1) for t in self._tokens], dtype=float)
        self._avg_len = float(self._doc_len.mean())
        df: Counter[str] = Counter()
        for toks in self._tokens:
            df.update(set(toks))
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self._tf = [Counter(toks) for toks in self._tokens]
        self._dense_kind, self._dense_matrix, self._encoder = self._build_dense()

    def _build_dense(self):  # type: ignore[no-untyped-def]
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("all-MiniLM-L6-v2")
            matrix = model.encode(
                [c.text for c in self.chunks], normalize_embeddings=True
            )
            return "sentence-transformers", np.asarray(matrix, dtype=float), model
        except Exception:
            # Word TF-IDF for semantics + char n-grams for typo robustness.
            word = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            texts = [c.text for c in self.chunks]
            matrices = []
            for vec in (word, char):
                matrix = vec.fit_transform(texts).toarray()
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                matrices.append(matrix / norms)
            return "tfidf", matrices, (word, char)

    @property
    def dense_backend(self) -> str:
        """Which dense backend is active: sentence-transformers or tfidf."""
        return self._dense_kind

    def _bm25(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                freq = tf.get(term, 0)
                if freq:
                    denom = freq + k1 * (1 - b + b * self._doc_len[i] / self._avg_len)
                    scores[i] += idf * freq * (k1 + 1) / denom
        return scores

    def _dense(self, query: str) -> np.ndarray:
        if self._dense_kind == "sentence-transformers":
            vec = self._encoder.encode([query], normalize_embeddings=True)[0]
            return np.clip(self._dense_matrix @ np.asarray(vec, dtype=float), 0.0, None)
        scores = np.zeros(len(self.chunks))
        for weight, matrix, vectorizer in zip(
            (0.65, 0.35), self._dense_matrix, self._encoder, strict=True
        ):
            vec = vectorizer.transform([query]).toarray()[0]
            norm = np.linalg.norm(vec)
            vec = vec / norm if norm else vec
            scores += weight * np.clip(matrix @ vec, 0.0, None)
        return scores

    def search(self, query: str, top_k: int = 6) -> list[ScoredChunk]:
        """Return the top-k chunks by fused hybrid score, best first."""
        bm25 = _squash_bm25(self._bm25(tokenize(query)))
        dense = np.clip(self._dense(query), 0.0, 1.0)
        fused = self.bm25_weight * bm25 + (1 - self.bm25_weight) * dense
        order = np.argsort(-fused)[:top_k]
        return [
            ScoredChunk(
                chunk=self.chunks[i],
                score=float(fused[i]),
                bm25_score=float(bm25[i]),
                dense_score=float(dense[i]),
            )
            for i in order
        ]
