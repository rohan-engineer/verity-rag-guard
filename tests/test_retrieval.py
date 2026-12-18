from verity.corpus import Chunk
from verity.retrieval import HybridRetriever


def test_retrieves_relevant_chunk_first(gateway):
    results = gateway.retriever.search("expected calibration error ECE", top_k=3)
    assert results[0].chunk.doc_id == "calibration"
    assert results[0].score >= results[-1].score


def test_scores_normalised(gateway):
    results = gateway.retriever.search("BM25 ranking", top_k=6)
    assert all(0.0 <= r.score <= 1.0 for r in results)


def test_empty_corpus_rejected():
    try:
        HybridRetriever([])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_chunk_ids_unique(gateway):
    ids = [c.chunk_id for c in gateway.retriever.chunks]
    assert len(ids) == len(set(ids))
    assert all(isinstance(c, Chunk) for c in gateway.retriever.chunks)
