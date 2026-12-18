# 🛡️ Verity — RAG Reliability & Abstention Gateway

**Most RAG demos always answer. Verity decides whether it *should*.**

Verity sits in front of a retrieval-augmented generation pipeline and makes a
per-query decision: **answer** with calibrated confidence and verified
citations, or **abstain** with a machine-readable reason. It is built for the
settings where a confident wrong answer costs more than no answer — support,
medical, legal and financial assistants.

Runs fully offline: no API keys, no model downloads. The default answerer is
extractive (every claim is verbatim-supported by construction); an LLM can be
plugged in behind the same verification and abstention layer.

## Why

RAG systems fail in predictable ways: the answer isn't in the corpus, a
distractor chunk outranks the evidence, the user typo'd the query, or the
model cites a passage that doesn't support its claim. Verity attacks each
failure mode explicitly instead of hoping the prompt handles it:

| Failure mode | Verity's defence |
|---|---|
| Unanswerable / off-topic query | Coverage gate + calibrated-confidence abstention |
| Distractor chunks (context rot) | Score-ratio context pruning before answering |
| Typos | Char n-gram TF-IDF signal + fuzzy term coverage |
| Unsupported citations | Per-claim citation verification; unverified claims are dropped |
| Overconfident answers | Logistic confidence over interpretable evidence features, measured with ECE/Brier |

## Architecture

```mermaid
flowchart LR
    Q[Query] --> R[Hybrid retrieval<br/>BM25 + dense/TF-IDF]
    R --> P[Context pruning<br/>drop distractors]
    P --> A[Answerer<br/>extractive or LLM hook]
    A --> V[Citation verification<br/>claim ↔ chunk support]
    V --> C[Calibrated confidence<br/>top score · margin · coverage · support]
    C -->|confidence ≥ threshold| ANS[Answer + citations]
    C -->|below threshold| ABS[Abstain + reason]
```

Key design choice: retrieval scores are **absolute, not max-normalised**.
Max-normalising inflates the best of a bad lot to 1.0 on off-topic queries
and silently destroys abstention — Verity squashes BM25 saturatingly
(`s / (s + 3)`) and uses raw cosine for the dense signal, so weak evidence
stays weak and the confidence model can see it.

## Quickstart

```bash
git clone https://github.com/rohan-engineer/verity-rag-guard.git
cd verity-rag-guard
pip install -e ".[dev]"

verity ask "What does expected calibration error measure?"
# [93% confident] Expected calibration error, or ECE, measures the weighted
# average gap between confidence and accuracy across bins. [calibration#0] ...

verity ask "Who will win the next cricket world cup?"
# ABSTAIN (no_evidence, 0% confident): not enough reliable evidence.

verity eval          # full benchmark table
uvicorn verity.api:app --port 8000   # API + dashboard at http://localhost:8000
docker compose up    # or containerised
```

Optional extras: `pip install -e ".[dense]"` swaps TF-IDF for
sentence-transformers embeddings; `pip install -e ".[dashboard]"` enables the
Streamlit dashboard (`streamlit run dashboard/app.py`).

## API

```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "How does BM25 score documents?"}'
```

```json
{
  "query": "How does BM25 score documents?",
  "decision": "answer",
  "confidence": 0.9151,
  "answer": "BM25 is a probabilistic ranking function ... [bm25#0]",
  "claims": [{"text": "...", "chunk_id": "bm25#0", "support": 1.0, "verified": true}],
  "citations": [{"chunk_id": "bm25#0", "doc_id": "bm25", "score": 0.61, "text": "..."}],
  "abstain_reason": null,
  "pruned_count": 3,
  "latency_ms": 1.4
}
```

Endpoints: `POST /ask`, `POST /evaluate` (bundled suites), `GET /health`,
`GET /` (dashboard). Abstain reasons: `no_evidence`, `low_confidence`,
`ambiguous_evidence`, `unsupported_claims`.

## Benchmark

Bundled corpus (24 documents on RAG/ML engineering) and 44 labelled queries
across four suites — clean, typo-perturbed, distractor-loaded and
unanswerable. Measured locally, TF-IDF backend, no GPU:

| Metric | Value |
|---|---|
| Queries | 44 |
| Overall accuracy (answer correct / abstain correct) | 93.2% |
| Coverage (answered) | 70.5% |
| Accuracy when answered | 100.0% |
| Abstention precision | 76.9% |
| Abstention recall | 100.0% |
| Expected calibration error (ECE, answered queries) | 0.092 |
| Brier score (answered queries) | 0.012 |
| Mean latency | 1.6 ms |
| p95 latency | 2.7 ms |

| Suite | n | Accuracy | Coverage |
|---|---|---|---|
| clean | 20 | 100.0% | 100.0% |
| distractor | 6 | 100.0% | 100.0% |
| typo | 8 | 62.5% | 62.5% |
| unanswerable | 10 | 100.0% | 0.0% |

Honest reading: Verity never answered an unanswerable question and was never
wrong when it answered — it pays for that with coverage, abstaining on some
heavily typo'd queries it could have answered (typo suite is the known weak
spot and the first roadmap item). Reproduce with `python benchmarks/run_benchmark.py`.

## Use it as a library

```python
from verity import VerityGateway, VerityConfig
from verity.corpus import load_corpus

gateway = VerityGateway(
    load_corpus("data/sample_corpus.json"),
    config=VerityConfig(abstain_threshold=0.6),  # stricter = fewer, safer answers
)
result = gateway.ask("What is context rot?")
print(result.decision, result.confidence, result.answer)
```

Plug in an LLM by implementing the `Answerer` protocol
(`answer(query, context, max_claims) -> [(claim, chunk_id)]`) — verification,
confidence and abstention apply unchanged.

## Project layout

```
src/verity/        retrieval · pruning · answering · verification ·
                   confidence · gateway · metrics · evaluate · api · cli
data/              sample corpus + labelled eval suites (offline, no keys)
tests/             21 pytest tests (retrieval, gateway, metrics, API, eval)
benchmarks/        reproducible benchmark script
dashboard/         Streamlit dashboard
Dockerfile · docker-compose.yml · GitHub Actions CI · ruff · pre-commit
```

## Roadmap

- [ ] Stronger typo handling (spell-correction pass before retrieval)
- [ ] Cross-encoder reranking stage
- [ ] NLI-based citation entailment (beyond token overlap)
- [ ] Confidence-model fitting (Platt/isotonic) on a validation suite
- [ ] LLM answerer adapters (OpenAI / Ollama) behind the `Answerer` protocol
- [ ] Risk–coverage curve export for threshold selection

## License

MIT © Rohan M
