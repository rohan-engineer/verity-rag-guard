"""FastAPI service: POST /ask, POST /evaluate, GET /health, dashboard at /."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from verity import __version__
from verity.corpus import load_corpus
from verity.evaluate import load_eval, run_evaluation
from verity.gateway import VerityGateway

_DATA = Path(os.environ.get("VERITY_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
_STATIC = Path(__file__).resolve().parent / "static" / "index.html"


class AskRequest(BaseModel):
    """POST /ask body."""

    query: str = Field(min_length=1, examples=["What is expected calibration error?"])


class ClaimOut(BaseModel):
    """One verified/unverified claim in an answer."""

    text: str
    chunk_id: str
    support: float
    verified: bool


class AskResponse(BaseModel):
    """POST /ask response."""

    query: str
    decision: str
    confidence: float
    answer: str | None
    claims: list[ClaimOut]
    citations: list[dict]
    abstain_reason: str | None
    retrieved: list[dict]
    pruned_count: int
    latency_ms: float


def create_app(gateway: VerityGateway | None = None) -> FastAPI:
    """Build the FastAPI app (inject a gateway in tests)."""
    app = FastAPI(title="Verity — RAG Reliability Gateway", version=__version__)
    state: dict[str, VerityGateway | None] = {"gateway": gateway}

    def get_gateway() -> VerityGateway:
        if state["gateway"] is None:
            state["gateway"] = VerityGateway(load_corpus(_DATA / "sample_corpus.json"))
        return state["gateway"]

    @app.get("/health")
    def health() -> dict:
        gw = get_gateway()
        return {
            "status": "ok", "version": __version__,
            "chunks": len(gw.retriever.chunks),
            "dense_backend": gw.retriever.dense_backend,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> dict:
        return get_gateway().ask(request.query).to_dict()

    @app.post("/evaluate")
    def evaluate() -> dict:
        report = run_evaluation(get_gateway(), load_eval(_DATA / "eval_queries.json"))
        return report.to_dict()

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _STATIC.read_text(encoding="utf-8")

    return app


app = create_app()
