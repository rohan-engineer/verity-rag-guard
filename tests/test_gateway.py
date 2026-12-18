from verity.gateway import AbstainReason, Decision


def test_answers_supported_question(gateway):
    result = gateway.ask("What does expected calibration error measure?")
    assert result.decision is Decision.ANSWER
    assert result.answer and "calibration" in result.answer.lower()
    assert result.citations
    assert all(c.verified for c in result.claims)
    assert 0.55 <= result.confidence <= 1.0


def test_abstains_on_unanswerable(gateway):
    result = gateway.ask("What will the stock price of NVIDIA be next Tuesday?")
    assert result.decision is Decision.ABSTAIN
    assert result.answer is None
    assert result.abstain_reason in {
        AbstainReason.NO_EVIDENCE,
        AbstainReason.LOW_CONFIDENCE,
        AbstainReason.AMBIGUOUS_EVIDENCE,
        AbstainReason.UNSUPPORTED_CLAIMS,
    }


def test_abstains_on_off_topic(gateway):
    result = gateway.ask("How do I bake a chocolate cake without eggs?")
    assert result.decision is Decision.ABSTAIN


def test_every_claim_cites_retrieved_chunk(gateway):
    result = gateway.ask("How does BM25 score documents?")
    retrieved_ids = {r["chunk_id"] for r in result.retrieved}
    assert all(c.chunk_id in retrieved_ids for c in result.claims)


def test_result_serialisable(gateway):
    payload = gateway.ask("What is context rot?").to_dict()
    assert payload["decision"] in {"answer", "abstain"}
    assert "confidence" in payload and "latency_ms" in payload
