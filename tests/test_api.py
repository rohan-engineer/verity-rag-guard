from fastapi.testclient import TestClient

from verity.api import create_app


def test_health(gateway):
    client = TestClient(create_app(gateway))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_answer_and_abstain(gateway):
    client = TestClient(create_app(gateway))
    ok = client.post("/ask", json={"query": "What does the Brier score measure?"})
    assert ok.status_code == 200 and ok.json()["decision"] == "answer"
    no = client.post("/ask", json={"query": "Who will win the next cricket world cup?"})
    assert no.status_code == 200 and no.json()["decision"] == "abstain"
    assert no.json()["abstain_reason"]


def test_ask_validation(gateway):
    client = TestClient(create_app(gateway))
    assert client.post("/ask", json={"query": ""}).status_code == 422


def test_evaluate_endpoint(gateway):
    client = TestClient(create_app(gateway))
    response = client.post("/evaluate")
    assert response.status_code == 200
    body = response.json()
    assert body["n"] == 44
    assert 0.0 <= body["ece"] <= 1.0


def test_dashboard_served(gateway):
    client = TestClient(create_app(gateway))
    response = client.get("/")
    assert response.status_code == 200
    assert "Verity" in response.text
