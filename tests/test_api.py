import os
import sys

from fastapi.testclient import TestClient

os.environ["API_KEY"] = "unit-test-key"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api import app as api  # noqa: E402

api.API_KEY = "unit-test-key"
client = TestClient(api.app)
AUTH = {"x-api-key": "unit-test-key"}


def test_health_is_public():
    assert client.get("/health").json() == {"status": "ok"}


def test_key_is_required():
    assert client.post("/analyze", json={"text": "hi"}).status_code == 401
    assert client.post("/analyze", json={"text": "hi"}, headers={"x-api-key": "wrong"}).status_code == 401
    assert client.post("/analyze/batch", json={"texts": ["hi"]}).status_code == 401
    assert client.get("/memory").status_code == 401


def test_analyze_returns_both_tasks():
    body = client.post("/analyze", json={"text": "The checkout is not working."}, headers=AUTH).json()
    assert body["sentiment"] == "negative" and body["feedback_type"] == "complaint"
    assert "intent" in body and "needs_review" in body and "aspects" in body


def test_analyze_validates_input():
    assert client.post("/analyze", json={"text": "   "}, headers=AUTH).status_code == 422
    assert client.post("/analyze", json={"text": "a" * 1001}, headers=AUTH).status_code == 422


def test_batch_matches_single_and_keeps_order():
    texts = ["Great product", "", "How do I return this?"]
    results = client.post("/analyze/batch", json={"texts": texts}, headers=AUTH).json()["results"]
    assert len(results) == 3 and results[1] is None
    single = client.post("/analyze", json={"text": texts[0]}, headers=AUTH).json()
    assert results[0] == single


def test_batch_limits():
    assert client.post("/analyze/batch", json={"texts": ["a"] * 51}, headers=AUTH).status_code == 422
    assert client.post("/analyze/batch", json={"texts": []}, headers=AUTH).status_code == 422
    assert client.post("/analyze/batch", json={"texts": ["a" * 1001]}, headers=AUTH).status_code == 422


def test_memory_is_within_render_limit():
    assert client.get("/memory", headers=AUTH).json()["memory_usage_mb"] < 512
