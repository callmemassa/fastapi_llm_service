from fastapi.testclient import TestClient

import main
from llm_client import LLMOk, LLMErr

client = TestClient(main.app)


def _assert_contract(data: dict):
    """Мини-проверка что JSON соответствует нашему AskResponse контракту."""
    for k in ("ok", "request_id", "answer", "model", "usage", "latency_ms", "error"):
        assert k in data, f"missing key: {k}"
    assert isinstance(data["ok"], bool)
    assert isinstance(data["request_id"], str)
    assert isinstance(data["model"], str)
    assert isinstance(data["latency_ms"], int)


def test_valid_request_returns_200_and_valid_json(monkeypatch):
    # подменяем провайдера успехом
    def fake_ask_llm(*args, **kwargs):
        return LLMOk(
            answer="hi!",
            model=kwargs.get("model", "gpt-4.1-nano"),
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            attempts=1,
        )

    monkeypatch.setattr(main, "ask_llm", fake_ask_llm)

    r = client.post("/ask", json={"question": "oh hi!"})
    assert r.status_code == 200

    data = r.json()
    _assert_contract(data)
    assert data["ok"] is True
    assert data["answer"] == "hi!"
    assert data["error"] is None
    assert data["usage"]["total_tokens"] == 2


def test_empty_question_returns_400_or_422():
    # 400 — если question="" проходит pydantic, но ловится твоим strip/fail-fast
    r = client.post("/ask", json={"question": "   "})
    assert r.status_code in (400, 422)

    data = r.json()
    _assert_contract(data)
    assert data["ok"] is False
    assert data["error"] is not None


def test_provider_error_returns_error_json(monkeypatch):
    # имитируем ошибку провайдера (как будто OpenAI упал/timeout/etc)
    def fake_ask_llm(*args, **kwargs):
        return LLMErr(
            code="PROVIDER_5XX",
            message="Provider temporary error",
            http_status=503,
            attempts=1,
        )

    monkeypatch.setattr(main, "ask_llm", fake_ask_llm)

    r = client.post("/ask", json={"question": "hello"})
    # у тебя может быть 500/502/503/504 — зависит от твоего mapping
    assert r.status_code in (500, 502, 503, 504)

    data = r.json()
    _assert_contract(data)
    assert data["ok"] is False
    assert data["error"] is not None
    assert isinstance(data["error"]["code"], str)