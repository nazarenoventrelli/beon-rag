"""Offline tests for app.llm: httpx.post is faked, no network."""
import logging
from typing import Any

import httpx
import pytest

from app import config, llm

OLLAMA = "http://ollama.test"
GROQ_OK = {"choices": [{"message": {"content": " from groq "}}]}


def local(content: str) -> dict[str, Any]:
    return {"message": {"content": content}}


@pytest.fixture(autouse=True)
def settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "OLLAMA_URL", OLLAMA)
    monkeypatch.setattr(config, "OLLAMA_MODEL", "local-model")
    monkeypatch.setattr(config, "GROQ_MODEL", "cloud-model")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def fake_post(
    monkeypatch: pytest.MonkeyPatch, ollama: Any, groq: Any = GROQ_OK
) -> list[tuple[str, dict[str, Any]]]:
    """Each outcome is a JSON payload, raw bytes, a status code or an exception."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        calls.append((url, kwargs))
        outcome = ollama if url.startswith(OLLAMA) else groq
        if isinstance(outcome, Exception):
            raise outcome
        request = httpx.Request("POST", url)
        if isinstance(outcome, int):
            return httpx.Response(outcome, request=request)
        if isinstance(outcome, bytes):
            return httpx.Response(200, content=outcome, request=request)
        return httpx.Response(200, json=outcome, request=request)

    monkeypatch.setattr(httpx, "post", post)
    return calls


def test_local_success(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_post(monkeypatch, local("<think>hmm\n</think>\n hi "))

    assert llm.generate("q", "sys") == llm.LLMResult("hi", "ollama", "local-model")
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == f"{OLLAMA}/api/chat"
    assert kwargs["json"] == {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.InvalidURL("bad url"),
        404,
        500,
        b"not json",
        {"error": "no message"},
        {"message": None},
        {"message": {"content": None}},
        local("  "),
        local("<think>only thoughts</think>"),
        local("<think>cut off"),
    ],
)
def test_failover_to_groq(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: Any
) -> None:
    calls = fake_post(monkeypatch, failure)

    with caplog.at_level(logging.WARNING, logger="app.llm"):
        result = llm.generate("q")

    assert result == llm.LLMResult("from groq", "groq", "cloud-model")
    assert "failing over to Groq" in caplog.text
    url, kwargs = calls[1]
    assert url == llm.GROQ_URL
    assert kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert kwargs["json"]["messages"] == [{"role": "user", "content": "q"}]


def test_both_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_post(monkeypatch, httpx.ConnectError("refused"), 503)

    with pytest.raises(llm.LLMError, match=r"(?s)Ollama.*refused.*Groq.*503"):
        llm.generate("q")


def test_missing_groq_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY")
    calls = fake_post(monkeypatch, httpx.ConnectError("refused"))

    with pytest.raises(llm.LLMError, match=r"(?s)Ollama.*GROQ_API_KEY is not set"):
        llm.generate("q")
    assert len(calls) == 1


def test_ask_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_post(monkeypatch, local("plain"))

    assert llm.ask("q") == "plain"
