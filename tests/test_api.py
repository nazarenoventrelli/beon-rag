import pytest
from fastapi.testclient import TestClient

from app import llm, main, rag
from app.embeddings import EmbeddingError

client = TestClient(main.app)


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, float(len(t))] for t in texts]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    index = rag.RagIndex("One fact. Two facts. Three facts.", embed=fake_embed)
    monkeypatch.setattr(main, "get_index", lambda: index)
    monkeypatch.setattr(
        llm, "generate", lambda prompt, system=None: llm.LLMResult("Yes.", "groq", "m")
    )


def test_ask():
    r = client.post("/ask", json={"question": "facts?"})
    assert r.status_code == 200
    body = r.json()
    assert (body["answer"], body["refused"], body["provider"], body["model"]) == (
        "Yes.", False, "groq", "m",
    )
    assert len(body["contexts"]) == 2
    assert set(body["contexts"][0]) == {"id", "text", "score"}


def test_ask_with_k():
    r = client.post("/ask", json={"question": "facts?", "k": 3})
    assert len(r.json()["contexts"]) == 3


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 501},
     {"question": "q", "k": 0}, {"question": "q", "k": 11}],
)
def test_ask_validation(payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_llm_failure_is_503(monkeypatch):
    def fail(prompt, system=None):
        raise llm.LLMError("no provider")

    monkeypatch.setattr(llm, "generate", fail)
    assert client.post("/ask", json={"question": "q"}).status_code == 503


def test_embedding_failure_is_503(monkeypatch):
    def fail():
        raise EmbeddingError("ollama down")

    monkeypatch.setattr(main, "get_index", fail)
    assert client.post("/ask", json={"question": "q"}).status_code == 503
