import httpx
import pytest

from app import config, embeddings, llm, rag

TEXT = 'Cats purr a lot."\n"Dogs bark at night. Birds sing in the U.S. every day."\n'


def fake_embed(texts: list[str]) -> list[list[float]]:
    return [[float(word in t.lower()) for word in ("cat", "dog", "bird")] + [0.1] for t in texts]


def fake_llm(monkeypatch: pytest.MonkeyPatch, text: str) -> list[str]:
    prompts: list[str] = []

    def generate(prompt: str, system: str | None = None) -> llm.LLMResult:
        prompts.append(prompt)
        return llm.LLMResult(text=text, provider="ollama", model="fake")

    monkeypatch.setattr(llm, "generate", generate)
    return prompts


def test_chunk_text_splits_sentences_and_strips_quotes():
    assert rag.chunk_text(TEXT) == [
        "Cats purr a lot.",
        "Dogs bark at night.",
        "Birds sing in the U.S. every day.",
    ]


def test_dataset_gives_three_clean_chunks():
    chunks = rag.chunk_text(config.DATASET_PATH.read_text(encoding="utf-8"))
    assert len(chunks) == 3
    assert not any('"' in c for c in chunks)


def test_retrieve_ranks_by_cosine_similarity():
    index = rag.RagIndex(TEXT, embed=fake_embed)
    assert list(index.chunks) == ["c1", "c2", "c3"]
    hits = index.retrieve("what does the dog do?", k=2)
    assert len(hits) == 2
    assert hits[0].id == "c2"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].score > hits[1].score
    assert len(index.retrieve("dog", k=10)) == 3


def test_indexes_do_not_collide():
    first = rag.RagIndex("Cats purr.", embed=fake_embed)
    second = rag.RagIndex("Dogs bark.", embed=fake_embed)
    assert [c.text for c in first.retrieve("cat", k=5)] == ["Cats purr."]
    assert [c.text for c in second.retrieve("cat", k=5)] == ["Dogs bark."]


def test_answer_sends_context_to_llm(monkeypatch):
    prompts = fake_llm(monkeypatch, "They purr.")
    result = rag.RagIndex(TEXT, embed=fake_embed).answer("cat?", k=1)
    assert (result.answer, result.refused, result.provider) == ("They purr.", False, "ollama")
    assert [c.id for c in result.contexts] == ["c1"]
    assert "Cats purr a lot." in prompts[0] and "cat?" in prompts[0]


@pytest.mark.parametrize(
    "reply",
    [
        config.REFUSAL,
        '"i don\'t know based on the provided document"',
        "I don’t know based on the provided document!",
        "I do not know based on the provided document.",
    ],
)
def test_refusals_are_detected_and_normalised(monkeypatch, reply):
    fake_llm(monkeypatch, reply)
    result = rag.RagIndex(TEXT, embed=fake_embed).answer("who?")
    assert result.refused
    assert result.answer == config.REFUSAL


def test_embed_calls_ollama(monkeypatch):
    def post(url, json, timeout):
        assert url.endswith("/api/embed")
        assert json == {"model": config.EMBED_MODEL, "input": ["a"]}
        return httpx.Response(200, json={"embeddings": [[1.0]]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    assert embeddings.embed(["a"]) == [[1.0]]


def test_embed_failure(monkeypatch):
    def post(url, json, timeout):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(embeddings.EmbeddingError):
        embeddings.embed(["a"])


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("They purr.\n\nAnswer: they purr.", "They purr."),
        ("They do:\n\n- purr\n\nSo they purr.", "They do:\n- purr"),
    ],
)
def test_answer_keeps_only_the_first_paragraph(monkeypatch, reply, expected):
    fake_llm(monkeypatch, reply)
    assert rag.RagIndex(TEXT, embed=fake_embed).answer("cat?").answer == expected
