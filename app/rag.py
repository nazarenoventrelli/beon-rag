"""Small RAG pipeline: chunk, index in in-memory ChromaDB, retrieve, answer."""
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import chromadb
from chromadb.config import Settings

from app import config, embeddings, llm

SYSTEM_PROMPT = f"""You answer questions using only the context given by the user.

Rules:
1. If the context states the answer, reply with that answer in one short sentence.
2. Otherwise reply with exactly: {config.REFUSAL}
3. Never use outside knowledge and never guess names, numbers, dates or places.
4. If the question assumes something the context does not say, reply with exactly: {config.REFUSAL}"""


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    score: float  # cosine similarity to the question


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    contexts: list[Chunk]
    provider: str
    model: str
    refused: bool


def chunk_text(text: str) -> list[str]:
    """One chunk per sentence or line, without stray quote characters."""
    pieces = re.split(r"\n+|(?<=[.!?])[\"“”]*\s+(?=[\"“”]*[A-Z])", text)
    cleaned = (piece.strip().strip('"“”').strip() for piece in pieces)
    return [piece for piece in cleaned if piece]


def _words(text: str) -> str:
    """Lowercase words only, so quoting, punctuation and case do not matter."""
    text = re.sub(r"['’‘]", "", text.lower().replace("do not", "dont"))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def is_refusal(answer: str) -> bool:
    return _words(config.REFUSAL) in _words(answer)


def first_paragraph(answer: str) -> str:
    """Drop the repetition a small model tends to append after its answer."""
    paragraphs = re.split(r"\n\s*\n", answer.strip())
    # A lead-in ending in ":" needs the block it introduces.
    keep = 2 if paragraphs[0].endswith(":") else 1
    return "\n".join(paragraphs[:keep])


class RagIndex:
    def __init__(
        self,
        text: str,
        embed: Callable[[list[str]], list[list[float]]] = embeddings.embed,
    ) -> None:
        self._embed = embed
        self.chunks: dict[str, str] = {
            f"c{n}": piece for n, piece in enumerate(chunk_text(text), start=1)
        }
        if not self.chunks:
            raise ValueError("There is no text to index")
        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self._collection = client.create_collection(
            name=f"rag-{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        documents = list(self.chunks.values())
        self._collection.add(
            ids=list(self.chunks), documents=documents, embeddings=embed(documents)
        )

    def retrieve(self, question: str, k: int = config.TOP_K) -> list[Chunk]:
        """The k most similar chunks, best first."""
        result = self._collection.query(
            query_embeddings=self._embed([question]),
            n_results=min(k, len(self.chunks)),
            include=["distances"],
        )
        return [
            Chunk(id=id_, text=self.chunks[id_], score=1.0 - distance)
            for id_, distance in zip(result["ids"][0], result["distances"][0])
        ]

    def answer(self, question: str, k: int = config.TOP_K) -> RagAnswer:
        contexts = self.retrieve(question, k)
        context = "\n".join(f"- {chunk.text}" for chunk in contexts)
        result = llm.generate(
            f"Context:\n{context}\n\nQuestion: {question}", system=SYSTEM_PROMPT
        )
        refused = is_refusal(result.text)
        return RagAnswer(
            answer=config.REFUSAL if refused else first_paragraph(result.text),
            contexts=contexts,
            provider=result.provider,
            model=result.model,
            refused=refused,
        )


@lru_cache(maxsize=1)
def get_index() -> RagIndex:
    """The index over the dataset, built on first use (failures are not cached)."""
    return RagIndex(config.DATASET_PATH.read_text(encoding="utf-8"))
