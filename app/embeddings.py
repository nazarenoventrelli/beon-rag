"""Text embeddings served by Ollama (IBM Granite from Hugging Face)."""
import httpx

from app import config


class EmbeddingError(RuntimeError):
    """The texts could not be embedded."""


def embed(texts: list[str]) -> list[list[float]]:
    """Return one vector per text, in order."""
    try:
        response = httpx.post(
            f"{config.OLLAMA_URL.rstrip('/')}/api/embed",
            json={"model": config.EMBED_MODEL, "input": texts},
            timeout=120,
        )
        response.raise_for_status()
        vectors = response.json()["embeddings"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise EmbeddingError(f"Ollama embedding request failed: {exc}") from exc
    if len(vectors) != len(texts):
        raise EmbeddingError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
    return vectors
