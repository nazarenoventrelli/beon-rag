from dataclasses import asdict
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from app.embeddings import EmbeddingError
from app.llm import LLMError
from app.rag import get_index

app = FastAPI(title="live-coding-starter")


class EchoIn(BaseModel):
    message: str


class EchoOut(BaseModel):
    message: str
    length: int


class AskIn(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    k: int | None = Field(default=None, ge=1, le=10)


class ContextOut(BaseModel):
    id: str
    text: str
    score: float


class AskOut(BaseModel):
    answer: str
    refused: bool
    provider: str
    model: str
    contexts: list[ContextOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/echo", response_model=EchoOut)
def echo(body: EchoIn) -> EchoOut:
    """Simple POST endpoint to build on."""
    return EchoOut(message=body.message, length=len(body.message))


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn) -> AskOut:
    """Answer a question from the dataset."""
    try:
        index = get_index()
        if body.k is None:
            result = index.answer(body.question)
        else:
            result = index.answer(body.question, body.k)
    except (LLMError, EmbeddingError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AskOut.model_validate(asdict(result))
