"""LLM client: local Ollama first, Groq (OpenAI-compatible API) as failover."""
import logging
import os
import re
from dataclasses import dataclass

import httpx

from app import config

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Long read timeout allows a cold model load; short connect fails over fast.
OLLAMA_TIMEOUT = httpx.Timeout(120, connect=2)
GROQ_TIMEOUT = 60
# Complete blocks, an unterminated block, or a leftover block missing its opening tag.
THINK = re.compile(r"<think>.*?(?:</think>|\Z)|\A.*?</think>", re.DOTALL)
# What a failed request or a malformed payload can raise.
FAILURES = (
    httpx.HTTPError,
    httpx.InvalidURL,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    AttributeError,
)

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The LLM could not answer."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str  # "ollama" | "groq"
    model: str


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return messages


def _clean(content: str) -> str:
    text = THINK.sub("", content).strip()
    if not text:
        raise ValueError("empty answer")
    return text


def _ollama(messages: list[dict[str, str]]) -> LLMResult:
    model = config.OLLAMA_MODEL
    try:
        response = httpx.post(
            f"{config.OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        text = _clean(response.json()["message"]["content"])
    except FAILURES as exc:
        raise LLMError(f"Ollama request failed: {exc!r}") from exc
    return LLMResult(text, "ollama", model)


def _groq(messages: list[dict[str, str]]) -> LLMResult:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is not set (copy .env.example to .env and fill it in)")
    model = config.GROQ_MODEL
    try:
        response = httpx.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages, "temperature": 0},
            timeout=GROQ_TIMEOUT,
        )
        response.raise_for_status()
        text = _clean(response.json()["choices"][0]["message"]["content"])
    except FAILURES as exc:
        raise LLMError(f"Groq request failed: {exc}") from exc
    return LLMResult(text, "groq", model)


def generate(prompt: str, system: str | None = None) -> LLMResult:
    """Answer with Ollama, falling back to Groq if the local call fails."""
    messages = _messages(prompt, system)
    try:
        return _ollama(messages)
    except LLMError as local:
        logger.warning("%s; failing over to Groq", local)
        try:
            return _groq(messages)
        except LLMError as remote:
            raise LLMError(f"{local}; {remote}") from remote


def ask(prompt: str, system: str | None = None) -> str:
    """Send a prompt and return the model's answer."""
    return generate(prompt, system).text
