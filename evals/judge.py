"""DeepEval judge backed by Groq's OpenAI-compatible API."""
import json
import os
import time
from collections.abc import Callable

import httpx
from deepeval.models import DeepEvalBaseLLM
from pydantic import BaseModel, ValidationError

from app import config

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 8
# A longer retry-after means a daily quota: fail the case instead of hanging.
MAX_WAIT_S = 180.0


class JudgeError(RuntimeError):
    """The judge could not produce a usable reply."""


def _retry_after(response: httpx.Response, fallback: float) -> float:
    try:
        return float(response.headers["retry-after"]) + 0.5
    except (KeyError, ValueError):
        return fallback


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model: str = config.JUDGE_MODEL,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._key = os.getenv("GROQ_API_KEY", "")
        if not self._key:
            raise JudgeError("GROQ_API_KEY is not set (see .env.example)")
        self._sleep = sleep
        self._model = model
        super().__init__(model)

    def load_model(self) -> "GroqJudge":
        return self

    def get_model_name(self) -> str:
        return self._model

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        messages = [{"role": "user", "content": prompt}]
        body: dict = {"model": self._model, "temperature": 0, "messages": messages}
        if "gpt-oss" in self._model:
            body["reasoning_effort"] = "low"
        if schema is not None:
            body["response_format"] = {"type": "json_object"}
            messages.insert(0, {"role": "system", "content": (
                "Reply with one JSON object only, matching this JSON schema: "
                + json.dumps(schema.model_json_schema())
            )})

        last = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            backoff = min(2.0 ** attempt, 60.0)
            try:
                response = httpx.post(
                    GROQ_URL, headers={"Authorization": f"Bearer {self._key}"},
                    json=body, timeout=120,
                )
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
                self._sleep(backoff)
                continue
            status = response.status_code
            if status == 429 or status >= 500:
                wait = _retry_after(response, backoff)
                last = f"HTTP {status}: {response.text[:300]}"
                if wait > MAX_WAIT_S:
                    break
                self._sleep(wait)
                continue
            # Groq answers 400 when the model fails to emit valid JSON.
            if status == 400 and "json_validate_failed" in response.text:
                last = "HTTP 400: the model did not produce valid JSON"
                continue
            if status != 200:
                raise JudgeError(f"HTTP {status}: {response.text[:300]}")
            try:
                content = response.json()["choices"][0]["message"]["content"]
                if not content:
                    raise ValueError("empty reply")
                return schema.model_validate_json(content) if schema else content
            except (KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
                last = f"unusable reply: {str(exc)[:300]}"
        raise JudgeError(f"Judge failed: {last}")

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None):
        # Deliberately blocking: the free tier only tolerates sequential calls.
        return self.generate(prompt, schema=schema)
