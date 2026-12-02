"""Chat LLM client. The backend and model come from the settings (``llm`` section).

* ``ollama``: a local Ollama server (default; on Colab started by ``newsbot.runtime``)
* ``openai``: any OpenAI-compatible server (vLLM, LM Studio, a hosted API)

Structured output: pass a pydantic model as ``schema``; the reply is constrained
to that JSON schema by the server and validated here.
"""

from __future__ import annotations

from functools import lru_cache
import json
import re
from typing import Iterator, TypeVar

from pydantic import BaseModel, ValidationError

from newsbot.config import LLM as LLMConfig, get_settings

T = TypeVar("T", bound=BaseModel)
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LLMError(RuntimeError):
    pass


class ChatLLM:
    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self._thinking: dict[str, bool] = {}
        if cfg.backend == "ollama":
            import ollama

            self._client = ollama.Client(host=cfg.host, timeout=cfg.request_timeout)
        elif cfg.backend == "openai":
            from openai import OpenAI

            self._client = OpenAI(base_url=cfg.host, api_key=cfg.api_key or "none", timeout=cfg.request_timeout)
        else:
            raise ValueError(f"Unknown llm.backend {cfg.backend!r} (ollama | openai)")

    # --- raw calls ---------------------------------------------------------------

    def _ollama(self, messages, *, model, temperature, max_tokens, stream, fmt):
        kwargs = dict(
            model=model,
            messages=messages,
            stream=stream,
            keep_alive=self.cfg.keep_alive,
            options={"temperature": temperature, "num_ctx": self.cfg.num_ctx, "num_predict": max_tokens},
        )
        if fmt is not None:
            kwargs["format"] = fmt
        if not self.cfg.think and self._can_think(model):
            kwargs["think"] = False
        try:
            return self._client.chat(**kwargs)
        except TypeError:  # an older client without the ``think`` argument
            kwargs.pop("think", None)
            return self._client.chat(**kwargs)

    def _can_think(self, model: str) -> bool:
        """Whether the model has a thinking mode to switch off (Qwen3 does, Sailor2 does not)."""
        if model not in self._thinking:
            try:
                info = self._client.show(model)
                caps = info.get("capabilities") if isinstance(info, dict) else getattr(info, "capabilities", None)
                self._thinking[model] = "thinking" in (caps or [])
            except Exception:  # unknown: an older server, or the model is not pulled yet
                return False
        return self._thinking[model]

    def _openai(self, messages, *, model, temperature, max_tokens, stream, fmt):
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=stream)
        if fmt is not None:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": fmt}}
        return self._client.chat.completions.create(**kwargs)

    def _call(self, messages, *, model=None, temperature=None, max_tokens=None, stream=False, fmt=None):
        call = self._ollama if self.cfg.backend == "ollama" else self._openai
        return call(
            messages,
            model=model or self.cfg.model,
            temperature=self.cfg.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.cfg.max_tokens,
            stream=stream,
            fmt=fmt,
        )

    @staticmethod
    def _content(response) -> str:
        if hasattr(response, "choices"):
            return response.choices[0].message.content or ""
        message = response["message"] if isinstance(response, dict) else response.message
        return (message["content"] if isinstance(message, dict) else message.content) or ""

    # --- public API -----------------------------------------------------------------

    def complete(self, messages: list[dict[str, str]], **kwargs) -> str:
        return _THINK.sub("", self._content(self._call(messages, **kwargs))).strip()

    def stream(self, messages: list[dict[str, str]], **kwargs) -> Iterator[str]:
        in_think = False
        for chunk in self._call(messages, stream=True, **kwargs):
            if hasattr(chunk, "choices"):
                piece = chunk.choices[0].delta.content or "" if chunk.choices else ""
            else:
                piece = self._content(chunk)
            if not piece:
                continue
            # Drop a reasoning trace if the model emits one despite think=false.
            if "<think>" in piece:
                in_think = True
                piece = piece.split("<think>", 1)[0]
            if in_think:
                if "</think>" not in piece:
                    continue
                in_think = False
                piece = piece.split("</think>", 1)[1]
            if piece:
                yield piece

    def structured(self, messages: list[dict[str, str]], schema: type[T], *, retries: int = 1, **kwargs) -> T:
        fmt = schema.model_json_schema()
        last_error: Exception | None = None
        for _ in range(retries + 1):
            raw = self.complete(messages, fmt=fmt, **kwargs)
            try:
                return schema.model_validate_json(_extract_json(raw))
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages = [*messages, {"role": "assistant", "content": raw},
                            {"role": "user", "content": f"Invalid JSON for the schema: {exc}. Reply with valid JSON only."}]
        raise LLMError(f"No valid structured reply: {last_error}")

    def choose(self, messages: list[dict[str, str]], options: list[str], *, model: str | None = None) -> dict[str, float]:
        """The model's probability for each one-token option (e.g. letters "A".."K") as its next reply.

        One generated token, read from the server's log probabilities, so the answer comes with how
        sure the model is. Empty when the server returns no log probabilities and no option.
        """
        model = model or self.cfg.model
        if self.cfg.backend == "ollama":
            import httpx

            body = {
                "model": model, "messages": messages, "stream": False, "logprobs": True, "top_logprobs": 20,
                "keep_alive": self.cfg.keep_alive,
                "options": {"temperature": 0, "num_predict": 1, "num_ctx": self.cfg.num_ctx},
            }
            if self._can_think(model):
                body["think"] = False
            response = httpx.post(self.cfg.host.rstrip("/") + "/api/chat", json=body, timeout=self.cfg.request_timeout)
            response.raise_for_status()
            data = response.json()
            text = (data.get("message") or {}).get("content", "")
            first = (data.get("logprobs") or [{}])[0] or {}
            top = [(t["token"], t["logprob"]) for t in first.get("top_logprobs") or []]
        else:
            response = self._client.chat.completions.create(
                model=model, messages=messages, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20)
            choice = response.choices[0]
            text = choice.message.content or ""
            content = getattr(choice.logprobs, "content", None) or []
            top = [(t.token, t.logprob) for t in content[0].top_logprobs] if content else []
        return option_probs(top, text, options)


def option_probs(top: list[tuple[str, float]], text: str, options: list[str]) -> dict[str, float]:
    """Normalised probabilities of ``options`` from (token, logprob) pairs; tokens are matched after
    stripping spaces and punctuation, so " A" and "A." count for "A"."""
    import math

    mass = {option: 0.0 for option in options}
    for token, logprob in top:
        key = token.strip().strip(".:)*").strip()
        if key in mass:
            mass[key] += math.exp(logprob)
    total = sum(mass.values())
    if total > 0:
        return {k: v / total for k, v in mass.items()}
    first = text.strip().strip(".:)*")[:1]
    return {first: 1.0} if first in mass else {}


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON object in reply")
    json.loads(text[start:])  # raises ValueError on bad JSON
    return text[start:]


@lru_cache(maxsize=1)
def get_llm() -> ChatLLM:
    return ChatLLM(get_settings().llm)
