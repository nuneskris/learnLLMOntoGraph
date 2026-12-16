"""Thin wrapper around the Claude API used by every experiment.

* `ask()`   -> free text answer
* `parse()` -> answer validated against a Pydantic model (structured output);
               this is how the ontology will constrain what the LLM may say.

The API key is read from the project's .env (ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import os
import threading
from typing import TypeVar

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

from myontograph.ontology import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

MODEL = "claude-opus-5-5"
# On a safety-classifier refusal, the API retries on a suitable fallback model inside the same call.
_FALLBACK = dict(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None

# Token usage of every real call made in this Python session (cached answers cost nothing and aren't listed).
USAGE: list[dict] = []
_last = threading.local()


def _record(response) -> dict:
    u = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    USAGE.append(u)
    _last.usage = u
    return u


def last_usage() -> dict | None:
    """Token usage of the most recent call made by this thread."""
    return getattr(_last, "usage", None)


def cost_usd(usage: list[dict]) -> float:
    """Price of claude-opus-5-5: $4 per million input tokens, $20 per million output tokens."""
    return sum(u["input_tokens"] * 4e-6 + u["output_tokens"] * 20e-6 for u in usage)


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set - add it to learnLLMOntoGraph/.env")
        _client = anthropic.Anthropic()
    return _client


def _check(response) -> None:
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Response was cut off (max_tokens) - raise max_tokens")


def ask(prompt: str, system: str | None = None, effort: str = "medium", max_tokens: int = 16000) -> str:
    """Plain text question -> text answer."""
    response = client().beta.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
        **({"system": system} if system else {}),
        **_FALLBACK,
    )
    _check(response)
    _record(response)
    return "".join(b.text for b in response.content if b.type == "text")


def parse(prompt: str, schema: type[T], system: str | None = None, effort: str = "medium",
          max_tokens: int = 16000) -> T:
    """Question -> instance of `schema` (validated). The model cannot answer outside the schema."""
    response = client().beta.messages.parse(
        model=MODEL,
        max_tokens=max_tokens,
        output_config={"effort": effort},
        output_format=schema,
        messages=[{"role": "user", "content": prompt}],
        **({"system": system} if system else {}),
        **_FALLBACK,
    )
    _check(response)
    _record(response)
    return response.parsed_output
