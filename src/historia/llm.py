"""Model profiles and one structured call per agent, with fallbacks and a cost line.

A profile maps each role (planner, writer, adapter, reviewer) to a list of model ids:
the first is the main model, the others are fallbacks, tried in order when it fails.
Model ids look like "ollama:qwen3:4b", "anthropic:claude-sonnet-5-5", "openai:gpt-5.5".
Profiles live in profiles.toml at the repository root.
"""

from __future__ import annotations

import os
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel

from historia.schemas import CostEntry

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
PROFILES_FILE = Path(os.getenv("HISTORIA_PROFILES", ROOT / "profiles.toml"))
ROLES = ("planner", "writer", "adapter", "reviewer")

# USD per million tokens (input, output). Checked on the providers' pages on 2026-12-12.
PRICES_USD: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-5.5": (5.00, 30.00),
}
USD_TO_EUR = float(os.getenv("USD_TO_EUR", "0.92"))

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(ValueError):
    """The model answered, but not in the expected shape."""


def cost_eur(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_USD.get(model, (0.0, 0.0))
    return round((input_tokens * price_in + output_tokens * price_out) / 1e6 * USD_TO_EUR, 6)


def load_profiles(path: Path = PROFILES_FILE) -> dict[str, dict[str, list[str]]]:
    with path.open("rb") as f:
        profiles = tomllib.load(f)
    for name, roles in profiles.items():
        missing = [r for r in ROLES if r not in roles]
        if missing:
            raise ValueError(f"Profile {name!r} has no model for {missing}")
    return profiles


def make_chat(model_id: str, temperature: float = 0.7, keep_alive: str | None = None) -> BaseChatModel:
    """Build a LangChain chat model from "provider:model"."""
    provider, _, model = model_id.partition(":")
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            temperature=temperature,
            reasoning=False,  # no thinking tokens: too slow on CPU
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            keep_alive=keep_alive or os.getenv("OLLAMA_KEEP_ALIVE", "5m"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            # Small models in JSON mode can loop on whitespace forever: cap the answer,
            # and give up after a while so the retry or the fallback takes over.
            num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "3072")),
            client_kwargs={"timeout": float(os.getenv("OLLAMA_TIMEOUT_S", "1200"))},
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=16000)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model)  # reasoning models ignore temperature
    raise ValueError(f"Unknown provider in {model_id!r} (ollama, anthropic or openai)")


@dataclass
class Answer:
    parsed: Any
    model_id: str
    input_tokens: int
    output_tokens: int


def _structured(model_id: str, chat: BaseChatModel | Runnable, output: type[BaseModel],
                errors: dict[str, int] | None = None) -> Runnable:
    """One model, structured output. Raises on a malformed answer, so the fallback can take over."""
    if isinstance(chat, BaseChatModel):
        kwargs = {"method": "json_schema"} if model_id.startswith("ollama:") else {}
        bound = chat.with_structured_output(output, include_raw=True, **kwargs)
    else:  # already a runnable returning {"raw", "parsed"}: used by the tests
        bound = chat

    def check(result: dict) -> Answer:
        parsed = result.get("parsed")
        if parsed is None:
            if errors is not None:
                errors[model_id] = errors.get(model_id, 0) + 1
            raise StructuredOutputError(f"{model_id}: {result.get('parsing_error')}")
        usage = getattr(result.get("raw"), "usage_metadata", None) or {}
        return Answer(parsed, model_id, usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    return bound | RunnableLambda(check)


class ModelSet:
    """The models of one profile, built once and reused for every chapter."""

    def __init__(self, profile: str, models: dict[str, list[str]] | None = None,
                 chats: dict[str, BaseChatModel | Runnable] | None = None) -> None:
        self.profile = profile
        self.models = models or load_profiles()[profile]
        self._chats = chats or {}  # injected fakes, keyed by model id
        self.format_errors: dict[str, int] = {}  # malformed answers per model, for the evaluation

    def chat(self, model_id: str) -> BaseChatModel | Runnable:
        if model_id not in self._chats:
            # With 8 GB of RAM, two models in memory means swapping to disk (10x slower).
            # A model used only to review is unloaded right after each call; the writing
            # model stays loaded between the planner, the writer and the adapter.
            writing = {m for r in ("planner", "writer", "adapter") for m in self.models.get(r, [])}
            unload = model_id.startswith("ollama:") and model_id not in writing
            self._chats[model_id] = make_chat(model_id, keep_alive="0s" if unload else None)
        return self._chats[model_id]

    def runnable(self, role: str, output: type[BaseModel]) -> Runnable:
        ids = self.models[role]
        chain = [_structured(i, self.chat(i), output, self.format_errors).with_retry(stop_after_attempt=2)
                 for i in ids]
        primary, fallbacks = chain[0], chain[1:]
        return primary.with_fallbacks(fallbacks) if fallbacks else primary

    def ask(self, role: str, system: str, user: str, output: type[T],
            config: RunnableConfig | None = None) -> tuple[T, CostEntry]:
        messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
        start = time.monotonic()
        answer: Answer = self.runnable(role, output).invoke(
            messages, config={**(config or {}), "run_name": role, "tags": [role, self.profile]}
        )
        provider, _, model = answer.model_id.partition(":")
        entry = CostEntry(
            agent=role,
            model=model,
            provider=provider,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            duration_s=round(time.monotonic() - start, 2),
            cost_eur=cost_eur(model, answer.input_tokens, answer.output_tokens),
            fallback_used=answer.model_id != self.models[role][0],
        )
        return answer.parsed, entry
