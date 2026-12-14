"""Console progress: one line when a model call starts, one when it ends."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

ROLES = ("planner", "writer", "adapter", "reviewer")
LABELS = {"planner": "plan", "writer": "écriture", "adapter": "adaptation du niveau",
          "reviewer": "relecture"}


class Progress(BaseCallbackHandler):
    def __init__(self) -> None:
        self.started: dict[Any, tuple[str, float]] = {}
        self.t0 = time.monotonic()
        self.checks: set[Any] = set()

    def _clock(self) -> str:
        s = int(time.monotonic() - self.t0)
        return f"{s // 60:02d}:{s % 60:02d}"

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kw):
        role = next((t for t in (tags or []) if t in ROLES), "?")
        model = (metadata or {}).get("ls_model_name", "")
        self.started[run_id] = (role, time.monotonic())
        print(f"[{self._clock()}] > {LABELS.get(role, role)} ({model})…", flush=True)

    def on_llm_end(self, response, *, run_id, **kw):
        role, t = self.started.pop(run_id, ("?", time.monotonic()))
        tokens = ""
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
            out = usage.get("output_tokens") or 0
            elapsed = max(time.monotonic() - t, 0.1)
            tokens = f", {out} jetons écrits ({out / elapsed:.1f}/s), {usage.get('input_tokens', '?')} lus"
        except (AttributeError, IndexError):
            pass
        print(f"[{self._clock()}] ok {LABELS.get(role, role)} : {time.monotonic() - t:.0f} s{tokens}", flush=True)

    def on_llm_error(self, error, *, run_id, **kw):
        role, t = self.started.pop(run_id, ("?", time.monotonic()))
        print(f"[{self._clock()}] !! {LABELS.get(role, role)} : {type(error).__name__} après "
              f"{time.monotonic() - t:.0f} s (nouvel essai ou modèle de secours)", flush=True)

    def on_chain_start(self, serialized, inputs, *, run_id, name=None, **kw):
        if name == "check":  # the step that validates a model's JSON answer
            self.checks.add(run_id)

    def on_chain_error(self, error, *, run_id, **kw):
        if run_id in self.checks:
            self.checks.discard(run_id)
            print(f"[{self._clock()}] !! réponse mal formée : {str(error)[:120]}", flush=True)
