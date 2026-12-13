"""Langfuse tracing, on when the keys are in the environment (.env).

LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (cloud or self-hosted).
Each chapter run is one trace; every model call, with its tokens and latency, is a span.
"""

from __future__ import annotations

import os
from typing import Any


def enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def callbacks() -> list[Any]:
    if not enabled():
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def flush() -> None:
    if enabled():
        from langfuse import get_client

        get_client().flush()
