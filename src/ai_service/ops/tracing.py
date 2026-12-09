"""Optional Langfuse tracing.

Enabled only when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL
are all set. Best-effort like ops/events.py: any failure here logs and degrades
to "no tracing" — observability must never break a request. Nodes and services
never import this module; tracing attaches at the edges (UI handlers, scripts)
through LangChain callbacks in the run config.
"""

from collections.abc import Sequence
from typing import Any

from ai_service.config import Settings, get_settings
from ai_service.logging import get_logger

log = get_logger("tracing")

_client: Any = None


def get_langfuse(settings: Settings | None = None):
    """Return a configured Langfuse client, or None when tracing is disabled."""
    global _client
    s = settings or get_settings()
    if not s.langfuse_enabled:
        return None
    if _client is not None:
        return _client
    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=s.langfuse_public_key.get_secret_value(),
            secret_key=s.langfuse_secret_key.get_secret_value(),
            base_url=s.langfuse_base_url,
        )
        return _client
    except Exception:
        log.warning("langfuse_init_failed")
        return None


def langfuse_callbacks(settings: Settings | None = None) -> list:
    """LangChain callback handlers to pass in a run config ([] when disabled)."""
    s = settings or get_settings()
    if get_langfuse(s) is None:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        # Resolves the client registered above by public key.
        return [CallbackHandler(public_key=s.langfuse_public_key.get_secret_value())]
    except Exception:
        log.warning("langfuse_callback_init_failed")
        return []


def run_config(
    thread_id: str, callbacks: Sequence = (), *, customer_id: str | None = None, **metadata: Any
) -> dict:
    """Graph run config: thread_id for the checkpointer, plus tracing when enabled.

    customer_id is the fixed server-side demo identity read by list_my_orders; it
    must come from trusted settings (closure in the UI), never from the client or
    the conversation. The Langfuse session equals the conversation thread, so one
    chat (including a refund interrupt/resume) groups under one session.
    """
    configurable: dict[str, Any] = {"thread_id": thread_id}
    if customer_id is not None:
        configurable["customer_id"] = customer_id
    config: dict[str, Any] = {"configurable": configurable}
    if callbacks:
        config["callbacks"] = list(callbacks)
        config["metadata"] = {"langfuse_session_id": thread_id, **metadata}
    return config


def flush_langfuse() -> None:
    if _client is None:
        return
    try:
        _client.flush()
    except Exception:
        log.warning("langfuse_flush_failed")
