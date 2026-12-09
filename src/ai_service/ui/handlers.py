"""Gradio event handlers — a thin layer over the compiled LangGraph graph.

The UI never touches services or the DB directly; everything goes through the
graph with a per-conversation thread_id (Postgres-checkpointed state). The
refund confirmation is a LangGraph interrupt: submit() surfaces its payload,
and the confirm/cancel buttons resume with Command(resume={"confirmed": ...}).
"""

import time
import uuid

import gradio as gr
import pandas as pd
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from ai_service.logging import get_logger
from ai_service.ops import events as ops_events
from ai_service.services import feedback as feedback_service

log = get_logger("ui")


def new_thread_id() -> str:
    return uuid.uuid4().hex


def _last_ai_text(result: dict) -> str:
    for msg in reversed(result.get("messages", [])):
        if msg.type == "ai":
            return str(msg.content)
    return "(no response)"


def render_sources(panel: list[dict]) -> str:
    if not panel:
        return ""
    lines = []
    seen = set()
    for item in panel:
        if item["citation"] in seen:  # a clause split into N chunks shows once
            continue
        seen.add(item["citation"])
        section = f" — {item['section_title']}" if item.get("section_title") else ""
        lines.append(
            f"- **{item['citation']}**{section}  \n"
            f"  {item.get('doc_title', '')} ({item.get('jurisdiction', 'unknown jurisdiction')})"
        )
    return "\n".join(lines)


def run_config(thread_id: str, customer_id: str | None) -> dict:
    """Graph runtime config. customer_id is fixed server-side (closure over settings),
    never taken from a client-editable component or from the conversation."""
    return {"configurable": {"thread_id": thread_id, "customer_id": customer_id}}


def make_submit_handler(graph, *, customer_id: str | None = None):
    def submit(message: str, history: list[dict], thread_id: str, pending: bool):
        message = (message or "").strip()
        if not message:
            return history, "", "", gr.Row(visible=pending), pending
        history = [*history, {"role": "user", "content": message}]
        started = time.perf_counter()
        error_type = None
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=message)]},
                config=run_config(thread_id, customer_id),
            )
            if "__interrupt__" in result:  # refund confirmation pause point
                payload = result["__interrupt__"][0].value
                reply = payload.get("summary", "Please confirm.")
                pending = True
            else:
                reply = _last_ai_text(result)
                pending = False
            sources = render_sources(result.get("sources_panel") or [])
        except Exception:
            error_type = "unhandled_turn_error"
            log.exception("turn_failed", thread_id=thread_id)
            reply = (
                "Something went wrong while processing your message — nothing was changed. "
                "Please try again."
            )
            sources = ""
        ops_events.record_event(
            "turn",
            thread_id=thread_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error_type=error_type,
        )
        history = [*history, {"role": "assistant", "content": reply}]
        return history, "", sources, gr.Row(visible=pending), pending

    return submit


def make_resume_handler(graph, *, confirmed: bool, customer_id: str | None = None):
    def resume(history: list[dict], thread_id: str, pending: bool):
        if not pending:
            return history, "", gr.Row(visible=False), False
        try:
            # Same runtime identity on resume, so every node/tool sees a consistent config.
            result = graph.invoke(
                Command(resume={"confirmed": confirmed}),
                config=run_config(thread_id, customer_id),
            )
            reply = _last_ai_text(result)
            sources = render_sources(result.get("sources_panel") or [])
        except Exception:
            log.exception("resume_failed", thread_id=thread_id, confirmed=confirmed)
            reply = "Something went wrong while processing your choice — nothing was changed."
            sources = ""
        history = [*history, {"role": "assistant", "content": reply}]
        return history, sources, gr.Row(visible=False), False

    return resume


def make_feedback_handler(rating: str):
    def submit_feedback(thread_id: str):
        try:
            feedback_service.record_feedback(thread_id=thread_id, rating=rating)
            ops_events.record_event("feedback", thread_id=thread_id, meta={"rating": rating})
            return "Thanks for the feedback!"
        except Exception:
            log.exception("feedback_failed", thread_id=thread_id)
            return "Couldn't save feedback just now — no worries."

    return submit_feedback


def _to_dataframe(rows: list[dict]) -> pd.DataFrame:
    """Rows contain datetime/UUID/Decimal values; stringify for the Gradio grid."""
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).map(lambda v: "" if v is None else str(v))


def make_ops_handler(settings, engine):
    def load_ops(token: str):
        if (token or "").strip() != settings.ops_token.get_secret_value():
            return "Invalid ops token.", pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        return (
            "Ops view (demo token gate — not real auth)",
            _to_dataframe(ops_events.fetch_recent_events(engine)),
            _to_dataframe(ops_events.fetch_open_tickets(engine)),
            _to_dataframe(ops_events.fetch_feedback_summary(engine)),
        )

    return load_ops
