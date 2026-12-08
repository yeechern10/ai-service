"""Gradio event handlers — a thin layer over the compiled LangGraph graph.

The UI never touches services or the DB directly; everything goes through the
graph with a per-conversation thread_id (Postgres-checkpointed state).
"""

import uuid

from langchain_core.messages import HumanMessage

from ai_service.logging import get_logger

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


def make_submit_handler(graph):
    def submit(message: str, history: list[dict], thread_id: str):
        message = (message or "").strip()
        if not message:
            return history, "", render_sources([])
        history = [*history, {"role": "user", "content": message}]
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=message)]},
                config={"configurable": {"thread_id": thread_id}},
            )
            reply = _last_ai_text(result)
            sources = render_sources(result.get("sources_panel") or [])
        except Exception:
            log.exception("turn_failed", thread_id=thread_id)
            reply = (
                "Something went wrong while processing your message — nothing was changed. "
                "Please try again."
            )
            sources = ""
        history = [*history, {"role": "assistant", "content": reply}]
        return history, "", sources

    return submit
