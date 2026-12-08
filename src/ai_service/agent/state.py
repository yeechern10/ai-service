"""LangGraph conversation state.

Everything here must stay JSON-serializable: the Postgres checkpointer
persists this state per thread_id, including across the refund interrupt.
"""

from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

Intent = Literal["order_status", "policy_qa", "refund", "human", "chitchat"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: Intent | None
    pending_action: str | None  # in-flight workflow step that survives turns (e.g. refund)
    order_reference: str | None  # as typed by the user: alias (ORD-1024) or raw olist id
    order_id: str | None  # resolved real olist order_id
    order_facts: dict[str, Any] | None  # minimal fields from services.orders
    retrieved: list[dict[str, Any]]  # policy chunks (dataclasses.asdict of RetrievedChunk)
    refund: dict[str, Any]  # reason_code, eligibility, idempotency_key, amount, result...
    error: dict[str, Any] | None  # {kind, detail_safe} — never raw exception text with internals
    needs_human: bool
    sources_panel: list[dict[str, Any]]  # citations rendered by the UI
    guardrail_flags: list[str]
    tool_iterations: int  # tool-loop guard; reset by the router each user turn


def last_user_text(state: "AgentState") -> str:
    """Content of the most recent human message (empty string if none)."""
    for msg in reversed(state.get("messages", [])):
        if msg.type == "human":
            return str(msg.content)
    return ""
