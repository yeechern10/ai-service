"""Intent routing: deterministic extraction first, LLM classification second.

- Order references (ORD-1024 demo alias, raw 32-hex olist ids) are extracted by
  regex so tests are stable and ids never depend on model behavior.
- Cheap keyword heuristics short-circuit obvious cases.
- Everything else falls to the LLM classifier (structured output).
"""

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from ai_service.agent.prompts import ROUTER_SYSTEM
from ai_service.agent.state import Intent

ORDER_REF_RE = re.compile(r"\b(ORD-\d{3,}|[0-9a-f]{32})\b", re.IGNORECASE)
HUMAN_RE = re.compile(
    r"\b(human|real person|support agent|operator|speak to (a|someone)|talk to (a|someone))\b", re.I
)
REFUND_RE = re.compile(
    r"\b(refund|money back|return (this|these|the|my|it)|send (it|this|them) back)\b", re.I
)
ORDER_STATUS_RE = re.compile(
    r"\b(where|track|tracking|status|shipped|shipping|deliver|delivered|delivery|arrive|arrived"
    r"|package|parcel)\b",
    re.I,
)
# "show my orders", "my latest order", "order history" — the customer's own orders.
# Singular "my order" alone is left to the classifier ("policy for my order" is policy_qa).
MY_ORDERS_RE = re.compile(
    r"\b(my orders|my (latest|last|recent|most recent|newest|previous|past) orders?"
    r"|order history|orders? (have|did|do) i)\b",
    re.I,
)


class RouterOutput(BaseModel):
    intent: Literal["order_status", "policy_qa", "refund", "human", "chitchat"]


ClassifierFn = Callable[[str], Intent]


def extract_order_reference(message: str) -> str | None:
    m = ORDER_REF_RE.search(message)
    if not m:
        return None
    ref = m.group(0)
    return ref.upper() if ref.upper().startswith("ORD-") else ref


def heuristic_route(message: str) -> Intent | None:
    if HUMAN_RE.search(message):
        return "human"
    if REFUND_RE.search(message):
        return "refund"
    if extract_order_reference(message) and ORDER_STATUS_RE.search(message):
        return "order_status"
    if MY_ORDERS_RE.search(message):
        return "order_status"
    return None


def make_llm_classifier(llm) -> ClassifierFn:
    structured = llm.with_structured_output(RouterOutput)

    def classify(context: str) -> Intent:
        result = structured.invoke(
            [("system", ROUTER_SYSTEM), ("human", context)]  # system mentions JSON (DeepSeek quirk)
        )
        return result.intent

    return classify


def build_classifier_context(messages: list, limit: int = 4) -> str:
    """Format the last few turns so short replies ('yes please') classify in context."""
    recent = messages[-limit:]
    return "\n".join(f"[{m.type}] {str(m.content)[:200]}" for m in recent)
