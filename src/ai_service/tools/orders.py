"""Order-tracking tool exposed to the agent."""

from typing import Any

from langchain_core.tools import tool

from ai_service.logging import get_logger
from ai_service.services import orders as order_service

log = get_logger("tools.orders")


@tool
def get_order_status(order_reference: str) -> dict[str, Any]:
    """Look up the status of a demo store order.

    Accepts a demo alias (e.g. "ORD-1024") or a raw 32-char Olist order id.
    Returns a minimal field set (status, timestamps, payment summary, item
    categories) — never customer personal data. When nothing matches, returns
    {"found": false}; when the lookup itself fails, returns {"error": ...} and
    the model must relay that message verbatim instead of guessing.
    """
    try:
        return order_service.get_order_status(order_reference)
    except Exception:
        log.exception("order_lookup_failed")
        return {
            "found": False,
            "error": "temporarily_unavailable",
            "message": (
                "Order lookup is temporarily unavailable — no order information could be "
                "retrieved. Please try again in a moment."
            ),
        }
