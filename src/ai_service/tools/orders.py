"""Order-tracking tool exposed to the agent."""

from typing import Any

from langchain_core.runnables import RunnableConfig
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


NO_CUSTOMER: dict[str, Any] = {
    "found": False,
    "message": "No demo customer is configured for this conversation.",
}


@tool
def list_my_orders(config: RunnableConfig, limit: int = 10) -> dict[str, Any]:
    """List the current customer's recent orders, newest first.

    Use for "my orders" / "my latest order" questions when no order reference was
    given (limit=1 for just the latest). The customer is identified by the session,
    so this tool takes no customer identifier. Returns minimal tracking fields per
    order (order_id, order_alias, status, dates, total, item count) — never
    personal data. On {"error": ...}, relay its message verbatim.
    """
    # Identity comes only from server-set runtime config. `config` is injected by
    # LangChain and is not part of the tool schema the model sees.
    customer = (config or {}).get("configurable", {}).get("customer_id")
    if not customer:
        return dict(NO_CUSTOMER)
    try:
        return order_service.list_customer_orders(customer, limit=limit)
    except Exception:
        log.exception("customer_orders_lookup_failed")
        return {
            "found": False,
            "error": "temporarily_unavailable",
            "message": (
                "Order lookup is temporarily unavailable — no order information could be "
                "retrieved. Please try again in a moment."
            ),
        }
