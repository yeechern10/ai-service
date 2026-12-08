"""Order lookup service (read-only, minimal fields).

Safety contract (PRD 6.2/8):
- Parameterized queries only; the app role is SELECT-only on olist.*.
- Only the fields a tracking answer needs are returned — never customer name,
  address, zip, geolocation, or review text.
- A single uniform not-found payload for every miss shape (bad format, unknown
  alias, unknown id, injection attempt) so the response never reveals whether a
  record exists.
"""

import re
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text

from ai_service.db.engine import get_app_engine

ALIAS_RE = re.compile(r"^ORD-\d{3,}$", re.IGNORECASE)
RAW_ID_RE = re.compile(r"^[0-9a-f]{32}$")

HISTORICAL_DATA_LABEL = "Olist historical sample data (2016-2018), not a live order system"

# The exact same payload for every "no result" path — compared byte-for-byte in tests.
NOT_FOUND: dict[str, Any] = {
    "found": False,
    "message": "We couldn't find an order with that reference. Please double-check it and try again.",
}

ORDER_SQL = text("""
    SELECT order_id, order_status, order_purchase_timestamp, order_approved_at,
           order_delivered_carrier_date, order_delivered_customer_date,
           order_estimated_delivery_date
    FROM olist.orders
    WHERE order_id = :order_id
""")

PAYMENTS_SQL = text("""
    SELECT payment_type, COUNT(*) AS sequences, SUM(payment_value) AS total,
           MAX(payment_installments) AS installments
    FROM olist.order_payments
    WHERE order_id = :order_id
    GROUP BY payment_type
""")

ITEMS_SQL = text("""
    SELECT COALESCE(t.product_category_name_english, p.product_category_name) AS category
    FROM olist.order_items i
    JOIN olist.products p ON p.product_id = i.product_id
    LEFT JOIN olist.category_translation t ON t.product_category_name = p.product_category_name
    WHERE i.order_id = :order_id
""")

ALIAS_SQL = text("SELECT order_id FROM app.demo_order_aliases WHERE alias = :alias")

DATASET_NOW_SQL = text("SELECT MAX(order_delivered_customer_date) FROM olist.orders")


def dataset_now(engine: Engine | None = None) -> datetime:
    """The dataset's own clock: the latest recorded customer delivery.

    Olist data is historical (2016-2018), so demo rules that need "now" anchor
    to this value instead of the wall clock — stated openly in user-facing text.
    """
    eng = engine or get_app_engine()
    with eng.connect() as conn:
        value = conn.execute(DATASET_NOW_SQL).scalar_one()
    return value


def _iso(value: datetime | None) -> str | None:
    return value.isoformat(sep=" ", timespec="minutes") if value else None


def get_order_status(order_reference: str, *, engine: Engine | None = None) -> dict[str, Any]:
    """Resolve an order reference and return its minimal tracking fields."""
    eng = engine or get_app_engine()
    ref = (order_reference or "").strip()
    if not ref:
        return dict(NOT_FOUND)

    with eng.connect() as conn:
        if ALIAS_RE.match(ref):
            row = conn.execute(ALIAS_SQL, {"alias": ref.upper()}).one_or_none()
            if row is None:
                return dict(NOT_FOUND)
            order_id = row.order_id
        elif RAW_ID_RE.match(ref.lower()):
            order_id = ref.lower()
        else:
            return dict(NOT_FOUND)  # malformed input never reaches the orders table

        order = conn.execute(ORDER_SQL, {"order_id": order_id}).mappings().one_or_none()
        if order is None:
            return dict(NOT_FOUND)
        payments = conn.execute(PAYMENTS_SQL, {"order_id": order_id}).mappings().all()
        categories = [
            r["category"] for r in conn.execute(ITEMS_SQL, {"order_id": order_id}).mappings().all()
        ]

    return {
        "found": True,
        "order_reference": ref,
        "order_id": order["order_id"],
        "order_status": order["order_status"],
        "purchased_at": _iso(order["order_purchase_timestamp"]),
        "approved_at": _iso(order["order_approved_at"]),
        "handed_to_carrier_at": _iso(order["order_delivered_carrier_date"]),
        "delivered_at": _iso(order["order_delivered_customer_date"]),
        "estimated_delivery_date": _iso(order["order_estimated_delivery_date"]),
        "payments": [
            {
                "type": p["payment_type"],
                "sequences": p["sequences"],
                "total": float(p["total"]) if p["total"] is not None else None,
                "installments": p["installments"],
            }
            for p in payments
        ],
        "total_paid": sum(float(p["total"]) for p in payments if p["total"] is not None) or None,
        "item_count": len(categories),
        "categories": sorted({c for c in categories if c}),
        "data_note": HISTORICAL_DATA_LABEL,
    }
