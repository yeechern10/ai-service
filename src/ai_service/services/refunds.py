"""Simulated refund execution.

Writes an audit row to app.simulated_refunds and NOTHING else: no olist.* tables
are touched and no payment API is called — ever. Idempotent by design:

    idempotency_key = sha256(order_id | reason_code)   (generated pre-interrupt)
    INSERT ... ON CONFLICT (idempotency_key) DO NOTHING

so a double confirmation, a retry, or a resumed interrupt can never create a
second record for the same request.
"""

import json
from datetime import datetime
from typing import Any

from sqlalchemy import Engine, text

from ai_service.db.engine import get_app_engine

INSERT_SQL = text("""
    INSERT INTO app.simulated_refunds
        (idempotency_key, thread_id, order_id, order_item_id, amount, payment_type,
         status, eligibility_snapshot, policy_refs, confirmed_at)
    VALUES (:key, :thread_id, :order_id, :order_item_id, :amount, :payment_type,
            'executed', CAST(:eligibility AS jsonb), CAST(:refs AS jsonb), CAST(:confirmed_at AS timestamptz))
    ON CONFLICT (idempotency_key) DO NOTHING
    RETURNING id, executed_at
""")

FETCH_SQL = text("SELECT id, executed_at FROM app.simulated_refunds WHERE idempotency_key = :key")


def execute_simulated_refund(
    *,
    idempotency_key: str,
    thread_id: str | None,
    order_id: str,
    amount: float,
    payment_type: str | None,
    eligibility_snapshot: dict,
    policy_refs: list[str],
    confirmed_at: datetime,
    order_item_id: int | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Record a simulated refund. Second call with the same key -> already_processed."""
    eng = engine or get_app_engine()
    params = {
        "key": idempotency_key,
        "thread_id": thread_id,
        "order_id": order_id,
        "order_item_id": order_item_id,
        "amount": amount,
        "payment_type": payment_type,
        "eligibility": json.dumps(eligibility_snapshot),
        "refs": json.dumps(policy_refs),
        "confirmed_at": confirmed_at.isoformat(),
    }
    with eng.begin() as conn:
        row = conn.execute(INSERT_SQL, params).one_or_none()
        if row is not None:
            return {
                "status": "executed",
                "refund_id": str(row.id),
                "executed_at": row.executed_at.isoformat(),
            }
        existing = conn.execute(FETCH_SQL, {"key": idempotency_key}).one()
        return {
            "status": "already_processed",
            "refund_id": str(existing.id),
            "executed_at": existing.executed_at.isoformat(),
        }
