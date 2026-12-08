"""Seed demo fixtures: the ORD-1024 alias -> a deterministic real Olist order.

Selection is reproducible: earliest delivered order (by purchase timestamp) with
exactly one item, one credit_card payment, and a recorded customer delivery date.
Override with --order-id to pin a specific Olist order instead.

Usage:
    uv run python scripts/seed_demo.py [--order-id <olist_order_id>]
"""

import argparse
import sys

from sqlalchemy import text

from ai_service.db.engine import make_owner_engine
from ai_service.db.models import create_app_tables
from ai_service.logging import configure_logging, get_logger

DEMO_ALIAS = "ORD-1024"

PICK_ORDER_SQL = text("""
    SELECT o.order_id
    FROM olist.orders o
    JOIN olist.order_items i ON i.order_id = o.order_id
    JOIN olist.order_payments p ON p.order_id = o.order_id
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
    GROUP BY o.order_id, o.order_purchase_timestamp
    HAVING COUNT(DISTINCT i.order_item_id) = 1
       AND COUNT(DISTINCT p.payment_sequential) = 1
       AND MAX(p.payment_type) = 'credit_card'
    ORDER BY o.order_purchase_timestamp
    LIMIT 1
""")

UPSERT_ALIAS_SQL = text("""
    INSERT INTO app.demo_order_aliases (alias, order_id, note)
    VALUES (:alias, :order_id, :note)
    ON CONFLICT (alias) DO UPDATE SET order_id = EXCLUDED.order_id, note = EXCLUDED.note
""")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order-id", default=None, help="Pin the alias to a specific Olist order_id")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("seed_demo")
    engine = make_owner_engine()
    create_app_tables(engine)

    with engine.begin() as conn:
        order_id = args.order_id
        if order_id is None:
            order_id = conn.execute(PICK_ORDER_SQL).scalar_one_or_none()
            if order_id is None:
                log.error("no_suitable_order_found", hint="run scripts/ingest_olist.py first")
                return 1
        else:
            exists = conn.execute(
                text("SELECT 1 FROM olist.orders WHERE order_id = :oid"), {"oid": order_id}
            ).scalar_one_or_none()
            if not exists:
                log.error("order_not_in_olist", order_id=order_id)
                return 1

        conn.execute(
            UPSERT_ALIAS_SQL,
            {
                "alias": DEMO_ALIAS,
                "order_id": order_id,
                "note": "Demo fixture: seeded by scripts/seed_demo.py",
            },
        )

    log.info("demo_alias_seeded", alias=DEMO_ALIAS, order_id=order_id)
    print(f"{DEMO_ALIAS} -> {order_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
