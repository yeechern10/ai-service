"""Seed demo fixtures: stable order aliases mapped to real Olist orders.

- ORD-1024: EARLIEST delivered single-item credit_card order — far outside the
  demo refund window, so it demonstrates the needs-human path.
- ORD-2048: LATEST delivered single-item credit_card order — inside the demo
  window (the demo clock anchors to the dataset's newest delivery), so it
  demonstrates the full confirm -> simulated-refund happy path.

Both picks are deterministic and reproducible after any re-ingest.

Usage:
    uv run python scripts/seed_demo.py [--alias ORD-1024 --order-id <olist_order_id>]
"""

import argparse
import sys

from sqlalchemy import text

from ai_service.db.engine import make_owner_engine
from ai_service.db.models import create_app_tables
from ai_service.logging import configure_logging, get_logger

# direction ASC = earliest delivery (ORD-1024), DESC = latest (ORD-2048)
PICK_ORDER_SQL = """
    SELECT o.order_id
    FROM olist.orders o
    JOIN olist.order_items i ON i.order_id = o.order_id
    JOIN olist.order_payments p ON p.order_id = o.order_id
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
    GROUP BY o.order_id, o.order_delivered_customer_date
    HAVING COUNT(DISTINCT i.order_item_id) = 1
       AND COUNT(DISTINCT p.payment_sequential) = 1
       AND MAX(p.payment_type) = 'credit_card'
    ORDER BY o.order_delivered_customer_date {direction}
    LIMIT 1
"""

DEFAULT_FIXTURES = [
    ("ORD-1024", "ASC", "Demo fixture: earliest delivered order (needs-human refund path)"),
    ("ORD-2048", "DESC", "Demo fixture: latest delivered order (eligible refund happy path)"),
]

UPSERT_ALIAS_SQL = text("""
    INSERT INTO app.demo_order_aliases (alias, order_id, note)
    VALUES (:alias, :order_id, :note)
    ON CONFLICT (alias) DO UPDATE SET order_id = EXCLUDED.order_id, note = EXCLUDED.note
""")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default=None, help="Seed a single alias with an explicit order id")
    parser.add_argument("--order-id", default=None, help="Olist order_id for --alias")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("seed_demo")
    engine = make_owner_engine()
    create_app_tables(engine)

    with engine.begin() as conn:
        if args.alias and args.order_id:
            fixtures = [(args.alias, None, "Demo fixture: manually pinned")]
        elif args.alias or args.order_id:
            log.error("alias_and_order_id_go_together")
            return 1
        else:
            fixtures = DEFAULT_FIXTURES

        for alias, direction, note in fixtures:
            if direction is None:
                order_id = args.order_id
                exists = conn.execute(
                    text("SELECT 1 FROM olist.orders WHERE order_id = :oid"), {"oid": order_id}
                ).scalar_one_or_none()
                if not exists:
                    log.error("order_not_in_olist", order_id=order_id)
                    return 1
            else:
                order_id = conn.execute(text(PICK_ORDER_SQL.format(direction=direction))).scalar_one_or_none()
                if order_id is None:
                    log.error("no_suitable_order_found", hint="run scripts/ingest_olist.py first")
                    return 1
            conn.execute(UPSERT_ALIAS_SQL, {"alias": alias, "order_id": order_id, "note": note})
            log.info("demo_alias_seeded", alias=alias, order_id=order_id)
            print(f"{alias} -> {order_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
