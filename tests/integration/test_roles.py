"""Role privilege integration tests: the app role must be read-only on olist.* (PRD §8)."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

pytestmark = pytest.mark.integration


def test_app_role_can_select_olist(app_engine):
    with app_engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM olist.orders")).scalar_one()
    assert count >= 0


def test_app_role_cannot_insert_olist(app_engine):
    with pytest.raises(ProgrammingError, match="permission denied"), app_engine.begin() as conn:
        conn.execute(
            text("INSERT INTO olist.orders (order_id, customer_id, order_status) VALUES (:o, :c, 'test')"),
            {"o": "x" * 32, "c": "y" * 32},
        )


def test_app_role_cannot_delete_app_schema(app_engine):
    with pytest.raises(ProgrammingError, match="permission denied"), app_engine.begin() as conn:
        conn.execute(text("DELETE FROM app.demo_order_aliases WHERE false"))


def test_demo_alias_resolves_to_real_order(owner_engine):
    """ORD-1024 must map to an existing delivered Olist order (run seed_demo.py first)."""
    with owner_engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT a.alias, o.order_status
                FROM app.demo_order_aliases a
                JOIN olist.orders o ON o.order_id = a.order_id
                WHERE a.alias = 'ORD-1024'
                """),
        ).one_or_none()
    if row is None:
        pytest.skip("demo alias not seeded — run scripts/seed_demo.py")
    assert row.order_status == "delivered"
