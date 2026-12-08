"""Refund execution integration tests against the real dockerized DB (app role).

Verifies the money-path guarantees end to end: idempotency, audit content, and
that olist.* is never modified.
"""

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import text

from ai_service.services.refunds import execute_simulated_refund

pytestmark = pytest.mark.integration


@pytest.fixture
def refund_params():
    return {
        "idempotency_key": uuid.uuid4().hex,
        "thread_id": "integration-test",
        "order_id": "d207cc272675637bfed0062edffd0818",
        "amount": 133.46,
        "payment_type": "credit_card",
        "eligibility_snapshot": {"decision": "eligible", "reason_code": "defective_or_damaged"},
        "policy_refs": ["2.1(b)", "6.2"],
        "confirmed_at": datetime.now(UTC),
    }


@pytest.fixture(autouse=True)
def cleanup(owner_engine, refund_params):
    yield
    with owner_engine.begin() as conn:  # ai_app has no DELETE; cleanup runs as owner
        conn.execute(
            text("DELETE FROM app.simulated_refunds WHERE idempotency_key = :k"),
            {"k": refund_params["idempotency_key"]},
        )


def test_double_execution_creates_exactly_one_row(app_engine, owner_engine, refund_params):
    first = execute_simulated_refund(**refund_params, engine=app_engine)
    assert first["status"] == "executed"

    second = execute_simulated_refund(**refund_params, engine=app_engine)
    assert second["status"] == "already_processed"
    assert second["refund_id"] == first["refund_id"]

    with owner_engine.connect() as conn:
        count = conn.execute(
            text("SELECT COUNT(*) FROM app.simulated_refunds WHERE idempotency_key = :k"),
            {"k": refund_params["idempotency_key"]},
        ).scalar_one()
    assert count == 1


def test_audit_record_carries_eligibility_and_refs(app_engine, owner_engine, refund_params):
    result = execute_simulated_refund(**refund_params, engine=app_engine)
    assert result["status"] == "executed"
    with owner_engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT status, amount, eligibility_snapshot->>'reason_code' AS reason,"
                " policy_refs FROM app.simulated_refunds WHERE id = :id"
            ),
            {"id": result["refund_id"]},
        ).mappings().one()
    assert row["status"] == "executed"
    assert float(row["amount"]) == 133.46
    assert row["reason"] == "defective_or_damaged"
    assert "2.1(b)" in row["policy_refs"]


def test_olist_tables_untouched_by_execution(app_engine, refund_params):
    execute_simulated_refund(**refund_params, engine=app_engine)
    with app_engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM olist.orders")).scalar_one() == 99_441
        assert conn.execute(text("SELECT COUNT(*) FROM olist.order_payments")).scalar_one() == 103_886
