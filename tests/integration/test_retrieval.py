"""Retrieval integration tests: real pgvector + embedding model + ingested policies.

Refund-clause checks use search_refund_policy (SRC-001 only, as the refund flow
does); policy Q&A search_policy spans every ingested policy.

Skipped automatically when the DB is down (conftest) or the policy is not ingested.
"""

import pytest
from sqlalchemy import text

from ai_service.db.engine import get_owner_engine
from ai_service.rag.retriever import search_policy, search_refund_policy

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", autouse=True)
def require_ingested_policy():
    engine = get_owner_engine()
    with engine.connect() as conn:
        count = conn.execute(
            text("SELECT COUNT(*) FROM app.knowledge_chunks WHERE doc_id = 'SRC-001'")
        ).scalar_one()
    if count == 0:
        pytest.skip("SRC-001 not ingested — run scripts/ingest_policy.py")


def test_damaged_item_query_hits_clause_21():
    result = search_refund_policy("my item arrived damaged, can I get a refund?")
    assert not result.below_threshold
    clause = result.chunks[0].clause_no
    assert clause is not None and clause.startswith("2.1")
    assert result.chunks[0].citation.startswith("[SRC-001 §2.1")
    assert result.chunks[0].jurisdiction == "Shopee Malaysia"


def test_nonsense_query_falls_below_threshold():
    result = search_policy("what is the airspeed velocity of an unladen swallow?")
    assert result.below_threshold
    assert result.chunks == []


def test_shipping_fee_query_hits_clause_7():
    result = search_refund_policy("who pays the return shipping fee?")
    assert not result.below_threshold
    assert any(c.clause_no is not None and c.clause_no.startswith("7") for c in result.chunks)


def _ingested(doc_id: str) -> bool:
    with get_owner_engine().connect() as conn:
        return (
            conn.execute(
                text("SELECT COUNT(*) FROM app.knowledge_chunks WHERE doc_id = :d"), {"d": doc_id}
            ).scalar_one()
            > 0
        )


def test_policy_qa_search_reaches_other_policies():
    if not _ingested("SRC-005"):
        pytest.skip("SRC-005 not ingested — run scripts/ingest_policy.py")
    result = search_policy("am I allowed to sell used cosmetics on Shopee?")
    assert not result.below_threshold
    assert result.chunks[0].doc_id == "SRC-005"  # Prohibited and Restricted Items Policy


def test_refund_search_never_leaves_src001():
    result = search_refund_policy("am I allowed to sell used cosmetics on Shopee?")
    assert all(c.doc_id == "SRC-001" for c in result.chunks)
