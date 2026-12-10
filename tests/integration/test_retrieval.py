"""Retrieval integration tests: real pgvector + embedding model + ingested SRC-001.

Every test runs under both strategies (naive and hybrid). Skipped automatically
when the DB is down (conftest) or the policy is not ingested.
"""

import pytest
from sqlalchemy import text

from ai_service.config import get_settings
from ai_service.db.engine import get_owner_engine
from ai_service.rag.retriever import rank_chunks, search_policy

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


@pytest.fixture(params=["naive rag", "hybrid rag"])
def settings(request):
    return get_settings().model_copy(update={"rag_strategy": request.param})


def test_damaged_item_query_hits_clause_21(settings):
    result = search_policy("my item arrived damaged, can I get a refund?", settings=settings)
    assert not result.below_threshold
    clause = result.chunks[0].clause_no
    assert clause is not None and clause.startswith("2.1")
    assert result.chunks[0].citation.startswith("[SRC-001 §2.1")
    assert result.chunks[0].jurisdiction == "Shopee Malaysia"


def test_nonsense_query_falls_below_threshold(settings):
    result = search_policy("what is the airspeed velocity of an unladen swallow?", settings=settings)
    assert result.below_threshold
    assert result.chunks == []


def test_shipping_fee_query_hits_clause_7(settings):
    result = search_policy("who pays the return shipping fee?", settings=settings)
    assert not result.below_threshold
    assert any(c.clause_no is not None and c.clause_no.startswith("7") for c in result.chunks)


def test_hybrid_ranking_carries_cosine_and_fused_scores():
    s = get_settings().model_copy(update={"rag_strategy": "hybrid rag"})
    chunks = rank_chunks("return shipping fee", k=5, settings=s)
    assert len(chunks) == 5
    assert all(c.fused_score is not None and c.id for c in chunks)
    assert all(-1.0 <= c.score <= 1.0 for c in chunks)  # cosine, not RRF
    fused = [c.fused_score or 0.0 for c in chunks]
    assert fused == sorted(fused, reverse=True)
