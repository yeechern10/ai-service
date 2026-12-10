"""Retrieval integration tests: real pgvector + embedding model + ingested policies.

Refund-clause checks use search_refund_policy (SRC-001 only, as the refund flow
does); policy Q&A search_policy spans every ingested policy.

Every test runs under both strategies (naive and hybrid). Skipped automatically
when the DB is down (conftest) or the policy is not ingested.
"""

import pytest
from sqlalchemy import text

from ai_service.config import get_settings
from ai_service.db.engine import get_owner_engine
from ai_service.rag.retriever import rank_chunks, search_policy, search_refund_policy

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


def _ingested(doc_id: str) -> bool:
    with get_owner_engine().connect() as conn:
        return (
            conn.execute(
                text("SELECT COUNT(*) FROM app.knowledge_chunks WHERE doc_id = :d"), {"d": doc_id}
            ).scalar_one()
            > 0
        )


def test_damaged_item_query_hits_clause_21(settings):
    result = search_refund_policy("my item arrived damaged, can I get a refund?", settings=settings)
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
    result = search_refund_policy("who pays the return shipping fee?", settings=settings)
    assert not result.below_threshold
    assert any(c.clause_no is not None and c.clause_no.startswith("7") for c in result.chunks)


def test_policy_qa_search_reaches_other_policies(settings):
    if not _ingested("SRC-005"):
        pytest.skip("SRC-005 not ingested — run scripts/ingest_policy.py")
    result = search_policy("am I allowed to sell used cosmetics on Shopee?", settings=settings)
    assert not result.below_threshold
    assert result.chunks[0].doc_id == "SRC-005"  # Prohibited and Restricted Items Policy


def test_refund_search_never_leaves_src001(settings):
    result = search_refund_policy("am I allowed to sell used cosmetics on Shopee?", settings=settings)
    assert all(c.doc_id == "SRC-001" for c in result.chunks)


def test_hybrid_ranking_carries_cosine_and_fused_scores():
    s = get_settings().model_copy(update={"rag_strategy": "hybrid rag"})
    chunks = rank_chunks("return shipping fee", k=5, doc_ids=("SRC-001",), settings=s)
    assert len(chunks) == 5
    assert all(c.fused_score is not None and c.id for c in chunks)
    assert all(c.doc_id == "SRC-001" for c in chunks)  # BM25 candidates respect doc_ids too
    assert all(-1.0 <= c.score <= 1.0 for c in chunks)  # cosine, not RRF
    fused = [c.fused_score or 0.0 for c in chunks]
    assert fused == sorted(fused, reverse=True)


# --- HyDE: the passage orders candidates, the query alone is gated --------------

ON_TOPIC_PASSAGE = (
    "Where the Seller delivered a damaged, faulty, incomplete or wrong Item, the Seller "
    "will bear the Buyer's forward and return shipping fees."
)


def _key(c):
    return (c.doc_id, c.clause_no, c.content)


def test_search_passage_keeps_query_cosine_as_score(settings):
    query = "who pays to send a damaged item back?"
    baseline = {_key(c): c.score for c in rank_chunks(query, k=200, doc_ids=("SRC-001",), settings=settings)}
    with_passage = rank_chunks(
        query, k=5, doc_ids=("SRC-001",), search_passage=ON_TOPIC_PASSAGE, settings=settings
    )
    assert with_passage
    for c in with_passage:
        assert c.score == pytest.approx(baseline[_key(c)], abs=1e-5)


def test_on_topic_passage_cannot_carry_nonsense_query_through_gate(settings):
    """HyDE-only: a generated policy-like passage must never satisfy the gate by itself."""
    query = "what is the airspeed velocity of an unladen swallow?"
    chunks = rank_chunks(query, k=5, doc_ids=("SRC-001",), search_passage=ON_TOPIC_PASSAGE, settings=settings)
    if settings.rag_strategy == "naive rag":
        # the passage really drives the order: shipping-fee clause 7 ranks first
        assert chunks[0].clause_no is not None and chunks[0].clause_no.startswith("7")
    result = search_policy(query, search_passage=ON_TOPIC_PASSAGE, settings=settings)
    assert result.below_threshold
    assert result.chunks == []
