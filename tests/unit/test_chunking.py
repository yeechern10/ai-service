"""Unit tests for the clause-aware policy chunker (pure, no DB/LLM)."""

from pathlib import Path

import pytest

from ai_service.rag.chunking import MAX_CHUNK_CHARS, parse_policy

POLICY_PATH = (
    Path(__file__).parents[2] / "data" / "policies" / "shopee-my-returns-refunds-policy-05112026.txt"
)
DOC_ID = "SRC-001"
DOC_TITLE = "Shopee Malaysia Refunds and Return Policy"


@pytest.fixture(scope="module")
def chunks():
    return parse_policy(POLICY_PATH.read_text(encoding="utf-8"), doc_id=DOC_ID, doc_title=DOC_TITLE)


def test_all_sections_present(chunks):
    clauses = {c.clause_no for c in chunks}
    for section in range(1, 10):
        found = any(
            c == str(section) or c.startswith(f"{section}.") or c.startswith(f"{section}(")
            for c in clauses
        )
        assert found, section


def test_clause_21_eligibility_list_intact(chunks):
    joined = "\n".join(c.content for c in chunks if c.clause_no.startswith("2.1"))
    assert "a) The Item has not been received" in joined
    assert "l) Empty / suspicious parcels" in joined
    assert "located in Malaysia" in joined  # Malaysia-only qualifier stays with 2.1
    assert "Counterfeit item return policy" in joined  # footnotes stay with 2.1


def test_lettered_items_become_individually_citable_chunks(chunks):
    item_b = [c for c in chunks if c.clause_no == "2.1(b)"]
    assert len(item_b) == 1
    assert "defective and/or damaged" in item_b[0].content
    assert "following circumstances" in item_b[0].content  # framing intro carried in
    item_l = [c for c in chunks if c.clause_no == "2.1(l)"]
    assert len(item_l) == 1
    assert "Empty / suspicious parcels" in item_l[0].content
    # framing-only chunk keeps the clause-level qualifiers
    framing = [c for c in chunks if c.clause_no == "2.1"]
    assert framing and "located in Malaysia" in framing[0].content


def test_every_chunk_self_contained(chunks):
    for c in chunks:
        assert c.content.startswith(f"{DOC_TITLE} — Clause {c.clause_no}: ")
        assert len(c.content_hash) == 64


def test_clause_7_without_subclauses(chunks):
    c7 = [c for c in chunks if c.clause_no.startswith("7")]
    assert c7, "section 7 has no 7.x sub-clauses; content must attach to clause 7"
    joined = "\n".join(c.content for c in c7)
    assert "Seller will bear" in joined


def test_clause_81_refund_methods(chunks):
    joined = "\n".join(c.content for c in chunks if c.clause_no.startswith("8.1"))
    assert "Original Payment Method" in joined


def test_last_updated_excluded(chunks):
    assert all("Last updated" not in c.content for c in chunks)


def test_chunk_size_bound(chunks):
    # prefix + repeated intro overhead is bounded (~title + clause + 200-char intro)
    slack = len(DOC_TITLE) + 30 + 210
    assert all(len(c.content) <= MAX_CHUNK_CHARS + slack for c in chunks)


def test_deterministic_reparse():
    text = POLICY_PATH.read_text(encoding="utf-8")
    first = parse_policy(text, doc_id=DOC_ID, doc_title=DOC_TITLE)
    second = parse_policy(text, doc_id=DOC_ID, doc_title=DOC_TITLE)
    assert first == second


def test_reasonable_chunk_count(chunks):
    assert 20 <= len(chunks) <= 60  # item-level chunks (2.1(a)-(l) etc.) grow the count
