"""Policy Q&A spans every registered policy; the refund workflow stays on SRC-001."""

import inspect

from ai_service.agent.graph import build_graph
from ai_service.agent.prompts import POLICY_ANSWER_INSTRUCTIONS, policy_attribution
from ai_service.rag import retriever as retriever_module
from ai_service.rag.retriever import REFUND_POLICY_DOC_IDS, RetrievalResult, search_refund_policy


def test_refund_retriever_is_limited_to_src001(monkeypatch):
    calls = []

    def fake_search_policy(query, **kwargs):
        calls.append(kwargs)
        return RetrievalResult(chunks=[], best_score=None, below_threshold=True)

    monkeypatch.setattr(retriever_module, "search_policy", fake_search_policy)
    search_refund_policy("item arrived damaged")
    assert REFUND_POLICY_DOC_IDS == ("SRC-001",)
    assert calls[0]["doc_ids"] == ("SRC-001",)


def test_build_graph_defaults():
    params = inspect.signature(build_graph).parameters
    assert params["retriever"].default is retriever_module.search_policy  # all policies
    assert params["refund_retriever"].default is retriever_module.search_refund_policy


def test_attribution_single_src001_keeps_original_wording():
    chunk = {"doc_id": "SRC-001", "doc_title": "Shopee Malaysia Refunds and Return Policy"}
    assert policy_attribution([chunk, chunk]) == (
        "Reference: Shopee Malaysia Refunds and Return Policy [SRC-001], shown for "
        "demonstration — it is not Olist seller policy."
    )


def test_attribution_names_every_retrieved_document_once_in_order():
    items = {"doc_id": "SRC-005", "doc_title": "Shopee Malaysia Prohibited and Restricted Items Policy"}
    tos = {"doc_id": "SRC-002", "doc_title": "Shopee Malaysia Terms of Service"}
    assert policy_attribution([items, tos, items]) == (
        "Reference: Shopee Malaysia Prohibited and Restricted Items Policy [SRC-005]; "
        "Shopee Malaysia Terms of Service [SRC-002], shown for demonstration — "
        "they are not Olist seller policy."
    )


def test_answer_instructions_take_attribution_and_excerpts():
    text = POLICY_ANSWER_INSTRUCTIONS.format(attribution="ATTR-LINE", excerpts="EXCERPTS {not a field}")
    assert "ATTR-LINE" in text and "EXCERPTS {not a field}" in text
