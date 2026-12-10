"""Policy search tool exposed to the agent (thin wrapper over rag.retriever)."""

from typing import Any

from langchain_core.tools import tool

from ai_service.logging import get_logger
from ai_service.rag import retriever as retriever_module

log = get_logger("tools.policy")


@tool
def search_policy(query: str) -> dict[str, Any]:
    """Search the demo policy knowledge base: Shopee Malaysia platform policies
    (refunds & returns SRC-001, terms of service, privacy, prohibited items, vouchers,
    and others) — a demonstration reference, not Olist seller policy.

    Returns matching excerpts with citations like [SRC-001 §2.1]. If nothing is
    relevant enough, returns below_threshold=true and the model must say it has
    no policy basis instead of improvising.
    """
    try:
        result = retriever_module.search_policy(query)
    except Exception:
        log.exception("policy_search_failed")
        return {"results": [], "error": "temporarily_unavailable"}
    if result.below_threshold:
        return {"results": [], "below_threshold": True}
    return {
        "results": [
            {
                "citation": c.citation,
                "doc_title": c.doc_title,
                "jurisdiction": c.jurisdiction,
                "content": c.content,
                "score": round(c.score, 3),
            }
            for c in result.chunks
        ]
    }
