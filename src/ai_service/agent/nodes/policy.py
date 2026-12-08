"""Policy retrieval node: runs BEFORE the answer LLM so a low-similarity result
short-circuits to the honest fallback without any model call (credibility gate)."""

import time
from dataclasses import asdict
from typing import Any

from ai_service.agent.state import AgentState, last_user_text
from ai_service.ops.events import record_event
from ai_service.rag.retriever import RetrievalResult, search_policy

RetrieverFn = Any  # callable: query str -> RetrievalResult


def make_retrieve_policy_node(retriever: RetrieverFn = search_policy):
    def retrieve_policy(state: AgentState, config=None) -> dict:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        started = time.perf_counter()
        result: RetrievalResult = retriever(last_user_text(state))
        retrieval_ms = int((time.perf_counter() - started) * 1000)
        record_event(
            "retrieval",
            thread_id=thread_id,
            node="retrieve_policy",
            retrieval_ms=retrieval_ms,
            meta={"below_threshold": result.below_threshold, "best_score": result.best_score},
        )
        if result.below_threshold:
            return {
                "retrieved": [],
                "sources_panel": [],
                "error": {
                    "kind": "low_confidence",
                    "detail_safe": "No policy excerpt cleared the similarity threshold "
                    f"(best={result.best_score})",
                },
            }
        return {
            "retrieved": [asdict(c) for c in result.chunks],
            "sources_panel": [
                {
                    "citation": c.citation,
                    "doc_title": c.doc_title,
                    "jurisdiction": c.jurisdiction,
                    "clause_no": c.clause_no,
                    "section_title": c.section_title,
                    "score": round(c.score, 3),
                }
                for c in result.chunks
            ],
            "error": None,
        }

    return retrieve_policy
