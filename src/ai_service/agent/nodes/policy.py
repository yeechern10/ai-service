"""Policy retrieval node: runs BEFORE the answer LLM so a low-similarity result
short-circuits to the honest fallback without any answer-model call (credibility gate).

With an optional `query_rewriter` (standalone rewrite / HyDE, see
agent/query_rewrite.py) the query is rewritten first; the gate then runs on the
retriever's query cosine as always. A HyDE passage only reorders candidates."""

import time
from dataclasses import asdict
from typing import Any

from ai_service.agent.query_rewrite import QueryRewriter
from ai_service.agent.state import AgentState, last_user_text
from ai_service.ops.events import record_event
from ai_service.rag.retriever import RetrievalResult, search_policy

RetrieverFn = Any  # callable: query str -> RetrievalResult


def make_retrieve_policy_node(
    retriever: RetrieverFn = search_policy, query_rewriter: QueryRewriter | None = None
):
    def retrieve_policy(state: AgentState, config=None) -> dict:
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        meta: dict = {}
        query, passage = last_user_text(state), None
        if query_rewriter is not None:
            started = time.perf_counter()
            rw = query_rewriter(state.get("messages", []))
            query, passage = rw.query, rw.hyde_passage
            # Rewritten text is deliberately not stored in ops events (user content).
            meta |= {
                "query_rewrite": rw.rewritten,
                "hyde": passage is not None,
                "rewrite_ms": int((time.perf_counter() - started) * 1000),
                "rewrite_llm_calls": rw.llm_calls,
                "rewrite_failures": rw.failures,
            }
        started = time.perf_counter()
        # Pass search_passage only when present so plain `retriever(query)` fakes keep working.
        result: RetrievalResult = (
            retriever(query, search_passage=passage) if passage else retriever(query)
        )
        retrieval_ms = int((time.perf_counter() - started) * 1000)
        record_event(
            "retrieval",
            thread_id=thread_id,
            node="retrieve_policy",
            retrieval_ms=retrieval_ms,
            meta={"below_threshold": result.below_threshold, "best_score": result.best_score, **meta},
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
