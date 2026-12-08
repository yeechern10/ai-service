"""Policy retrieval node: runs BEFORE the answer LLM so a low-similarity result
short-circuits to the honest fallback without any model call (credibility gate)."""

from dataclasses import asdict
from typing import Any

from ai_service.agent.state import AgentState, last_user_text
from ai_service.rag.retriever import RetrievalResult, search_policy

RetrieverFn = Any  # callable: query str -> RetrievalResult


def make_retrieve_policy_node(retriever: RetrieverFn = search_policy):
    def retrieve_policy(state: AgentState) -> dict:
        result: RetrievalResult = retriever(last_user_text(state))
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
