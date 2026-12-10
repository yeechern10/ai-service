"""Eval helpers for query rewriting: case -> messages -> (rewrite) -> ranked chunks.

Cases may carry a `history` list of {"role": "user"|"assistant", "content": ...}
turns before `query` (multi-turn set, evals/retrieval_multiturn.jsonl). Without
a rewriter, retrieval sees the latest query only, exactly as production does.
"""

import time
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ai_service.agent.query_rewrite import QueryRewriter, RewriteResult
from ai_service.config import Settings
from ai_service.evals.dataset import GOLD_DOC_IDS
from ai_service.rag.retriever import rank_chunks


def case_messages(case: dict) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    for turn in case.get("history", []):
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        msgs.append(cls(content=turn["content"]))
    msgs.append(HumanMessage(content=case["query"]))
    return msgs


@dataclass
class RankedCase:
    ranked: list[tuple[str | None, float]]
    rewrite: RewriteResult | None
    rewrite_ms: int
    retrieval_ms: int


def rank_case(case: dict, *, k: int, settings: Settings, rewriter: QueryRewriter | None) -> RankedCase:
    query, passage, rw, rewrite_ms = case["query"], None, None, 0
    if rewriter is not None:
        started = time.perf_counter()
        rw = rewriter(case_messages(case))
        rewrite_ms = int((time.perf_counter() - started) * 1000)
        query, passage = rw.query, rw.hyde_passage
    started = time.perf_counter()
    chunks = rank_chunks(query, k=k, doc_ids=GOLD_DOC_IDS, search_passage=passage, settings=settings)
    retrieval_ms = int((time.perf_counter() - started) * 1000)
    return RankedCase(
        ranked=[(c.clause_no, round(c.score, 4)) for c in chunks],
        rewrite=rw,
        rewrite_ms=rewrite_ms,
        retrieval_ms=retrieval_ms,
    )
