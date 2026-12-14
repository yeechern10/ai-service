"""Policy retrieval over app.knowledge_chunks with a similarity gate.

Two strategies (settings.rag_strategy):
- "naive rag":  pgvector cosine top-k.
- "hybrid rag": in-process Okapi BM25 + pgvector cosine, fused with Reciprocal
  Rank Fusion. Chunks are returned in fused order but `score` is ALWAYS the
  cosine similarity, so the credibility gate keeps one meaning across strategies.

Optional HyDE (`search_passage`): candidates are ORDERED by the passage's
embedding, but `score` stays the cosine against the query, so model-written
text can never satisfy the gate on its own.

If nothing clears SIMILARITY_THRESHOLD (per settings.gate_mode), the caller gets
below_threshold=True and must fall back honestly ("no reliable policy basis")
instead of letting the LLM improvise (PRD 6.2 credibility gate).

Policy Q&A searches every active document; the refund workflow is limited to
the refunds policy (REFUND_POLICY_DOC_IDS) via search_refund_policy. Both
strategies honour `doc_ids`.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, bindparam, text

from ai_service.config import Settings, get_settings
from ai_service.db.engine import get_app_engine
from ai_service.db.models import EMBEDDING_DIM
from ai_service.rag.bm25 import BM25Index
from ai_service.rag.embeddings import embed_passages, embed_query
from ai_service.rag.rerank import rerank

# The refund workflow (eligibility, citations, templated text) is built on the
# refunds policy alone; it must never ground on another document.
REFUND_POLICY_DOC_IDS: tuple[str, ...] = ("SRC-001",)


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    doc_title: str
    jurisdiction: str | None
    clause_no: str | None
    section_title: str | None
    content: str
    score: float  # cosine similarity, whatever the strategy
    id: str | None = None
    fused_score: float | None = None  # RRF score (hybrid only)

    @property
    def citation(self) -> str:
        return f"[{self.doc_id} §{self.clause_no}]" if self.clause_no else f"[{self.doc_id}]"


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]  # only chunks that passed the gate
    best_score: float | None
    below_threshold: bool


GateMode = Literal["per_chunk", "query"]

_QUERY = """
    SELECT c.doc_id, d.title AS doc_title, d.jurisdiction,
           c.clause_no, c.section_title, c.content,
           1 - (c.embedding <=> :qvec) AS score
    FROM app.knowledge_chunks c
    JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'active'{doc_filter}
    ORDER BY c.embedding <=> :svec
    LIMIT :k
"""
# :qvec scores (gate), :svec ranks. They are the same vector unless HyDE is on.
_QVEC = bindparam("qvec", type_=Vector(EMBEDDING_DIM))
_SVEC = bindparam("svec", type_=Vector(EMBEDDING_DIM))
QUERY_SQL = text(_QUERY.format(doc_filter="")).bindparams(_QVEC, _SVEC)
QUERY_SQL_DOCS = text(_QUERY.format(doc_filter=" AND c.doc_id = ANY(:doc_ids)")).bindparams(_QVEC, _SVEC)

# Vector top-n candidates plus the BM25 candidates, each with its cosine score
# (against :qvec) and its ranking similarity (against :svec).
# :doc_ids NULL searches every active document.
HYBRID_SQL = text("""
    WITH vec AS (
        SELECT c.id
        FROM app.knowledge_chunks c
        JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
        WHERE d.status = 'active'
          AND (CAST(:doc_ids AS text[]) IS NULL OR c.doc_id = ANY(CAST(:doc_ids AS text[])))
        ORDER BY c.embedding <=> :svec
        LIMIT :n
    )
    SELECT c.id::text AS id,
           c.doc_id, d.title AS doc_title, d.jurisdiction, c.clause_no, c.section_title, c.content,
           1 - (c.embedding <=> :qvec) AS score,
           1 - (c.embedding <=> :svec) AS rank_score
    FROM app.knowledge_chunks c
    JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'active'
      AND (CAST(:doc_ids AS text[]) IS NULL OR c.doc_id = ANY(CAST(:doc_ids AS text[])))
      AND (c.id IN (SELECT id FROM vec) OR c.id = ANY(CAST(:bm25_ids AS uuid[])))
""").bindparams(_QVEC, _SVEC)

CORPUS_FINGERPRINT_SQL = text("""
    SELECT md5(COALESCE(string_agg(c.id::text || ':' || c.content_hash, ',' ORDER BY c.id), ''))
    FROM app.knowledge_chunks c
    JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'active'
""")

CORPUS_SQL = text("""
    SELECT c.id::text AS id, c.doc_id, c.content
    FROM app.knowledge_chunks c
    JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'active'
    ORDER BY c.id
""")


def rrf_fuse(
    rank_lists: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Weighted Reciprocal Rank Fusion: score(id) = sum over lists of w / (k + rank).

    `weights` defaults to 1.0 per list (plain RRF). A weight of 0 still lets the
    list contribute candidates (score 0) but never changes the order between
    candidates the other lists ranked.
    Best first; ties broken by best single-list rank, then id (deterministic).
    """
    if weights is None:
        weights = [1.0] * len(rank_lists)
    if len(weights) != len(rank_lists):
        raise ValueError("weights must match rank_lists")
    if any(w < 0 for w in weights):
        raise ValueError("RRF weights must be >= 0")
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ids, w in zip(rank_lists, weights, strict=True):
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
            best_rank[doc_id] = min(best_rank.get(doc_id, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))


@dataclass(frozen=True)
class _Corpus:
    fingerprint: str
    ids: list[str]  # chunk id per index position
    doc_ids: list[str]  # document id per index position
    index: BM25Index


# BM25 index per (engine url, k1, b) over ALL active chunks (one IDF for the
# whole knowledge base), rebuilt when the corpus changes (fingerprint over chunk
# ids + content hashes), e.g. after a re-ingest. doc_ids filters at query time.
_bm25_cache: dict[tuple, _Corpus] = {}
_bm25_lock = threading.Lock()


def clear_bm25_cache() -> None:
    with _bm25_lock:
        _bm25_cache.clear()


def _bm25_corpus(conn, engine: Engine, s: Settings) -> _Corpus:
    key = (str(engine.url), s.bm25_k1, s.bm25_b)
    fingerprint = conn.execute(CORPUS_FINGERPRINT_SQL).scalar_one()
    with _bm25_lock:
        cached = _bm25_cache.get(key)
        if cached and cached.fingerprint == fingerprint:
            return cached
    rows = conn.execute(CORPUS_SQL).mappings().all()
    corpus = _Corpus(
        fingerprint=fingerprint,
        ids=[r["id"] for r in rows],
        doc_ids=[r["doc_id"] for r in rows],
        index=BM25Index([r["content"] for r in rows], k1=s.bm25_k1, b=s.bm25_b),
    )
    with _bm25_lock:
        _bm25_cache[key] = corpus
    return corpus


def _to_chunk(row, **extra) -> RetrievedChunk:
    fields = {c: row[c] for c in row if c not in ("score", "id", "rank_score")}
    return RetrievedChunk(score=float(row["score"]), **fields, **extra)


def _rank_naive(conn, vec, svec, k: int, doc_ids: Sequence[str] | None) -> list[RetrievedChunk]:
    if doc_ids is None:
        sql, params = QUERY_SQL, {"qvec": vec, "svec": svec, "k": k}
    else:
        sql, params = QUERY_SQL_DOCS, {"qvec": vec, "svec": svec, "k": k, "doc_ids": list(doc_ids)}
    rows = conn.execute(sql, params).mappings().all()
    return [_to_chunk(r) for r in rows]


def _rank_hybrid(
    conn, engine: Engine, query: str, vec, svec, k: int, doc_ids: Sequence[str] | None, s: Settings
) -> list[RetrievedChunk]:
    n = max(s.hybrid_candidates, k)
    corpus = _bm25_corpus(conn, engine, s)
    allowed = None
    if doc_ids is not None:
        wanted = set(doc_ids)
        allowed = {i for i, d in enumerate(corpus.doc_ids) if d in wanted}
    bm25_ids = [corpus.ids[i] for i, _ in corpus.index.top(query, n, allowed=allowed)]
    params = {
        "qvec": vec, "svec": svec, "n": n, "bm25_ids": bm25_ids,
        "doc_ids": list(doc_ids) if doc_ids is not None else None,
    }
    rows = conn.execute(HYBRID_SQL, params).mappings().all()
    by_id = {r["id"]: r for r in rows}
    vector_ids = [r["id"] for r in sorted(rows, key=lambda r: -float(r["rank_score"]))][:n]
    bm25_ids = [i for i in bm25_ids if i in by_id]  # drop chunks deactivated since indexing
    fused = rrf_fuse(
        [vector_ids, bm25_ids], k=s.rrf_k, weights=[s.rrf_vector_weight, s.rrf_bm25_weight]
    )[:k]
    return [_to_chunk(by_id[i], id=i, fused_score=f) for i, f in fused]


def rank_chunks(
    query: str,
    *,
    k: int,
    doc_ids: Sequence[str] | None = None,
    search_passage: str | None = None,
    settings: Settings | None = None,
    engine: Engine | None = None,
) -> list[RetrievedChunk]:
    """Top-k chunks in the configured strategy's order, with NO threshold applied.

    `doc_ids` limits the search to those documents; None searches every active one.
    `search_passage` (HyDE) is embedded as a passage and used only to ORDER the
    vector candidates; BM25 still matches `query`. `score` is always the cosine
    against `query`, in both strategies. The eval harness ranks once at a large k
    and derives every (top_k, threshold) combination offline.
    """
    s = settings or get_settings()
    eng = engine or get_app_engine()
    vec = embed_query(query, s)
    svec = embed_passages([search_passage])[0] if search_passage else vec
    n = max(s.rerank_candidates, k) if s.rerank_model else k
    with eng.connect() as conn:
        if s.rag_strategy == "hybrid rag":
            chunks = _rank_hybrid(conn, eng, query, vec, svec, n, doc_ids, s)
        else:
            chunks = _rank_naive(conn, vec, svec, n, doc_ids)
    if s.rerank_model:
        chunks = rerank(query, chunks, s.rerank_model, k)
    return chunks


def apply_gate(chunks: list[RetrievedChunk], threshold: float, mode: GateMode) -> list[RetrievedChunk]:
    """per_chunk: keep chunks with cosine >= threshold (order preserved).
    query: keep all chunks if the best cosine >= threshold, else none."""
    if mode == "query":
        return list(chunks) if any(c.score >= threshold for c in chunks) else []
    return [c for c in chunks if c.score >= threshold]


def search_policy(
    query: str,
    *,
    doc_ids: Sequence[str] | None = None,
    search_passage: str | None = None,
    settings: Settings | None = None,
    engine: Engine | None = None,
) -> RetrievalResult:
    s = settings or get_settings()
    chunks = rank_chunks(
        query, k=s.retrieval_top_k, doc_ids=doc_ids, search_passage=search_passage,
        settings=s, engine=engine,
    )
    best = max((c.score for c in chunks), default=None)
    passing = apply_gate(chunks, s.similarity_threshold, s.gate_mode)
    return RetrievalResult(chunks=passing, best_score=best, below_threshold=not passing)


def search_refund_policy(
    query: str, *, settings: Settings | None = None, engine: Engine | None = None
) -> RetrievalResult:
    """search_policy limited to the refunds policy: the refund workflow's retriever."""
    return search_policy(query, doc_ids=REFUND_POLICY_DOC_IDS, settings=settings, engine=engine)
