"""pgvector cosine retrieval over app.knowledge_chunks with a similarity gate.

If no chunk clears SIMILARITY_THRESHOLD, the caller gets below_threshold=True
and must fall back honestly ("no reliable policy basis") instead of letting the
LLM improvise (PRD 6.2 credibility gate).
"""

from dataclasses import dataclass

from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, bindparam, text

from ai_service.config import Settings, get_settings
from ai_service.db.engine import get_app_engine
from ai_service.db.models import EMBEDDING_DIM
from ai_service.rag.embeddings import embed_query


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    doc_title: str
    jurisdiction: str | None
    clause_no: str | None
    section_title: str | None
    content: str
    score: float

    @property
    def citation(self) -> str:
        return f"[{self.doc_id} §{self.clause_no}]" if self.clause_no else f"[{self.doc_id}]"


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]  # only chunks at/above the threshold
    best_score: float | None
    below_threshold: bool


QUERY_SQL = text("""
    SELECT c.doc_id, d.title AS doc_title, d.jurisdiction,
           c.clause_no, c.section_title, c.content,
           1 - (c.embedding <=> :qvec) AS score
    FROM app.knowledge_chunks c
    JOIN app.knowledge_documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'active'
    ORDER BY c.embedding <=> :qvec
    LIMIT :k
""").bindparams(bindparam("qvec", type_=Vector(EMBEDDING_DIM)))


def rank_chunks(
    query: str, *, k: int, settings: Settings | None = None, engine: Engine | None = None
) -> list[RetrievedChunk]:
    """Top-k chunks by cosine similarity, best first, with NO threshold applied.

    The eval harness ranks once at a large k and derives every (top_k, threshold)
    combination offline from these scores.
    """
    s = settings or get_settings()
    eng = engine or get_app_engine()
    vec = embed_query(query, s)
    with eng.connect() as conn:
        rows = conn.execute(QUERY_SQL, {"qvec": vec, "k": k}).mappings().all()
    return [RetrievedChunk(score=float(r["score"]), **{c: r[c] for c in r if c != "score"}) for r in rows]


def search_policy(
    query: str, *, settings: Settings | None = None, engine: Engine | None = None
) -> RetrievalResult:
    s = settings or get_settings()
    chunks = rank_chunks(query, k=s.retrieval_top_k, settings=s, engine=engine)
    best = max((c.score for c in chunks), default=None)
    passing = [c for c in chunks if c.score >= s.similarity_threshold]
    return RetrievalResult(chunks=passing, best_score=best, below_threshold=not passing)
