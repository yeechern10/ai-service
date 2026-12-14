"""Optional cross-encoder reranking of retrieved candidates.

The cross-encoder only REORDERS the candidates the first stage returned. It never
changes `RetrievedChunk.score` (the cosine against the query), so the credibility
gate keeps its meaning (D-005, D-020). Lazy singleton per model name, like
`embeddings.get_model`.
"""

from dataclasses import replace
from functools import lru_cache

from sentence_transformers import CrossEncoder


@lru_cache
def get_cross_encoder(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def rerank(query: str, chunks: list, model_name: str, k: int) -> list:
    """Return the top-k chunks ordered by cross-encoder relevance to `query`.

    `rerank_score` is stored in `fused_score` (the field hybrid uses for its RRF
    score) so callers can inspect it; `score` stays the cosine.
    """
    if not chunks:
        return []
    model = get_cross_encoder(model_name)
    scores = model.predict([(query, c.content) for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))
    return [replace(chunks[i], fused_score=float(scores[i])) for i in order[:k]]
