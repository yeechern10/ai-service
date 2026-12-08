"""Local sentence-transformers embeddings (no external API).

Lazy singleton so the ~400MB model loads once per process. BGE v1.5 models use
an instruction prefix for queries but not for passages; embeddings are L2
-normalized so cosine similarity equals the dot product.
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from ai_service.config import Settings, get_settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(get_settings().embedding_model)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return get_model().encode(texts, normalize_embeddings=True).tolist()


def embed_query(text: str, settings: Settings | None = None) -> list[float]:
    _ = settings or get_settings()  # settings kept in signature for DI symmetry
    return embed_passages([QUERY_PREFIX + text])[0]
