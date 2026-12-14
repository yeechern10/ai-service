"""Central configuration: every env var in one typed place (pydantic-settings)."""

from functools import lru_cache
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (DeepSeek, OpenAI-compatible API)
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3

    # PostgreSQL
    pg_host: str = "localhost"
    pg_port: int = 5433  # 5432 is used by another local project; compose maps 5433->5432
    pg_db: str = "ai_service"
    pg_owner_user: str = "ai_owner"
    pg_owner_password: SecretStr = SecretStr("ai_owner_dev")
    pg_app_user: str = "ai_app"
    pg_app_password: SecretStr = SecretStr("ai_app_dev")

    # RAG / embeddings (local sentence-transformers, stored in pgvector)
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    retrieval_top_k: int = 5
    # Credibility gate, tuned on evals/dataset.jsonl: on-doc queries score
    # 0.57-0.75, off-doc ~0.54, nonsense ~0.34.
    similarity_threshold: float = 0.55
    # Retrieval strategy, also recorded with every eval run so Langfuse runs are
    # comparable across strategy changes.
    #   "naive rag":  dense query embedding -> pgvector cosine top-k -> gate.
    #   "hybrid rag": in-process Okapi BM25 + pgvector, fused with Reciprocal Rank
    #                 Fusion; every chunk keeps its cosine score for the gate.
    # Naive is the default: on evals/retrieval.jsonl no hybrid weighting beat it
    # (paraphrased queries, BM25 suffers vocabulary mismatch). Hybrid is opt-in.
    rag_strategy: Literal["naive rag", "hybrid rag"] = "naive rag"
    # Hybrid-only cutoff mode (naive always uses per_chunk):
    #   per_chunk: fused order, each served chunk needs cosine >= threshold.
    #   query:     serve the whole fused top_k if its best cosine >= threshold.
    hybrid_gate: Literal["per_chunk", "query"] = "per_chunk"
    hybrid_candidates: int = 20  # depth of each ranked list before fusion
    rrf_k: int = 60
    # Weighted RRF: score = w_vec / (rrf_k + vec_rank) + w_bm25 / (rrf_k + bm25_rank).
    # 1.0 / 1.0 is plain RRF; raise the vector weight to lean on semantics.
    rrf_vector_weight: float = Field(default=1.0, ge=0)
    rrf_bm25_weight: float = Field(default=1.0, ge=0)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # Optional cross-encoder rerank (experiment, off by default). When `rerank_model` is set,
    # the first stage fetches `rerank_candidates` chunks, the cross-encoder scores
    # (query, chunk) pairs and the top `retrieval_top_k` are kept in that order. `score`
    # (and so the gate) stays the bi-encoder cosine; the reranker only changes order.
    rerank_model: str = ""
    rerank_candidates: int = Field(default=20, ge=1)
    chunk_strategy: str = "clause-level chunk"  # lettered items (2.1(a)...) split into own chunks
    # Query rewriting for policy Q&A (independent, combinable). Refund workflow and order
    # tools never use them. DEFAULT (D-022): both on, combined mode, at the unchanged 0.55
    # gate — one extra DeepSeek call (~1.1-1.3 s) per policy question. Set
    # QUERY_REWRITE=false QUERY_HYDE=false for the raw-text, no-LLM retrieval baseline.
    #   query_rewrite: rewrite the latest turn + recent history into one standalone
    #                  search query. The gate then scores THAT query's cosine, so the
    #                  0.55 threshold is not guaranteed to mean the same as on raw text.
    #   query_hyde:    rank candidates by an LLM-written hypothetical policy passage
    #                  (embedded as a passage). The gate still uses the query's cosine,
    #                  never the passage's, so generated text cannot pass the gate.
    query_rewrite: bool = True
    query_hyde: bool = True
    query_rewrite_history: int = Field(default=6, ge=0)  # earlier messages shown to the rewriter
    # Only used when query_rewrite AND query_hyde are on.
    #   sequential: two calls; HyDE is written from the finished rewrite; each step falls back on its own.
    #   combined:   one JSON call returns {"query", "passage"}: one call and ~0.2-0.4 s cheaper;
    #               one failure loses both (falls back to raw text, no passage).
    query_rewrite_hyde_mode: Literal["sequential", "combined"] = "combined"

    # Langfuse tracing (optional — disabled unless all three are set)
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = ""

    # Demo business rules — the Shopee Guarantee Period is defined in the Shopee
    # ToS (not in SRC-001), so this window is an explicit, labeled demo assumption.
    demo_refund_window_days: int = 15

    # Fixed demo identity (no sign-in, not authentication): the server injects this
    # alias into the graph's runtime config; the LLM and the user can never set it.
    demo_customer_alias: str = "CUS-0001"

    # Ops tab gate (demo-only, not a real auth system)
    ops_token: SecretStr = SecretStr("dev-ops-token")

    # SRC-001 policy document (see docs/README.md source register)
    policy_doc_path: str = "data/policies/shopee-my-returns-refunds-policy-05112026.txt"

    def _dsn(self, user: str, password: SecretStr, *, search_path: str | None = None) -> str:
        pw = quote_plus(password.get_secret_value())
        dsn = f"postgresql://{user}:{pw}@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        if search_path:
            dsn += f"?options=-c%20search_path%3D{search_path}"
        return dsn

    @property
    def gate_mode(self) -> Literal["per_chunk", "query"]:
        """Effective similarity-gate mode for the configured strategy."""
        return self.hybrid_gate if self.rag_strategy == "hybrid rag" else "per_chunk"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(
            self.langfuse_public_key.get_secret_value()
            and self.langfuse_secret_key.get_secret_value()
            and self.langfuse_base_url
        )

    @property
    def owner_dsn(self) -> str:
        """psycopg URI for the owner role (migrations, ingestion, checkpointer setup)."""
        return self._dsn(self.pg_owner_user, self.pg_owner_password)

    @property
    def app_dsn(self) -> str:
        """psycopg URI for the least-privilege app role (agent query path)."""
        return self._dsn(self.pg_app_user, self.pg_app_password)

    @property
    def owner_sqlalchemy_url(self) -> str:
        return self.owner_dsn.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def app_sqlalchemy_url(self) -> str:
        return self.app_dsn.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def owner_dsn_app(self) -> str:
        """Owner DSN with search_path=app — used once for checkpointer table setup."""
        return self._dsn(self.pg_owner_user, self.pg_owner_password, search_path="app")

    @property
    def app_dsn_app(self) -> str:
        """App-role DSN with search_path=app — the runtime checkpointer connection."""
        return self._dsn(self.pg_app_user, self.pg_app_password, search_path="app")


@lru_cache
def get_settings() -> Settings:
    return Settings()
