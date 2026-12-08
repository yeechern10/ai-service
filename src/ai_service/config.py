"""Central configuration: every env var in one typed place (pydantic-settings)."""

from functools import lru_cache
from urllib.parse import quote_plus

from pydantic import SecretStr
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
    similarity_threshold: float = 0.5

    # Demo business rules — the Shopee Guarantee Period is defined in the Shopee
    # ToS (not in SRC-001), so this window is an explicit, labeled demo assumption.
    demo_refund_window_days: int = 15

    # Ops tab gate (demo-only, not a real auth system)
    ops_token: SecretStr = SecretStr("dev-ops-token")

    # SRC-001 policy document (see docs/README.md source register)
    policy_doc_path: str = "data/policies/shopee-my-returns-refunds-policy-05112026.txt"

    def _dsn(self, user: str, password: SecretStr) -> str:
        pw = quote_plus(password.get_secret_value())
        return f"postgresql://{user}:{pw}@{self.pg_host}:{self.pg_port}/{self.pg_db}"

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
