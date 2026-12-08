"""P0 smoke tests: package imports, settings defaults, log redaction."""

import ai_service
from ai_service.config import Settings
from ai_service.logging import configure_logging, get_logger


def test_version() -> None:
    assert ai_service.__version__ == "0.1.0"


def test_settings_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.pg_db == "ai_service"
    assert s.app_sqlalchemy_url.startswith("postgresql+psycopg://ai_app:")
    assert s.embedding_model == "BAAI/bge-base-en-v1.5"
    assert s.demo_refund_window_days == 15


def test_log_redaction(capsys) -> None:
    configure_logging()
    get_logger("test").info("hello", api_key="sk-secret-123", note="safe")
    out = capsys.readouterr().out
    assert "sk-secret-123" not in out
    assert "[REDACTED]" in out
    assert "safe" in out
