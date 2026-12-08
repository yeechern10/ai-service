"""Shared pytest fixtures.

Integration tests run against the local dockerized Postgres. They are skipped
automatically when the database is unreachable (e.g. CI without services).
"""

import pytest
from sqlalchemy import create_engine, text

from ai_service.config import get_settings
from ai_service.db.engine import make_app_engine, make_owner_engine


def _db_available() -> bool:
    try:
        engine = create_engine(get_settings().owner_sqlalchemy_url, connect_args={"connect_timeout": 2})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


_DB_AVAILABLE = _db_available()


def pytest_collection_modifyitems(config, items):
    del config  # hook signature requires it
    if _DB_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="dockerized Postgres not available (docker compose up -d)")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def owner_engine():
    engine = make_owner_engine()
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def app_engine():
    engine = make_app_engine()
    yield engine
    engine.dispose()
