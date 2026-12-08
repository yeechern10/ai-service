"""SQLAlchemy engines for the two database roles.

- owner: migrations/ingestion/checkpointer setup (full DDL in olist + app)
- app:   least-privilege role used by the agent query path (SELECT-only on olist.*)

Models declare their schema explicitly, so no search_path tricks are needed.
`get_*_engine` are process-wide cached singletons for the app/UI; `make_*_engine`
are factories for tests and scripts that need isolated pools.
"""

from functools import lru_cache

from sqlalchemy import Engine, create_engine

from ai_service.config import Settings, get_settings


def make_owner_engine(settings: Settings | None = None) -> Engine:
    s = settings or get_settings()
    return create_engine(s.owner_sqlalchemy_url, pool_pre_ping=True)


def make_app_engine(settings: Settings | None = None) -> Engine:
    s = settings or get_settings()
    return create_engine(s.app_sqlalchemy_url, pool_pre_ping=True)


@lru_cache
def get_owner_engine() -> Engine:
    return make_owner_engine()


@lru_cache
def get_app_engine() -> Engine:
    return make_app_engine()
