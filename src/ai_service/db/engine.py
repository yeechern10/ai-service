"""SQLAlchemy engines for the two database roles.

- owner: migrations/ingestion/checkpointer setup (full DDL in olist + app)
- app:   least-privilege role used by the agent query path (SELECT-only on olist.*)

Models declare their schema explicitly, so no search_path tricks are needed.
"""

from sqlalchemy import Engine, create_engine

from ai_service.config import Settings, get_settings


def make_owner_engine(settings: Settings | None = None) -> Engine:
    s = settings or get_settings()
    return create_engine(s.owner_sqlalchemy_url, pool_pre_ping=True)


def make_app_engine(settings: Settings | None = None) -> Engine:
    s = settings or get_settings()
    return create_engine(s.app_sqlalchemy_url, pool_pre_ping=True)
