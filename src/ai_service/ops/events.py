"""Ops observability events (app.ops_events).

Best-effort by design: observability writes must never break a user request,
so failures are logged and swallowed. Logged content is ids/kinds/latencies —
no message bodies, no secrets.
"""

from typing import Any

from sqlalchemy import Engine, text

from ai_service.db.engine import get_app_engine
from ai_service.logging import get_logger

log = get_logger("ops")

INSERT_SQL = text("""
    INSERT INTO app.ops_events
        (thread_id, event_type, node, latency_ms, llm_ms, retrieval_ms, tool, error_type, meta)
    VALUES
        (:thread_id, :event_type, :node, :latency_ms, :llm_ms, :retrieval_ms, :tool,
         :error_type, CAST(:meta AS jsonb))
""")


def record_event(
    event_type: str,
    *,
    thread_id: str | None = None,
    node: str | None = None,
    latency_ms: int | None = None,
    llm_ms: int | None = None,
    retrieval_ms: int | None = None,
    tool: str | None = None,
    error_type: str | None = None,
    meta: dict | None = None,
    engine: Engine | None = None,
) -> None:
    import json

    try:
        eng = engine or get_app_engine()
        with eng.begin() as conn:
            conn.execute(
                INSERT_SQL,
                {
                    "thread_id": thread_id,
                    "event_type": event_type,
                    "node": node,
                    "latency_ms": latency_ms,
                    "llm_ms": llm_ms,
                    "retrieval_ms": retrieval_ms,
                    "tool": tool,
                    "error_type": error_type,
                    "meta": json.dumps(meta) if meta else None,
                },
            )
    except Exception:
        log.warning("ops_event_write_failed", event_type=event_type)


def fetch_recent_events(engine: Engine, limit: int = 100) -> list[dict[str, Any]]:
    sql = text("""
        SELECT ts, thread_id, event_type, node, latency_ms, llm_ms, retrieval_ms, tool, error_type
        FROM app.ops_events ORDER BY id DESC LIMIT :limit
    """)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(sql, {"limit": limit}).mappings().all()]


def fetch_open_tickets(engine: Engine, limit: int = 100) -> list[dict[str, Any]]:
    sql = text("""
        SELECT id, created_at, thread_id, reason, status, is_demo
        FROM app.human_tickets ORDER BY created_at DESC LIMIT :limit
    """)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(sql, {"limit": limit}).mappings().all()]


def fetch_feedback_summary(engine: Engine) -> list[dict[str, Any]]:
    sql = text("""
        SELECT rating, COUNT(*) AS count, MAX(created_at) AS latest
        FROM app.feedback GROUP BY rating
    """)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(sql).mappings().all()]
