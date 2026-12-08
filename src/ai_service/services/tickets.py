"""Demo human-follow-up tickets.

Records are DEMO artifacts: is_demo is hard-pinned true and the UI always says
the record is never sent to Olist or any real support desk.
"""

from typing import Any

from sqlalchemy import Engine, text

from ai_service.db.engine import get_app_engine

INSERT_SQL = text("""
    INSERT INTO app.human_tickets (thread_id, reason, summary, contact, status, is_demo)
    VALUES (:thread_id, :reason, :summary, :contact, 'open', TRUE)
    RETURNING id
""")


def create_human_ticket(
    *,
    thread_id: str | None,
    reason: str,
    summary: str,
    contact: str | None = None,
    engine: Engine | None = None,
) -> dict[str, Any]:
    """Create a demo follow-up record. Never sends anything anywhere."""
    eng = engine or get_app_engine()
    with eng.begin() as conn:
        ticket_id = conn.execute(
            INSERT_SQL,
            {
                "thread_id": thread_id,
                "reason": reason[:500],
                "summary": summary[:2000],
                "contact": contact,
            },
        ).scalar_one()
    return {"ticket_id": str(ticket_id), "demo": True}
