"""Post-conversation feedback capture (helpful / not helpful)."""

from typing import Any

from sqlalchemy import Engine, text

from ai_service.db.engine import get_app_engine

INSERT_SQL = text("""
    INSERT INTO app.feedback (thread_id, rating, comment)
    VALUES (:thread_id, :rating, :comment)
    RETURNING id
""")

VALID_RATINGS = {"up", "down"}


def record_feedback(
    *, thread_id: str, rating: str, comment: str | None = None, engine: Engine | None = None
) -> dict[str, Any]:
    if rating not in VALID_RATINGS:
        raise ValueError(f"rating must be one of {VALID_RATINGS}")
    eng = engine or get_app_engine()
    with eng.begin() as conn:
        fid = conn.execute(
            INSERT_SQL, {"thread_id": thread_id, "rating": rating, "comment": comment}
        ).scalar_one()
    return {"feedback_id": str(fid)}
