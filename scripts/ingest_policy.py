"""Ingest the SRC-001 policy document: clause-aware chunk -> embed -> upsert.

Idempotent: chunks upsert on (doc_id, clause_no, chunk_idx); stale chunks from
older document versions are pruned. Every run is recorded in app.ingestion_runs,
including failures (PRD 6.2).

Usage:
    uv run python scripts/ingest_policy.py [--file PATH]   # default: POLICY_DOC_PATH setting
"""

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from ai_service.config import get_settings
from ai_service.db.engine import make_owner_engine
from ai_service.db.models import IngestionRun, KnowledgeChunk, KnowledgeDocument, create_app_tables
from ai_service.logging import configure_logging, get_logger
from ai_service.rag.chunking import parse_policy
from ai_service.rag.embeddings import embed_passages

# SRC-001 registration mirrors docs/README.md (the source register).
DOC_ID = "SRC-001"
DOC_TITLE = "Shopee Malaysia Refunds and Return Policy"
JURISDICTION = "Shopee Malaysia"
SOURCE_URL = "https://help.shopee.com.my/portal/4/article/77221-Refunds-and-Return-Policy"
DOC_VERSION = "2026-11-05"  # "Last updated" date stated in the supplied text
CATEGORY = "refunds_returns"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=None, help="Policy text file (default: POLICY_DOC_PATH setting)")
    args = parser.parse_args()

    configure_logging()
    log = get_logger("ingest_policy")
    settings = get_settings()
    path = Path(args.file or settings.policy_doc_path)
    if not path.is_file():
        log.error("policy_file_not_found", path=str(path))
        return 1

    engine = make_owner_engine()
    create_app_tables(engine)

    run_id = None
    started = time.perf_counter()
    try:
        with engine.begin() as conn:
            run_id = conn.execute(
                pg_insert(IngestionRun).values(doc_id=DOC_ID, status="running").returning(IngestionRun.id)
            ).scalar_one()

        text = path.read_text(encoding="utf-8")
        chunks = parse_policy(text, doc_id=DOC_ID, doc_title=DOC_TITLE)
        if not chunks:
            raise ValueError(f"parser produced 0 chunks for {path}")
        vectors = embed_passages([c.content for c in chunks])

        with engine.begin() as conn:
            conn.execute(
                pg_insert(KnowledgeDocument)
                .values(
                    doc_id=DOC_ID,
                    title=DOC_TITLE,
                    source_url=SOURCE_URL,
                    jurisdiction=JURISDICTION,
                    category=CATEGORY,
                    status="active",
                    version=DOC_VERSION,
                )
                .on_conflict_do_update(
                    index_elements=["doc_id"],
                    set_={
                        "title": DOC_TITLE,
                        "source_url": SOURCE_URL,
                        "jurisdiction": JURISDICTION,
                        "category": CATEGORY,
                        "status": "active",
                        "version": DOC_VERSION,
                    },
                )
            )

            for chunk, vector in zip(chunks, vectors, strict=True):
                conn.execute(
                    pg_insert(KnowledgeChunk)
                    .values(
                        doc_id=chunk.doc_id,
                        clause_no=chunk.clause_no,
                        section_title=chunk.section_title,
                        chunk_idx=chunk.chunk_idx,
                        content=chunk.content,
                        content_hash=chunk.content_hash,
                        embedding=vector,
                    )
                    .on_conflict_do_update(
                        constraint="uq_knowledge_chunks_doc_clause_idx",
                        set_={
                            "section_title": chunk.section_title,
                            "content": chunk.content,
                            "content_hash": chunk.content_hash,
                            "embedding": vector,
                        },
                    )
                )

            # Prune chunks from older versions of the document that no longer exist.
            current_keys = {(c.clause_no, c.chunk_idx) for c in chunks}
            existing = conn.execute(
                select(KnowledgeChunk.id, KnowledgeChunk.clause_no, KnowledgeChunk.chunk_idx).where(
                    KnowledgeChunk.doc_id == DOC_ID
                )
            ).all()
            stale_ids = [row.id for row in existing if (row.clause_no, row.chunk_idx) not in current_keys]
            if stale_ids:
                conn.execute(delete(KnowledgeChunk).where(KnowledgeChunk.id.in_(stale_ids)))

            conn.execute(
                pg_insert(IngestionRun)
                .values(
                    id=run_id,
                    doc_id=DOC_ID,
                    status="success",
                    records_written=len(chunks),
                    finished_at=datetime.now(UTC),
                )
                .on_conflict_do_update(
                    index_elements=["id"],
                    set_={
                        "status": "success",
                        "records_written": len(chunks),
                        "finished_at": datetime.now(UTC),
                    },
                )
            )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        log.info(
            "policy_ingested", doc_id=DOC_ID, chunks=len(chunks), pruned=len(stale_ids), elapsed_ms=elapsed_ms
        )
        return 0
    except Exception as exc:
        log.error("policy_ingestion_failed", error_type=type(exc).__name__)
        if run_id is not None:
            with engine.begin() as conn:
                conn.execute(
                    pg_insert(IngestionRun)
                    .values(
                        id=run_id,
                        doc_id=DOC_ID,
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}"[:2000],
                        finished_at=datetime.now(UTC),
                    )
                    .on_conflict_do_update(
                        index_elements=["id"],
                        set_={
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}"[:2000],
                            "finished_at": datetime.now(UTC),
                        },
                    )
                )
        return 1


if __name__ == "__main__":
    sys.exit(main())
