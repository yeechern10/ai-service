"""Ingest the registered policy documents: clause-aware chunk -> embed -> upsert.

Sources come from ai_service.rag.sources (SRC-001 refunds policy plus the other
Shopee Malaysia policies captured in data/policies/, see docs/data/policies.md).

Idempotent: chunks upsert on (doc_id, clause_no, chunk_idx); stale chunks from
older document versions are pruned. Every document's run is recorded in
app.ingestion_runs, including failures (PRD 6.2). A failing document does not
stop the others; the exit code is 1 if any failed.

Usage:
    uv run python scripts/ingest_policy.py                          # every registered source
    uv run python scripts/ingest_policy.py --doc SRC-001 [--doc SRC-005]
    uv run python scripts/ingest_policy.py --doc SRC-001 --file PATH  # override the text file
"""

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import Engine, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from ai_service.config import get_settings
from ai_service.db.engine import make_owner_engine
from ai_service.db.models import IngestionRun, KnowledgeChunk, KnowledgeDocument, create_app_tables
from ai_service.logging import configure_logging, get_logger
from ai_service.rag.chunking import parse_policy
from ai_service.rag.embeddings import embed_passages
from ai_service.rag.sources import JURISDICTION, POLICY_SOURCES, PolicySource, get_source

log = get_logger("ingest_policy")


def _record_run(engine: Engine, run_id: UUID, doc_id: str, **values) -> None:
    with engine.begin() as conn:
        conn.execute(
            pg_insert(IngestionRun)
            .values(id=run_id, doc_id=doc_id, **values)
            .on_conflict_do_update(index_elements=["id"], set_=values)
        )


def ingest_source(engine: Engine, source: PolicySource, path: Path) -> bool:
    doc_id = source.doc_id
    if not path.is_file():
        log.error("policy_file_not_found", doc_id=doc_id, path=str(path))
        return False

    run_id = None
    started = time.perf_counter()
    try:
        with engine.begin() as conn:
            run_id = conn.execute(
                pg_insert(IngestionRun).values(doc_id=doc_id, status="running").returning(IngestionRun.id)
            ).scalar_one()

        text = path.read_text(encoding="utf-8")
        chunks = parse_policy(text, doc_id=doc_id, doc_title=source.title)
        if not chunks:
            raise ValueError(f"parser produced 0 chunks for {path}")
        vectors = embed_passages([c.content for c in chunks])

        document = {
            "title": source.title,
            "source_url": source.source_url,
            "jurisdiction": JURISDICTION,
            "category": source.category,
            "status": "active",
            "version": source.version,
        }
        with engine.begin() as conn:
            conn.execute(
                pg_insert(KnowledgeDocument)
                .values(doc_id=doc_id, **document)
                .on_conflict_do_update(index_elements=["doc_id"], set_=document)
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
                    KnowledgeChunk.doc_id == doc_id
                )
            ).all()
            stale_ids = [row.id for row in existing if (row.clause_no, row.chunk_idx) not in current_keys]
            if stale_ids:
                conn.execute(delete(KnowledgeChunk).where(KnowledgeChunk.id.in_(stale_ids)))

        _record_run(
            engine,
            run_id,
            doc_id,
            status="success",
            records_written=len(chunks),
            finished_at=datetime.now(UTC),
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        log.info(
            "policy_ingested", doc_id=doc_id, chunks=len(chunks), pruned=len(stale_ids), elapsed_ms=elapsed_ms
        )
        return True
    except Exception as exc:
        log.error("policy_ingestion_failed", doc_id=doc_id, error_type=type(exc).__name__)
        if run_id is not None:
            _record_run(
                engine,
                run_id,
                doc_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}"[:2000],
                finished_at=datetime.now(UTC),
            )
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--doc", action="append", metavar="DOC_ID", help="Source to ingest (repeatable; default: all)"
    )
    parser.add_argument("--file", default=None, help="Text file override; needs exactly one --doc")
    args = parser.parse_args()

    configure_logging()
    if args.file and len(args.doc or []) != 1:
        parser.error("--file needs exactly one --doc")
    try:
        sources = [get_source(d) for d in args.doc] if args.doc else list(POLICY_SOURCES)
    except KeyError as exc:
        parser.error(str(exc))

    settings = get_settings()

    def path_for(source: PolicySource) -> Path:
        if args.file:
            return Path(args.file)
        if source.doc_id == "SRC-001":  # POLICY_DOC_PATH setting stays authoritative for SRC-001
            return Path(settings.policy_doc_path)
        return source.path

    engine = make_owner_engine()
    create_app_tables(engine)

    failed = [s.doc_id for s in sources if not ingest_source(engine, s, path_for(s))]
    log.info("policy_ingestion_done", documents=len(sources), failed=failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
