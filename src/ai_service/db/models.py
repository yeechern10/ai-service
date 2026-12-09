"""App-schema tables: demo aliases, simulated refunds, tickets, feedback,
knowledge base (documents + embedded chunks), ingestion runs and ops events.

All of these are writable by the least-privilege `ai_app` role. Nothing here
ever modifies the raw `olist` schema.
"""

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlalchemy.orm import Mapped, mapped_column

# Import the olist mappings so FK targets (e.g. olist.orders) are registered
# in the shared metadata when app tables are created.
from ai_service.db import olist as _olist  # noqa: F401
from ai_service.db.base import Base

# Dimensions of BAAI/bge-base-en-v1.5. Switching EMBEDDING_MODEL to a model with
# a different width (e.g. BGE-M3 = 1024) requires changing this AND re-ingesting.
EMBEDDING_DIM = 768


class DemoOrderAlias(Base):
    """Stable demo order references (ORD-1024) mapped to real Olist order_ids."""

    __tablename__ = "demo_order_aliases"
    alias: Mapped[str] = mapped_column(String(32), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("olist.orders.order_id", ondelete="RESTRICT"), nullable=False
    )
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = {"schema": "app"}


class DemoCustomerAlias(Base):
    """Stable demo customer label (CUS-0001) mapped to a real Olist customer_unique_id.

    customer_unique_id identifies the person; olist.customers.customer_id is issued
    per order, so it cannot group a customer's orders. The alias is a fixed demo
    identity chosen server-side, never an authenticated user.
    """

    __tablename__ = "demo_customer_aliases"
    alias: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_unique_id: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = {"schema": "app"}


class SimulatedRefund(Base):
    """Audit record for SIMULATED refunds. Never a real payment, never touches olist.*.

    Idempotency: idempotency_key is sha256(order_id | reason_code) generated in the
    eligibility node (pre-interrupt). Inserts use ON CONFLICT DO NOTHING, so repeat
    confirmations or retries can never create a second record for the same request.
    """

    __tablename__ = "simulated_refunds"
    id: Mapped[uuid.UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
    )
    idempotency_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    thread_id: Mapped[str | None] = mapped_column(String(128))
    order_id: Mapped[str] = mapped_column(String(32), nullable=False)
    order_item_id: Mapped[int | None] = mapped_column(Integer)
    amount: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)
    payment_type: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="executed")
    eligibility_snapshot: Mapped[dict] = mapped_column(JSONB, nullable=False)
    policy_refs: Mapped[list] = mapped_column(JSONB, nullable=False)
    confirmed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        CheckConstraint("status = 'executed'", name="ck_simulated_refunds_status"),
        {"schema": "app"},
    )


class HumanTicket(Base):
    """Demo human-follow-up record. is_demo is always true: nothing is sent anywhere."""

    __tablename__ = "human_tickets"
    id: Mapped[uuid.UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
    )
    thread_id: Mapped[str | None] = mapped_column(String(128))
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    contact: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        CheckConstraint("status IN ('open','in_progress','closed')", name="ck_human_tickets_status"),
        {"schema": "app"},
    )


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[uuid.UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
    )
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False)
    rating: Mapped[str] = mapped_column(String(8), nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        CheckConstraint("rating IN ('up','down')", name="ck_feedback_rating"),
        {"schema": "app"},
    )


class KnowledgeDocument(Base):
    """A registered knowledge source (e.g. SRC-001). Mirrors the source register."""

    __tablename__ = "knowledge_documents"
    doc_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # e.g. "SRC-001"
    title: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    jurisdiction: Mapped[str | None] = mapped_column(String(64))  # e.g. "Shopee Malaysia"
    category: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    owner: Mapped[str | None] = mapped_column(String(128))
    effective_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    effective_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    version: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    __table_args__ = (
        CheckConstraint("status IN ('active','disabled','archived')", name="ck_knowledge_documents_status"),
        {"schema": "app"},
    )


class KnowledgeChunk(Base):
    """One retrievable chunk of a knowledge document, with its embedding."""

    __tablename__ = "knowledge_chunks"
    id: Mapped[uuid.UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
    )
    doc_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("app.knowledge_documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    clause_no: Mapped[str | None] = mapped_column(String(16))  # e.g. "2.1"
    section_title: Mapped[str | None] = mapped_column(Text)
    chunk_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)  # sha256, for idempotent re-ingest
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    __table_args__ = (
        UniqueConstraint("doc_id", "clause_no", "chunk_idx", name="uq_knowledge_chunks_doc_clause_idx"),
        Index(
            "ix_knowledge_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        {"schema": "app"},
    )


class IngestionRun(Base):
    """Processing audit for knowledge ingestion, incl. failures (PRD 6.2)."""

    __tablename__ = "ingestion_runs"
    id: Mapped[uuid.UUID] = mapped_column(
        PgUUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
        server_default=func.gen_random_uuid(),
    )
    doc_id: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")
    records_written: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("status IN ('running','success','failed')", name="ck_ingestion_runs_status"),
        {"schema": "app"},
    )


class OpsEvent(Base):
    """Per-request observability: node results, latency split, tool errors, terminal states."""

    __tablename__ = "ops_events"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    thread_id: Mapped[str | None] = mapped_column(String(128))
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    node: Mapped[str | None] = mapped_column(String(64))
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    llm_ms: Mapped[int | None] = mapped_column(Integer)
    retrieval_ms: Mapped[int | None] = mapped_column(Integer)
    tool: Mapped[str | None] = mapped_column(String(64))
    error_type: Mapped[str | None] = mapped_column(String(64))
    meta: Mapped[dict | None] = mapped_column(JSONB)
    __table_args__ = {"schema": "app"}


def create_app_tables(engine) -> None:
    """Create all app-schema tables (idempotent). Run as ai_owner.

    Only app-schema tables are touched — the olist schema belongs to the
    ingestion script. olist.orders must already exist for the FK.
    """
    app_tables = [t for t in Base.metadata.tables.values() if t.schema == "app"]
    Base.metadata.create_all(engine, tables=app_tables)
