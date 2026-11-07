"""S5 document knowledge: uploads, chunks and ingestion proposals.

Documents are immutable in the content-addressed store; this table is the
mutable metadata/status record.  Chunks hold the extracted text plus a
float32 embedding BLOB.  ``DocumentAction`` rows are *proposals* emitted by
the ingestion agent: they can never change the mandate, permissions, live
parameters or a strategy version, and nothing executes them automatically.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, JSONType, TimestampMixin, UUIDPkMixin

UUID4 = Any

#: Document lifecycle.  ``parsing`` is crash-recoverable: the ingestion
#: worker re-claims anything left in ``queued``/``parsing`` after a restart.
DOCUMENT_STATUSES = ("queued", "parsing", "indexed", "failed")
DOCUMENT_SOURCES = ("upload", "obsidian")
ACTION_STATUSES = ("proposed", "accepted", "rejected", "dismissed")

#: Proposal kinds emitted by the deterministic ingestion agent.
ACTION_TYPES = ("claim", "setup", "risk_rule", "concept_link")


class Document(UUIDPkMixin, TimestampMixin, Base):
    """One uploaded (or Obsidian-ingested) source file."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("sha256", name="uq_documents_sha256"),
    )

    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    extension: Mapped[str] = mapped_column(String(16), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    stored_path: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(
        String(32), nullable=False, default="upload", index=True
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="queued", index=True
    )
    status_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    needs_ocr: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tags: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    instruction: Mapped[str | None] = mapped_column(Text, nullable=True)
    uploaded_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    indexed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index",
    )
    actions: Mapped[list[DocumentAction]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentAction.created_at",
    )


class DocumentChunk(UUIDPkMixin, Base):
    """A deterministic, heading-aware slice of a document.

    ``embedding`` is a little-endian float32 vector serialized by
    ``knowledge.embed.encode_vector``.  ``NULL`` means the chunk was stored
    before an embedding backend was available; retrieval ignores it.
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunk_index"
        ),
    )

    document_id: Mapped[UUID4] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heading: Mapped[str | None] = mapped_column(String(255), nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class DocumentAction(UUIDPkMixin, TimestampMixin, Base):
    """An ingestion *proposal*; human/research review decides what happens.

    ``fingerprint`` is a content hash so re-ingesting the same document (or
    a duplicate upload) never emits the same proposal twice.
    """

    __tablename__ = "document_actions"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "fingerprint", name="uq_document_action_fingerprint"
        ),
    )

    document_id: Mapped[UUID4] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    action_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="proposed", index=True
    )
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    proposed_by: Mapped[str] = mapped_column(
        String(64), nullable=False, default="subagent:ingestor"
    )

    document: Mapped[Document] = relationship(back_populates="actions")


__all__ = [
    "ACTION_STATUSES",
    "ACTION_TYPES",
    "DOCUMENT_SOURCES",
    "DOCUMENT_STATUSES",
    "Document",
    "DocumentAction",
    "DocumentChunk",
]
