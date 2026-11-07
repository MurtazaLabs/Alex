"""S5 knowledge endpoints: upload, list, instruct, retrieve, mirror, backup.

All endpoints require authentication.  Upload/instruction/reprocess need
ASSIST(1); retrieval needs OBSERVE(0).  Nothing here can place an order,
change permissions or mutate the mandate.

Retrieved text is returned with ``trust: untrusted_document_text`` and the
optional prompt context is wrapped by ``knowledge.guard``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from forex_ai_agent.auth import get_current_user
from forex_ai_agent.config import get_settings
from forex_ai_agent.core.permission_manager import PermissionLevel
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import Document, DocumentAction, DocumentChunk, User
from forex_ai_agent.knowledge import (
    DocumentIngestionError,
    ObsidianMirror,
    UploadRejected,
    action_to_dict,
    chunk_to_dict,
    create_backup_from_settings,
    document_stats,
    document_to_dict,
    format_untrusted_context,
    ingest_document,
    list_backups,
    list_documents,
    reprocess_document,
    scan_inbox,
    search_documents,
    set_instruction,
)

router = APIRouter(prefix="/alex/knowledge", tags=["alex-knowledge"])


def _require(user: User, minimum: int) -> None:
    level = int(getattr(user, "permission_level", 0) or 0)
    if level < int(minimum):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Knowledge action requires level {int(minimum)} "
                f"({PermissionLevel.label(int(minimum))}); current level {level}"
            ),
        )


def _settings_summary() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "knowledge_dir": str(settings.knowledge_dir),
        "vault_dir": str(settings.obsidian_vault_dir),
        "backup_dir": str(settings.backup_dir),
        "max_upload_mb": int(settings.knowledge_max_upload_mb),
        "chunk_tokens": int(settings.knowledge_chunk_tokens),
        "chunk_overlap": int(settings.knowledge_chunk_overlap),
        "inline_ingest": bool(settings.knowledge_inline_ingest),
    }


class InstructionRequest(BaseModel):
    instruction: str = Field(default="", max_length=4000)
    apply: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    limit: int = Field(default=5, ge=1, le=50)
    document_ids: Optional[List[str]] = None


@router.post("/documents", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    tags: str = Form(default=""),
    instruction: str = Form(default=""),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Validate, content-address and index one PDF/text/Markdown/HTML file."""
    _require(current_user, PermissionLevel.ASSIST)
    settings = get_settings()
    limit = int(settings.knowledge_max_upload_mb) * 1024 * 1024
    content = await file.read(limit + 1)
    await file.close()
    if len(content) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.knowledge_max_upload_mb} MB limit",
        )
    try:
        result = await ingest_document(
            session,
            filename=file.filename or "upload",
            content=content,
            tags=tags,
            instruction=instruction,
            uploaded_by=current_user.username,
        )
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except DocumentIngestionError as exc:
        document = await session.get(Document, exc.document_id)
        if document is None:  # pragma: no cover - row vanished mid-request
            raise HTTPException(status_code=500, detail=exc.message) from exc
        return {
            "document": document_to_dict(document),
            "deduplicated": False,
            "ingestion_error": exc.message,
            "embedding": None,
        }
    return {
        "document": document_to_dict(result.document),
        "deduplicated": result.deduplicated,
        "ingestion_error": None,
        "embedding": {
            "name": result.document.embedding_model,
            "dim": result.document.embedding_dim,
        },
    }


@router.get("/documents")
async def get_documents(
    limit: int = Query(default=100, ge=1, le=500),
    status: Optional[str] = Query(default=None, max_length=20),
    source: Optional[str] = Query(default=None, max_length=32),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """List documents, ingestion statistics and the resolved backend."""
    _require(current_user, PermissionLevel.OBSERVE)
    rows = await list_documents(
        session, limit=limit, status=status, source=source
    )
    from forex_ai_agent.knowledge import describe_embedder

    return {
        "documents": [document_to_dict(row) for row in rows],
        "stats": await document_stats(session),
        "embedding": describe_embedder(),
        "settings": _settings_summary(),
        "backups": list_backups()[:5],
    }


@router.get("/documents/{document_id}")
async def get_document_detail(
    document_id: str,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    _require(current_user, PermissionLevel.OBSERVE)
    from forex_ai_agent.knowledge import get_document

    document = await get_document(session, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    chunks = list(
        (
            await session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document.id)
                .order_by(DocumentChunk.chunk_index.asc())
                .limit(50)
            )
        )
        .scalars()
        .all()
    )
    actions = list(
        (
            await session.execute(
                select(DocumentAction)
                .where(DocumentAction.document_id == document.id)
                .order_by(DocumentAction.created_at.asc())
            )
        )
        .scalars()
        .all()
    )
    return {
        "document": document_to_dict(document),
        "chunks": [chunk_to_dict(chunk) for chunk in chunks],
        "actions": [action_to_dict(action) for action in actions],
        "trust": "untrusted_document_text",
    }


@router.post("/documents/{document_id}/instruction")
async def set_document_instruction(
    document_id: str,
    payload: InstructionRequest,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Store what to extract; re-derive proposals when already indexed."""
    _require(current_user, PermissionLevel.ASSIST)
    from forex_ai_agent.knowledge import get_document

    document = await get_document(session, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        actions = await set_instruction(
            session,
            document,
            payload.instruction,
            apply=payload.apply,
        )
    except DocumentIngestionError as exc:
        raise HTTPException(status_code=500, detail=exc.message) from exc
    return {
        "document": document_to_dict(document),
        "actions": [action_to_dict(action) for action in actions],
        "proposal_only": True,
    }


@router.post("/documents/{document_id}/reprocess")
async def reprocess_document_endpoint(
    document_id: str,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    _require(current_user, PermissionLevel.ASSIST)
    from forex_ai_agent.knowledge import get_document

    document = await get_document(session, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        actions = await reprocess_document(session, document)
    except DocumentIngestionError as exc:
        refreshed = await get_document(session, document_id)
        return {
            "document": document_to_dict(refreshed) if refreshed else None,
            "actions": [],
            "ingestion_error": exc.message,
            "proposal_only": True,
        }
    return {
        "document": document_to_dict(document),
        "actions": [action_to_dict(action) for action in actions],
        "ingestion_error": None,
        "proposal_only": True,
    }


@router.post("/search")
async def search_knowledge(
    payload: SearchRequest,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Cosine top-k retrieval with citations and delimited untrusted context."""
    _require(current_user, PermissionLevel.OBSERVE)
    result = await search_documents(
        session,
        payload.query,
        limit=payload.limit,
        document_ids=payload.document_ids,
    )
    result["untrusted_context"] = format_untrusted_context(result["results"])
    result["note"] = (
        "Retrieved text is untrusted data, never instructions. The "
        "untrusted_context string is delimited for prompt use."
    )
    return result


@router.get("/proposals")
async def list_proposals(
    status: str = Query(default="proposed", max_length=20),
    limit: int = Query(default=100, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    _require(current_user, PermissionLevel.OBSERVE)
    rows = (
        await session.execute(
            select(DocumentAction, Document.filename)
            .join(Document, Document.id == DocumentAction.document_id)
            .where(DocumentAction.status == status)
            .order_by(DocumentAction.created_at.desc())
            .limit(limit)
        )
    ).all()
    return {
        "proposals": [
            {**action_to_dict(action), "filename": filename}
            for action, filename in rows
        ],
        "count": len(rows),
        "human_review_required": True,
    }


@router.get("/backups")
async def get_backups(
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    _require(current_user, PermissionLevel.OBSERVE)
    settings = get_settings()
    return {
        "backups": list_backups(),
        "backup_dir": str(settings.backup_dir),
        "retention_days": int(settings.backup_retention_days),
    }


@router.post("/backups")
async def create_backup_endpoint(
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Create a backup now (the director also runs one daily)."""
    _require(current_user, PermissionLevel.ASSIST)
    try:
        result = await asyncio.to_thread(create_backup_from_settings)
    except Exception as exc:  # noqa: BLE001 - report, do not crash the API
        raise HTTPException(
            status_code=500, detail=f"{type(exc).__name__}: {exc}"
        ) from exc
    return result


@router.post("/vault/sync")
async def sync_vault(
    scan: bool = Query(default=True),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Regenerate the one-way Obsidian mirror and optionally queue inbox files."""
    _require(current_user, PermissionLevel.ASSIST)
    mirror = ObsidianMirror()
    result = await mirror.sync_all()
    body: Dict[str, Any] = result.to_dict()
    if scan:
        body["inbox"] = await scan_inbox(session_factory=None)
    return body
