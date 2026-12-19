"""Deterministic document-ingestion agent.

The agent's entire job is: claim one persisted document, parse/chunk/embed
it, and write **proposals**.  Its allowlist is deliberately narrow and its
forbidden list is explicit.  It cannot place orders, change permissions,
edit the mandate, rewrite a strategy version or touch audit records — there
is no code path from this module to any of those.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..data.database import get_session_factory
from .embed import Embedder
from .service import process_next_queued
from .store import KnowledgeStore

__all__ = [
    "ALLOWED_TOOLS",
    "FORBIDDEN_CAPABILITIES",
    "INGESTOR_ROLE",
    "DocumentIngestionAgent",
    "run_ingestion_once",
]

INGESTOR_ROLE = "subagent:ingestor"

#: The only operations this role performs.
ALLOWED_TOOLS = frozenset(
    {"document_parse", "document_chunk", "document_embed", "propose_action"}
)

#: Stated for audit/tests; none of these imports exist in this package.
FORBIDDEN_CAPABILITIES = frozenset(
    {
        "place_order",
        "change_permission",
        "edit_mandate",
        "modify_strategy_version",
        "write_audit",
    }
)


class DocumentIngestionAgent:
    """Single-flight ingestion worker with an injected queue backend."""

    role = INGESTOR_ROLE
    allowed_tools = ALLOWED_TOOLS
    forbidden_capabilities = FORBIDDEN_CAPABILITIES

    def __init__(
        self,
        *,
        session_factory: Optional[Any] = None,
        store: Optional[KnowledgeStore] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.session_factory = session_factory or get_session_factory()
        self.store = store
        self.embedder = embedder

    async def run_once(self) -> Dict[str, Any]:
        result = await process_next_queued(
            session_factory=self.session_factory,
            store=self.store,
            embedder=self.embedder,
        )
        result["role"] = self.role
        result["proposal_only"] = True
        return result

    async def run_until_empty(self, *, max_documents: int = 20) -> Dict[str, Any]:
        """Drain a bounded number of queued documents (manual backfill)."""
        processed: list[Dict[str, Any]] = []
        for _ in range(max(1, int(max_documents))):
            result = await self.run_once()
            if not result.get("processed"):
                break
            processed.append(result)
        return {
            "processed": len(processed),
            "documents": processed,
            "role": self.role,
            "proposal_only": True,
        }


async def run_ingestion_once(
    *,
    session_factory: Optional[Any] = None,
    store: Optional[KnowledgeStore] = None,
    embedder: Optional[Embedder] = None,
) -> Dict[str, Any]:
    return await DocumentIngestionAgent(
        session_factory=session_factory, store=store, embedder=embedder
    ).run_once()
