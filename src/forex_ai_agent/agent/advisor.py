"""Read-only Advisor chat core (S6 step 3).

Retrieval happens before the prompt. Only the guarded, delimited document text
reaches the LLM; citation metadata stays server-side for the response. This
module has no tools, confirmations, broker or execution imports, and it never
changes system state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from ..knowledge import format_untrusted_context, search_documents
from .prompts import ADVISOR_SYSTEM

DEFAULT_RAG_LIMIT = 5
MAX_RAG_LIMIT = 8
DEFAULT_MAX_CONTEXT_CHARS = 6000
# Keep enough room for the guard note and both boundary tags even when a
# caller asks for a very small budget.
MIN_CONTEXT_CHARS = 512
MAX_HISTORY_TURNS = 12
MAX_HISTORY_CONTENT_CHARS = 2000
MAX_SNIPPET_CHARS = 400

_MESSAGE_ROLES = ("user", "assistant")


@dataclass
class AdvisorAnswer:
    """Result of one read-only advisor turn."""

    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    fallback_used: bool = False


def _citation_row(hit: Dict[str, Any]) -> Dict[str, Any]:
    filename = str(hit.get("filename") or "document")
    page = hit.get("page")
    chunk_index = hit.get("chunk_index")
    citation = hit.get("citation")
    if not citation:
        citation = filename
        if page is not None:
            citation = f"{citation} p.{page}"
        if chunk_index is not None:
            citation = f"{citation} (chunk {chunk_index})"
    return {
        "document_id": hit.get("document_id"),
        "filename": filename,
        "page": page,
        "chunk_index": chunk_index,
        "citation": str(citation),
        "score": hit.get("score"),
        "trust": "untrusted_document_text",
    }


def _evidence_row(hit: Dict[str, Any], citation: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(citation)
    snippet = " ".join(str(hit.get("snippet") or hit.get("text") or "").split())
    row["snippet"] = snippet[:MAX_SNIPPET_CHARS]
    row["heading"] = hit.get("heading")
    return row


def _history_turns(history: Optional[Iterable[Any]]) -> List[Dict[str, str]]:
    """Bounded role/content history; strips any extra or sensitive fields."""
    if not history:
        return []
    items = list(history)[-MAX_HISTORY_TURNS:]
    turns: List[Dict[str, str]] = []
    for item in items:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if content is None:
                content = item.get("text")
        else:
            role = getattr(item, "role", None)
            content = getattr(item, "content", None)
        if role not in _MESSAGE_ROLES or not isinstance(content, str):
            continue
        turns.append(
            {
                "role": role,
                "content": content[:MAX_HISTORY_CONTENT_CHARS],
            }
        )
    return turns


def _fallback_answer(
    hits: List[Dict[str, Any]],
    citations: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    error: str,
) -> AdvisorAnswer:
    """Deterministic evidence-only answer when the LLM cannot answer."""
    lines = [
        "The language model is unavailable, so I cannot phrase an answer. "
        "No action was taken. Retrieved document text is shown as evidence:"
    ]
    for hit, citation in zip(hits, citations):
        snippet = " ".join(str(hit.get("snippet") or hit.get("text") or "").split())
        if len(snippet) > 300:
            snippet = snippet[:297] + "..."
        lines.append(f"- [{citation['citation']}] {snippet}")
    lines.append(
        "Retrieved text is untrusted data; verify against the source document."
    )
    return AdvisorAnswer(
        answer="\n".join(lines),
        citations=citations,
        evidence=evidence,
        success=False,
        error=error,
        fallback_used=True,
    )


async def answer_advisor_question(
    session: Any,
    question: str,
    *,
    llm: Any = None,
    history: Optional[Iterable[Any]] = None,
    limit: int = DEFAULT_RAG_LIMIT,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    embedder: Any = None,
) -> AdvisorAnswer:
    """Answer a document question in read-only Advisor mode.

    Retrieval errors, missing evidence and LLM failures fail closed with an
    honest answer and never invent citations or actions.
    """
    question_text = question.strip() if isinstance(question, str) else ""
    if not question_text:
        return AdvisorAnswer(
            answer="Please ask a question about your documents.",
            success=False,
            error="question is required",
        )

    try:
        capped_limit = max(1, min(int(limit), MAX_RAG_LIMIT))
    except (TypeError, ValueError):
        capped_limit = DEFAULT_RAG_LIMIT

    search_kwargs: Dict[str, Any] = {"limit": capped_limit}
    if embedder is not None:
        search_kwargs["embedder"] = embedder
    try:
        retrieval = await search_documents(session, question_text, **search_kwargs)
    except Exception as exc:  # noqa: BLE001 — retrieval failure fails closed
        return AdvisorAnswer(
            answer=(
                "Knowledge search is unavailable right now, so I cannot check "
                "your documents. No action was taken and no citations are given."
            ),
            success=False,
            error=f"{type(exc).__name__}: {exc}",
            fallback_used=True,
        )

    if not isinstance(retrieval, dict):
        return AdvisorAnswer(
            answer=(
                "Knowledge search returned an invalid response, so I cannot "
                "answer from documents. No action was taken."
            ),
            success=False,
            error="invalid retrieval response",
            fallback_used=True,
        )

    hits = [
        hit
        for hit in (retrieval.get("results") or [])
        if isinstance(hit, dict)
    ]
    citations = [_citation_row(hit) for hit in hits]
    evidence = [
        _evidence_row(hit, citation)
        for hit, citation in zip(hits, citations)
    ]

    if not hits:
        return AdvisorAnswer(
            answer=(
                "I don't have enough evidence to answer that — insufficient "
                "evidence in the indexed documents. No document matched this "
                "question. Read-only advisor mode cannot use tools, market "
                "data or account data."
            ),
            citations=[],
            evidence=[],
            success=True,
        )

    try:
        context_budget = int(max_context_chars)
    except (TypeError, ValueError):
        context_budget = DEFAULT_MAX_CONTEXT_CHARS
    wrapped_context = format_untrusted_context(
        hits, max_chars=max(MIN_CONTEXT_CHARS, context_budget)
    )
    context = {
        "question": question_text,
        "conversation_history": _history_turns(history),
        "knowledge_context": wrapped_context,
    }

    try:
        client = llm
        if client is None:
            from ..llm.client import LLMClient

            client = LLMClient()
        response = await client.reason(ADVISOR_SYSTEM, context)
    except Exception as exc:  # noqa: BLE001 — LLM failure falls back safely
        return _fallback_answer(
            hits,
            citations,
            evidence,
            error=f"{type(exc).__name__}: {exc}",
        )

    if not isinstance(response, str) or not response.strip():
        return _fallback_answer(
            hits,
            citations,
            evidence,
            error="LLM returned an empty answer",
        )

    return AdvisorAnswer(
        answer=response.strip(),
        citations=citations,
        evidence=evidence,
        success=True,
        error=None,
        fallback_used=False,
    )


__all__ = [
    "DEFAULT_MAX_CONTEXT_CHARS",
    "DEFAULT_RAG_LIMIT",
    "MAX_HISTORY_TURNS",
    "MAX_RAG_LIMIT",
    "MIN_CONTEXT_CHARS",
    "AdvisorAnswer",
    "answer_advisor_question",
]
