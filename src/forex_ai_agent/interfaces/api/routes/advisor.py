"""S6 read-only Advisor chat endpoint.

The route fixes the mode to ``advisor``. Request bodies cannot choose a mode,
tool names, step limits or roles. Advisor reads the caller's indexed documents
and has no action path or state-changing route.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from forex_ai_agent.agent.advisor import (
    MAX_HISTORY_TURNS,
    AdvisorAnswer,
    answer_advisor_question,
)
from forex_ai_agent.agent.chat_threads import (
    MODE_ADVISOR,
    ChatThreadError,
    ChatThreadNotFound,
    append_message,
    get_or_create_thread,
    recent_messages,
)
from forex_ai_agent.auth import get_current_user
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import User

router = APIRouter(prefix="/advisor", tags=["advisor"])


class AdvisorChatRequest(BaseModel):
    """Strict advisor request; the endpoint owns the mode."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(..., min_length=1, max_length=4000)
    thread_id: Optional[str] = Field(default=None, max_length=64)


class AdvisorChatResponse(BaseModel):
    answer: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    thread_id: str
    mode: str = MODE_ADVISOR
    read_only: bool = True
    success: bool = True
    error: Optional[str] = None
    fallback_used: bool = False


def _safe_failure(error: str) -> AdvisorAnswer:
    return AdvisorAnswer(
        answer=(
            "Advisor chat failed safely, so I cannot answer that question. "
            "No action was taken and no citations are given."
        ),
        success=False,
        error=error,
        fallback_used=True,
    )


@router.post("/chat", response_model=AdvisorChatResponse)
async def advisor_chat(
    payload: AdvisorChatRequest,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> AdvisorChatResponse:
    """Answer from indexed documents in read-only Advisor mode."""
    try:
        thread = await get_or_create_thread(
            session,
            current_user.id,
            MODE_ADVISOR,
            payload.thread_id,
        )
    except ChatThreadNotFound:
        # Same response for wrong owner, wrong mode and unknown id.
        raise HTTPException(status_code=404, detail="Chat thread not found")
    except ChatThreadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    history = await recent_messages(session, thread, limit=MAX_HISTORY_TURNS)
    try:
        await append_message(session, thread, "user", payload.message)
    except ChatThreadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = await answer_advisor_question(
            session,
            payload.message,
            history=history,
        )
    except Exception as exc:  # noqa: BLE001 — endpoint fails closed
        result = _safe_failure(f"{type(exc).__name__}: {exc}")

    try:
        await append_message(
            session,
            thread,
            "assistant",
            result.answer,
            tools_used=[],
            evidence=result.evidence,
        )
    except ChatThreadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AdvisorChatResponse(
        answer=result.answer,
        citations=result.citations,
        evidence=result.evidence,
        thread_id=str(thread.id),
        mode=MODE_ADVISOR,
        read_only=True,
        success=result.success,
        error=result.error,
        fallback_used=result.fallback_used,
    )


__all__ = [
    "AdvisorChatRequest",
    "AdvisorChatResponse",
    "router",
]
