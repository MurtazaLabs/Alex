"""Mode-scoped chat thread storage (S6 step 2).

Operator and advisor chats have separate persisted history. The endpoint owns
the mode; callers pass a fixed mode and a user id. A ``thread_id`` lookup must
match both the user and the mode, so one mode can never read or append to the
other mode's thread, and one user can never touch another user's thread.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Iterable, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..data.models.agent import (
    THREAD_MODES,
    ConversationMessage,
    ConversationThread,
)

MODE_OPERATOR = "operator"
MODE_ADVISOR = "advisor"

_MESSAGE_ROLES = ("user", "assistant")


class ChatThreadError(ValueError):
    """Invalid chat-thread input (unknown mode, bad role, empty content)."""


class ChatThreadNotFound(LookupError):
    """The thread does not exist for this user and mode."""


def _validate_mode(mode: str) -> str:
    if mode not in THREAD_MODES:
        raise ChatThreadError(
            f"unknown chat thread mode {mode!r}; expected one of {THREAD_MODES}"
        )
    return mode


def _uuid_or_none(value: object) -> Optional[uuid.UUID]:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError, AttributeError):
        return None


def _require_uuid(value: object, field: str) -> uuid.UUID:
    key = _uuid_or_none(value)
    if key is None:
        raise ChatThreadError(f"{field} must be a UUID")
    return key


async def get_or_create_thread(
    session: AsyncSession,
    user_id: object,
    mode: str,
    thread_id: object = None,
    *,
    title: Optional[str] = None,
) -> ConversationThread:
    """Resolve the caller's thread for ``mode``, or create the active one.

    With ``thread_id`` the thread must belong to ``user_id`` and ``mode``;
    otherwise ``ChatThreadNotFound`` is raised without revealing whether the
    id exists elsewhere.
    """
    mode = _validate_mode(mode)
    owner = _require_uuid(user_id, "user_id")

    if thread_id is not None:
        key = _uuid_or_none(thread_id)
        if key is None:
            raise ChatThreadNotFound("chat thread not found")
        result = await session.execute(
            select(ConversationThread).where(
                ConversationThread.id == key,
                ConversationThread.user_id == owner,
                ConversationThread.mode == mode,
            )
        )
        thread = result.scalar_one_or_none()
        if thread is None:
            raise ChatThreadNotFound("chat thread not found")
        return thread

    result = await session.execute(
        select(ConversationThread)
        .where(
            ConversationThread.user_id == owner,
            ConversationThread.mode == mode,
            ConversationThread.is_active.is_(True),
        )
        .order_by(ConversationThread.created_at.desc())
        .limit(1)
    )
    thread = result.scalar_one_or_none()
    if thread is not None:
        return thread

    thread = ConversationThread(
        user_id=owner,
        mode=mode,
        title=title or f"{mode} chat",
        is_active=True,
    )
    session.add(thread)
    await session.commit()
    await session.refresh(thread)
    return thread


async def append_message(
    session: AsyncSession,
    thread: ConversationThread,
    role: str,
    content: str,
    *,
    tools_used: Optional[Iterable[object]] = None,
    evidence: Optional[Iterable[object]] = None,
) -> ConversationMessage:
    """Append one user/assistant message to a thread and commit it."""
    if role not in _MESSAGE_ROLES:
        raise ChatThreadError(
            f"unknown message role {role!r}; expected one of {_MESSAGE_ROLES}"
        )
    if not isinstance(content, str) or not content.strip():
        raise ChatThreadError("message content must be a non-empty string")

    # Windows clock resolution can give two fast appends the same timestamp;
    # keep timestamps strictly increasing so message order is deterministic.
    now = datetime.utcnow()
    latest = await session.scalar(
        select(ConversationMessage.created_at)
        .where(ConversationMessage.thread_id == thread.id)
        .order_by(ConversationMessage.created_at.desc())
        .limit(1)
    )
    if latest is not None:
        latest_naive = latest.replace(tzinfo=None) if latest.tzinfo else latest
        if now <= latest_naive:
            now = latest_naive + timedelta(microseconds=1)
            if latest.tzinfo is not None:
                now = now.replace(tzinfo=latest.tzinfo)

    message = ConversationMessage(
        thread_id=thread.id,
        role=role,
        content=content,
        tools_used=list(tools_used or []),
        evidence=list(evidence or []),
        created_at=now,
    )
    session.add(message)
    await session.commit()
    await session.refresh(message)
    return message


async def recent_messages(
    session: AsyncSession,
    thread: ConversationThread,
    limit: int = 12,
) -> List[ConversationMessage]:
    """Return up to ``limit`` latest messages in chronological order."""
    count = int(limit)
    if count <= 0:
        return []
    result = await session.execute(
        select(ConversationMessage)
        .where(ConversationMessage.thread_id == thread.id)
        .order_by(ConversationMessage.created_at.desc())
        .limit(count)
    )
    rows = list(result.scalars().all())
    return list(reversed(rows))


async def list_threads(
    session: AsyncSession,
    user_id: object,
    mode: str,
) -> List[ConversationThread]:
    """List one user's threads for one mode, newest first."""
    mode = _validate_mode(mode)
    owner = _require_uuid(user_id, "user_id")
    result = await session.execute(
        select(ConversationThread)
        .where(
            ConversationThread.user_id == owner,
            ConversationThread.mode == mode,
        )
        .order_by(ConversationThread.created_at.desc())
    )
    return list(result.scalars().all())


__all__ = [
    "MODE_ADVISOR",
    "MODE_OPERATOR",
    "ChatThreadError",
    "ChatThreadNotFound",
    "append_message",
    "get_or_create_thread",
    "list_threads",
    "recent_messages",
]
