"""S6 step 2: mode-scoped chat thread storage.

Uses an in-memory SQLite database created from the current ORM metadata. No
network, broker or LLM is involved.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from forex_ai_agent.agent.chat_threads import (
    ChatThreadError,
    ChatThreadNotFound,
    append_message,
    get_or_create_thread,
    list_threads,
    recent_messages,
)
from forex_ai_agent.data.models import Base, User


@pytest.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", poolclass=StaticPool
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with maker() as db:
        yield db
    await engine.dispose()


async def _user(session: AsyncSession, name: str) -> User:
    user = User(
        username=name,
        email=f"{name}@example.com",
        password_hash="!",
        permission_level=0,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


@pytest.mark.asyncio
async def test_threads_are_scoped_by_user_and_mode(session):
    alice = await _user(session, "alice")
    bob = await _user(session, "bob")

    operator = await get_or_create_thread(session, alice.id, "operator")
    advisor = await get_or_create_thread(session, alice.id, "advisor")
    assert operator.mode == "operator"
    assert advisor.mode == "advisor"
    assert operator.id != advisor.id

    # Repeating without thread_id returns the same active thread per mode.
    assert (await get_or_create_thread(session, alice.id, "operator")).id == operator.id
    assert (await get_or_create_thread(session, alice.id, "advisor")).id == advisor.id

    bob_operator = await get_or_create_thread(session, bob.id, "operator")
    assert bob_operator.id != operator.id

    assert [t.id for t in await list_threads(session, alice.id, "operator")] == [operator.id]
    assert [t.id for t in await list_threads(session, alice.id, "advisor")] == [advisor.id]
    assert [t.id for t in await list_threads(session, bob.id, "operator")] == [bob_operator.id]
    assert await list_threads(session, bob.id, "advisor") == []


@pytest.mark.asyncio
async def test_cross_user_and_cross_mode_lookup_fails(session):
    alice = await _user(session, "alice")
    bob = await _user(session, "bob")
    advisor = await get_or_create_thread(session, alice.id, "advisor")

    # Same user, wrong mode.
    with pytest.raises(ChatThreadNotFound):
        await get_or_create_thread(
            session, alice.id, "operator", thread_id=advisor.id
        )
    # Different user, same mode.
    with pytest.raises(ChatThreadNotFound):
        await get_or_create_thread(
            session, bob.id, "advisor", thread_id=advisor.id
        )
    # Invalid id and unknown mode.
    with pytest.raises(ChatThreadNotFound):
        await get_or_create_thread(
            session, alice.id, "advisor", thread_id="not-a-uuid"
        )
    with pytest.raises(ChatThreadError):
        await get_or_create_thread(session, alice.id, "system")
    with pytest.raises(ChatThreadError):
        await list_threads(session, alice.id, "other")
    with pytest.raises(ChatThreadError):
        await get_or_create_thread(session, "not-a-uuid", "advisor")

    # The correct owner and mode still resolves.
    same = await get_or_create_thread(
        session, alice.id, "advisor", thread_id=str(advisor.id)
    )
    assert same.id == advisor.id


@pytest.mark.asyncio
async def test_messages_stay_separate_and_keep_order(session):
    alice = await _user(session, "alice")
    operator = await get_or_create_thread(session, alice.id, "operator")
    advisor = await get_or_create_thread(session, alice.id, "advisor")

    await append_message(session, operator, "user", "show price")
    await append_message(
        session,
        operator,
        "assistant",
        "price is 1.10",
        tools_used=["get_current_price"],
        evidence=[{"tool": "get_current_price"}],
    )
    await append_message(session, advisor, "user", "what do my docs say?")
    await append_message(session, advisor, "assistant", "your doc says X [doc.md p.1]")

    op_msgs = await recent_messages(session, operator)
    adv_msgs = await recent_messages(session, advisor)
    assert [(m.role, m.content) for m in op_msgs] == [
        ("user", "show price"),
        ("assistant", "price is 1.10"),
    ]
    assert [(m.role, m.content) for m in adv_msgs] == [
        ("user", "what do my docs say?"),
        ("assistant", "your doc says X [doc.md p.1]"),
    ]
    assert op_msgs[1].tools_used == ["get_current_price"]
    assert op_msgs[1].evidence == [{"tool": "get_current_price"}]
    assert all(m.tools_used == [] for m in adv_msgs)
    assert all(m.evidence == [] for m in adv_msgs)


@pytest.mark.asyncio
async def test_recent_messages_limit_is_bounded_and_chronological(session):
    alice = await _user(session, "alice")
    advisor = await get_or_create_thread(session, alice.id, "advisor")
    for i in range(4):
        await append_message(session, advisor, "user", f"message {i}")

    latest = await recent_messages(session, advisor, limit=2)
    assert [m.content for m in latest] == ["message 2", "message 3"]
    assert await recent_messages(session, advisor, limit=0) == []
    assert await recent_messages(session, advisor, limit=-3) == []


@pytest.mark.asyncio
async def test_invalid_messages_are_rejected(session):
    alice = await _user(session, "alice")
    advisor = await get_or_create_thread(session, alice.id, "advisor")

    with pytest.raises(ChatThreadError):
        await append_message(session, advisor, "system", "hello")
    with pytest.raises(ChatThreadError):
        await append_message(session, advisor, "user", "   ")
    await append_message(session, advisor, "user", "ok")
    # The two refusals above added nothing; only the valid message is stored.
    msgs = await recent_messages(session, advisor)
    assert [m.content for m in msgs] == ["ok"]


@pytest.mark.asyncio
async def test_created_thread_defaults_and_ids(session):
    alice = await _user(session, "alice")
    thread = await get_or_create_thread(session, str(alice.id), "advisor")
    assert isinstance(thread.id, uuid.UUID)
    assert thread.user_id == alice.id
    assert thread.is_active is True
    assert thread.title == "advisor chat"
