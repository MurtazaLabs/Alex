"""Integration tests for S6 step 5: operator chat threads.

The real FastAPI app runs with in-memory SQLite and a fake AgentCore. No LLM,
broker, MT5 terminal or network is touched.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import forex_ai_agent.agent as agent_pkg
import forex_ai_agent.llm.client as llm_client
from forex_ai_agent.agent.chat_threads import (
    MODE_ADVISOR,
    MODE_OPERATOR,
    get_or_create_thread,
    recent_messages,
)
from forex_ai_agent.agent.core import AgentTurnResult, PendingConfirmation
from forex_ai_agent.config.settings import Settings, get_settings
from forex_ai_agent.core.event_bus import InMemoryEventBus
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import Base, ConversationThread
from forex_ai_agent.interfaces.api.app import create_app


class FakeAgentCore:
    instances: list["FakeAgentCore"] = []
    next_pending: PendingConfirmation | None = None

    def __init__(
        self,
        llm=None,
        memory=None,
        max_steps=6,
        user_permission_level=0,
        parent_thread=None,
    ):
        self.memory = memory
        self.max_steps = max_steps
        self.user_permission_level = user_permission_level
        self.parent_thread = parent_thread
        self.turns_seen = []
        FakeAgentCore.instances.append(self)

    async def run_turn(self, message):
        self.turns_seen = list(self.memory.turns) if self.memory else []
        return AgentTurnResult(
            answer=f"operator answer: {message}",
            tools_used=["get_status"],
            evidence=[{"tool": "get_status", "ok": True}],
            steps=1,
            success=True,
            error=None,
            pending_confirmation=self.next_pending,
        )


@pytest.fixture
def operator_harness(tmp_path, monkeypatch):
    FakeAgentCore.instances = []
    FakeAgentCore.next_pending = None
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("MAX_PERMISSION_LEVEL", "3")
    monkeypatch.setenv("KNOWLEDGE_DIR", str(tmp_path / "knowledge"))
    monkeypatch.setenv("OBSIDIAN_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setenv("KNOWLEDGE_INLINE_INGEST", "true")
    get_settings.cache_clear()

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", poolclass=StaticPool
    )
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_session():
        async with maker() as session:
            yield session

    settings = Settings(
        environment="test", database_url="sqlite+aiosqlite:///:memory:"
    )
    app = create_app(settings=settings, event_bus=InMemoryEventBus())
    app.dependency_overrides[get_session] = override_get_session

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(setup())

    monkeypatch.setattr(agent_pkg, "AgentCore", FakeAgentCore)
    monkeypatch.setattr(llm_client, "LLMClient", lambda: SimpleNamespace())

    with TestClient(app) as client:
        yield SimpleNamespace(client=client, maker=maker)
    asyncio.run(engine.dispose())
    get_settings.cache_clear()


def _register(client: TestClient, username: str = "opuser") -> dict[str, str]:
    password = "secret-pass-123"
    res = client.post(
        "/api/users",
        json={
            "username": username,
            "email": f"{username}@example.com",
            "password": password,
        },
    )
    assert res.status_code == 201, res.text
    login = client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )
    assert login.status_code == 200, login.text
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def _user_id(client: TestClient, headers: dict[str, str]) -> str:
    res = client.get("/api/auth/me", headers=headers)
    assert res.status_code == 200, res.text
    return res.json()["id"]


def _run(maker, fn):
    async def runner():
        async with maker() as session:
            return await fn(session)

    return asyncio.run(runner())


def _thread_state(harness, thread_id: str) -> dict:
    async def fetch(session):
        thread = await session.get(ConversationThread, UUID(thread_id))
        assert thread is not None
        messages = await recent_messages(session, thread, limit=50)
        return {
            "mode": thread.mode,
            "roles": [m.role for m in messages],
            "contents": [m.content for m in messages],
            "tools_used": [list(m.tools_used or []) for m in messages],
            "evidence": [list(m.evidence or []) for m in messages],
        }

    return _run(harness.maker, fetch)


def _create_thread(harness, user_id: str, mode: str) -> str:
    async def create(session):
        thread = await get_or_create_thread(session, user_id, mode)
        return str(thread.id)

    return _run(harness.maker, create)


def _count_threads(harness) -> int:
    async def fetch(session):
        return (
            await session.execute(select(func.count(ConversationThread.id)))
        ).scalar_one()

    return _run(harness.maker, fetch)


def test_operator_chat_requires_authentication(operator_harness):
    res = operator_harness.client.post(
        "/api/alex/agent/chat", json={"message": "hello"}
    )
    assert res.status_code in (401, 403)


def test_operator_chat_rejects_mode_tool_and_role_fields(operator_harness):
    client = operator_harness.client
    headers = _register(client)

    extras = (
        {"mode": "advisor"},
        {"mode": "operator"},
        {"tools": ["place_order"]},
        {"role": "system"},
    )
    for extra in extras:
        res = client.post(
            "/api/alex/agent/chat",
            headers=headers,
            json={"message": "hello", **extra},
        )
        assert res.status_code == 422, (extra, res.text)

    for message in ("", "   "):
        res = client.post(
            "/api/alex/agent/chat", headers=headers, json={"message": message}
        )
        assert res.status_code == 422, (message, res.text)

    bad_thread = client.post(
        "/api/alex/agent/chat",
        headers=headers,
        json={"message": "hello", "thread_id": "not-a-uuid"},
    )
    assert bad_thread.status_code == 404
    assert bad_thread.json()["detail"] == "Chat thread not found"
    assert _count_threads(operator_harness) == 0
    assert FakeAgentCore.instances == []


def test_operator_chat_persists_operator_thread_and_history(operator_harness):
    client = operator_harness.client
    headers = _register(client)

    first = client.post(
        "/api/alex/agent/chat", headers=headers, json={"message": "first question"}
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["answer"] == "operator answer: first question"
    assert body["tools_used"] == ["get_status"]
    assert body["steps"] == 1
    assert body["mode"] == MODE_OPERATOR
    thread_id = body["thread_id"]
    assert thread_id

    state = _thread_state(operator_harness, thread_id)
    assert state["mode"] == MODE_OPERATOR
    assert state["roles"] == ["user", "assistant"]
    assert state["contents"][0] == "first question"
    assert state["tools_used"] == [[], ["get_status"]]
    assert state["evidence"][1] == [{"tool": "get_status", "ok": True}]
    assert FakeAgentCore.instances[-1].turns_seen == []
    assert FakeAgentCore.instances[-1].parent_thread == thread_id

    second = client.post(
        "/api/alex/agent/chat", headers=headers, json={"message": "second question"}
    )
    assert second.status_code == 200, second.text
    assert second.json()["thread_id"] == thread_id
    # The second turn receives the first turn from the persisted thread.
    seen = FakeAgentCore.instances[-1].turns_seen
    assert [(t["role"], t["text"]) for t in seen] == [
        ("user", "first question"),
        ("assistant", "operator answer: first question"),
    ]
    assert seen[1]["tools"] == ["get_status"]
    state = _thread_state(operator_harness, thread_id)
    assert state["roles"] == ["user", "assistant", "user", "assistant"]
    assert state["contents"][3] == "operator answer: second question"


def test_operator_chat_returns_pending_confirmation(operator_harness):
    client = operator_harness.client
    headers = _register(client)
    FakeAgentCore.next_pending = PendingConfirmation(
        tool="archive_strategy",
        args={"id": "s1"},
        token="confirm-token-1",
        impact="Archives strategy s1",
        expires_in_seconds=600,
    )

    res = client.post(
        "/api/alex/agent/chat", headers=headers, json={"message": "archive s1"}
    )
    assert res.status_code == 200, res.text
    pending = res.json()["pending_confirmation"]
    assert pending == {
        "tool": "archive_strategy",
        "args": {"id": "s1"},
        "token": "confirm-token-1",
        "impact": "Archives strategy s1",
        "expires_in_seconds": 600,
    }


def test_operator_thread_is_isolated_by_user_and_mode(operator_harness):
    client = operator_harness.client
    headers = _register(client, "opera")
    other_headers = _register(client, "opb")

    first = client.post(
        "/api/alex/agent/chat", headers=headers, json={"message": "hello"}
    )
    assert first.status_code == 200, first.text
    thread_id = first.json()["thread_id"]

    foreign = client.post(
        "/api/alex/agent/chat",
        headers=other_headers,
        json={"message": "read someone else's thread", "thread_id": thread_id},
    )
    assert foreign.status_code == 404
    assert foreign.json()["detail"] == "Chat thread not found"

    advisor_thread = _create_thread(
        operator_harness, _user_id(client, headers), MODE_ADVISOR
    )
    wrong_mode = client.post(
        "/api/alex/agent/chat",
        headers=headers,
        json={"message": "use advisor thread", "thread_id": advisor_thread},
    )
    assert wrong_mode.status_code == 404
    assert wrong_mode.json()["detail"] == "Chat thread not found"
    assert _thread_state(operator_harness, advisor_thread)["roles"] == []
