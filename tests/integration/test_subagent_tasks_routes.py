"""Integration tests for the S7 subagent task HTTP surface."""

from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from forex_ai_agent.agent.subagents import enqueue_task, list_tasks
from forex_ai_agent.config.settings import Settings, get_settings
from forex_ai_agent.core.event_bus import InMemoryEventBus
from forex_ai_agent.data.database import get_session
from forex_ai_agent.data.models import ActivityEvent, AgentTask, Base
from forex_ai_agent.interfaces.api.app import create_app


@pytest.fixture
def tasks_client(tmp_path, monkeypatch):
    db_file = tmp_path / "subagent_tasks.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("MAX_PERMISSION_LEVEL", "3")
    get_settings.cache_clear()

    engine = create_async_engine(url, poolclass=NullPool)
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_session():
        async with maker() as session:
            yield session

    settings = Settings(
        environment="test", database_url=url, max_permission_level=3
    )
    app = create_app(settings=settings, event_bus=InMemoryEventBus())
    app.dependency_overrides[get_session] = override_get_session

    async def setup():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(setup())
    with TestClient(app) as client:
        client.maker = maker  # type: ignore[attr-defined]
        yield client
    get_settings.cache_clear()


def _register(client: TestClient, username: str = "taskuser") -> dict[str, str]:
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


def _assist(client: TestClient, headers: dict[str, str]) -> None:
    res = client.post(
        "/api/alex/permissions",
        headers=headers,
        json={"level": 1, "reason": "S7 subagent task test"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["current_level"] == 1


def _enqueue(client: TestClient, **kwargs) -> str:
    maker = client.maker  # type: ignore[attr-defined]

    async def run():
        async with maker() as session:
            task = await enqueue_task(session, **kwargs)
            return str(task.id)

    return asyncio.run(run())


def _set_status(client: TestClient, task_id: str, status: str) -> None:
    maker = client.maker  # type: ignore[attr-defined]

    async def run():
        async with maker() as session:
            row = await session.get(AgentTask, uuid.UUID(task_id))
            assert row is not None
            row.status = status
            await session.commit()

    asyncio.run(run())


def test_task_routes_require_authentication(tasks_client):
    assert tasks_client.get("/api/alex/tasks").status_code in (401, 403)
    assert tasks_client.post(
        f"/api/alex/tasks/{uuid.uuid4()}/cancel"
    ).status_code in (401, 403)
    assert tasks_client.post(
        f"/api/alex/tasks/{uuid.uuid4()}/resume"
    ).status_code in (401, 403)
    assert tasks_client.post("/api/alex/tasks/cancel-all").status_code in (401, 403)


def test_list_cancel_and_resume_task_flow(tasks_client):
    headers = _register(tasks_client)
    listing = tasks_client.get("/api/alex/tasks", headers=headers)
    assert listing.status_code == 200, listing.text
    body = listing.json()
    assert body["tasks"] == []
    assert body["workers"] == 3
    assert set(body["roles"]) == {
        "ingestor",
        "researcher",
        "backtester",
        "analyst",
        "ops",
    }
    assert "place_order" not in body["allowlists"]["analyst"]

    first = _enqueue(
        tasks_client,
        role="analyst",
        goal="read scorecards",
        inputs={"action": "get_status", "params": {"scope": "all"}},
        parent_thread="thread-a",
        caller_level=1,
    )
    second = _enqueue(
        tasks_client,
        role="ingestor",
        goal="parse manual",
        inputs={"action": "document_parse"},
        caller_level=1,
    )

    listing = tasks_client.get("/api/alex/tasks", headers=headers)
    assert listing.status_code == 200
    tasks = listing.json()["tasks"]
    assert {t["id"] for t in tasks} == {first, second}
    sample = next(t for t in tasks if t["id"] == first)
    assert sample["status"] == "queued"
    assert sample["role"] == "analyst"
    assert sample["inputs"]["action"] == "get_status"
    assert sample["budget_tokens"] > 0
    assert sample["max_steps"] > 0
    assert sample["timeout_seconds"] > 0
    assert sample["permission_level"] <= sample["caller_level"]

    # Level 0 cannot cancel or resume.
    denied = tasks_client.post(
        f"/api/alex/tasks/{first}/cancel", headers=headers
    )
    assert denied.status_code == 403

    _assist(tasks_client, headers)
    cancelled = tasks_client.post(
        f"/api/alex/tasks/{first}/cancel", headers=headers
    )
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["task"]["status"] == "cancelled"

    # Repeat cancel is idempotent.
    repeated = tasks_client.post(
        f"/api/alex/tasks/{first}/cancel", headers=headers
    )
    assert repeated.status_code == 200
    assert repeated.json()["task"]["status"] == "cancelled"

    # Interrupted task can be resumed; done task is a conflict.
    interrupted = _enqueue(
        tasks_client,
        role="analyst",
        goal="recover me",
        inputs={"action": "get_status"},
        caller_level=1,
    )
    _set_status(tasks_client, interrupted, "interrupted")
    resumed = tasks_client.post(
        f"/api/alex/tasks/{interrupted}/resume", headers=headers
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["task"]["status"] == "queued"

    done = _enqueue(
        tasks_client,
        role="analyst",
        goal="already done",
        inputs={"action": "get_status"},
        caller_level=1,
    )
    _set_status(tasks_client, done, "done")
    assert tasks_client.post(
        f"/api/alex/tasks/{done}/cancel", headers=headers
    ).status_code == 409
    assert tasks_client.post(
        f"/api/alex/tasks/{done}/resume", headers=headers
    ).status_code == 409

    missing = tasks_client.post(
        f"/api/alex/tasks/{uuid.uuid4()}/cancel", headers=headers
    )
    assert missing.status_code == 404
    invalid = tasks_client.post(
        "/api/alex/tasks/not-a-uuid/cancel", headers=headers
    )
    assert invalid.status_code == 404

    filtered = tasks_client.get(
        "/api/alex/tasks", headers=headers, params={"status": "cancelled"}
    )
    assert filtered.status_code == 200
    assert filtered.json()["tasks"][0]["id"] == first
    bad_status = tasks_client.get(
        "/api/alex/tasks", headers=headers, params={"status": "bogus"}
    )
    assert bad_status.status_code == 400

    # Activity feed records the delegation and outcome with reasons.
    activity = tasks_client.get("/api/alex/activity", headers=headers)
    assert activity.status_code == 200, activity.text
    events = activity.json().get("events", activity.json())
    actions = {event["action"] for event in events}
    assert "subagent.delegated" in actions
    assert "subagent.task.cancelled" in actions


def test_cancel_all_and_activity_rows(tasks_client):
    headers = _register(tasks_client)
    _assist(tasks_client, headers)
    ids = {
        _enqueue(
            tasks_client,
            role="analyst",
            goal=f"queued {index}",
            inputs={"action": "get_status"},
            caller_level=1,
        )
        for index in range(3)
    }

    res = tasks_client.post("/api/alex/tasks/cancel-all", headers=headers)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["cancelled"] == 3
    assert {task["id"] for task in body["tasks"]} == ids
    assert all(task["status"] == "cancelled" for task in body["tasks"])

    listing = tasks_client.get(
        "/api/alex/tasks", headers=headers, params={"status": "queued"}
    )
    assert listing.status_code == 200
    assert listing.json()["tasks"] == []

    maker = tasks_client.maker  # type: ignore[attr-defined]

    async def inspect():
        async with maker() as session:
            events = list(
                (
                    await session.execute(
                        select(ActivityEvent).where(
                            ActivityEvent.category == "subagent"
                        )
                    )
                )
                .scalars()
                .all()
            )
            rows = await list_tasks(session)
            return events, rows

    events, rows = asyncio.run(inspect())
    assert len(rows) == 3
    assert sum(e.action == "subagent.task.cancelled" for e in events) == 3
    assert all(rows[i].status == "cancelled" for i in range(3))
