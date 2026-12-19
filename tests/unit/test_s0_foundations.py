"""S0 foundations: instrument registry, permission audit, capability manifest.

These tests pin the safety contract: the registry seeds gold as non-live, the
capability manifest never claims authority above the environment ceiling, and
the only permission-change path is human-facing and audited.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from forex_ai_agent.auth import get_password_hash
from forex_ai_agent.core.capabilities import (
    build_capability_manifest,
    format_capability_brief,
    permission_level_matrix,
)
from forex_ai_agent.core.permission_service import (
    PermissionChangeError,
    change_permission,
    lockout_remaining,
    reset_permission_lockouts,
)
from forex_ai_agent.data.models import User
from forex_ai_agent.data.repositories import (
    ActivityEventRepository,
    InstrumentRepository,
    PermissionAuditRepository,
)
from forex_ai_agent.instruments.registry import (
    ensure_default_instruments,
    normalize_symbol,
)
from forex_ai_agent.interfaces.api.routes.instruments import (
    InstrumentCreate,
    InstrumentUpdate,
    create_instrument,
    delete_instrument,
    update_instrument,
)


@pytest.fixture(autouse=True)
def _clear_lockouts():
    reset_permission_lockouts()
    yield
    reset_permission_lockouts()


@pytest.fixture(scope="module")
def password_hash() -> str:
    return get_password_hash("correct-horse-battery")


async def _make_user(
    session, password_hash: str, *, level: int = 0, suffix: str = "1"
) -> User:
    user = User(
        username=f"s0-user-{suffix}",
        email=f"s0-user-{suffix}@example.com",
        password_hash=password_hash,
        permission_level=level,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


# ---------------------------------------------------------------------------
# Instrument registry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("EUR/USD", "EUR/USD"),
        ("eurusd", "EUR/USD"),
        ("eur-usd", "EUR/USD"),
        ("  xauusd ", "XAU/USD"),
        ("XAU/USD", "XAU/USD"),
    ],
)
def test_normalize_symbol(raw: str, expected: str) -> None:
    assert normalize_symbol(raw) == expected


@pytest.mark.parametrize("raw", ["EUR", "EUR/USDD", "XAUUSDm", "", "123456"])
def test_normalize_symbol_rejects_broker_suffix_and_garbage(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_symbol(raw)


@pytest.mark.asyncio
async def test_seed_default_instruments_is_idempotent_and_gold_is_not_live(
    session,
) -> None:
    created = await ensure_default_instruments(session)
    assert {instrument.symbol for instrument in created} == {
        "EUR/USD",
        "XAU/USD",
    }

    assert await ensure_default_instruments(session) == []

    repo = InstrumentRepository(session)
    eur = await repo.get_by_symbol("EUR/USD")
    gold = await repo.get_by_symbol("XAU/USD")
    assert eur is not None and gold is not None

    assert eur.validation_state == "live_approved"
    assert eur.enabled_live is True
    assert gold.validation_state == "unvalidated"
    assert gold.enabled_paper is True
    assert gold.enabled_live is False
    assert gold.risk_cap_pct == Decimal("0.25")
    assert gold.cluster == "USD"
    assert gold.contract_size == Decimal("100")
    # S1 correction (live broker read): XAUUSDm digits=3, point=0.001.
    assert gold.digits == 3
    assert gold.pip_size == Decimal("0.001")
    assert gold.spec_version == 2
    assert gold.weekend_flatten is True
    assert gold.news_blackout["minutes_before"] == 15

    assert [i.symbol for i in await repo.list_enabled("live")] == ["EUR/USD"]


# ---------------------------------------------------------------------------
# Governance repositories
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_permission_audit_and_activity_are_appended(session, password_hash):
    user = await _make_user(session, password_hash, suffix="audit")
    audits = PermissionAuditRepository(session)
    activity = ActivityEventRepository(session)

    await audits.record(
        user_id=user.id,
        from_level=0,
        to_level=3,
        reason="prepare live intents",
        ip="127.0.0.1",
        success=True,
    )
    await audits.record(
        user_id=user.id,
        from_level=0,
        to_level=4,
        reason="no password",
        success=False,
        detail={"error": "password required"},
    )
    await activity.record(
        actor="operator",
        action="permission.change",
        reason="test entry",
        category="permission",
    )

    rows = await audits.recent(limit=10, user_id=user.id)
    assert len(rows) == 2
    assert rows[0].success is False
    assert rows[1].success is True

    events = await activity.recent(limit=10, category="permission")
    assert len(events) == 1
    assert events[0].actor == "operator"
    assert events[0].reason == "test entry"


# ---------------------------------------------------------------------------
# Capability manifest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_capability_manifest_respects_permission_and_ceiling(session):
    await ensure_default_instruments(session)
    instruments = await InstrumentRepository(session).list_all()

    level0 = build_capability_manifest(
        0, ceiling=4, instruments=instruments, window={"active": False}
    )
    assert level0["permission"]["effective_level"] == 0
    assert level0["permission"]["live_authority"] is False
    assert any("XAU/USD live trading is disabled" in b for b in level0["blockers"])
    assert any("permission level 4" in b for b in level0["blockers"])
    assert level0["capabilities"]["cannot"]

    ceiling2 = build_capability_manifest(
        4, ceiling=2, instruments=instruments, window={"active": True}
    )
    assert ceiling2["permission"]["current_level"] == 4
    assert ceiling2["permission"]["effective_level"] == 2
    assert ceiling2["permission"]["live_authority"] is False
    assert any("ALEX_MAX_PERMISSION_LEVEL=2" in b for b in ceiling2["blockers"])

    level4 = build_capability_manifest(
        4, ceiling=4, instruments=instruments, window={"active": True}
    )
    assert level4["permission"]["live_authority"] is True
    assert not any("permission level 4" in b for b in level4["blockers"])
    assert not any("No active signed E4" in b for b in level4["blockers"])
    assert any("XAU/USD live trading is disabled" in b for b in level4["blockers"])
    assert level4["features"]["gold_live"] is False


def test_permission_level_matrix_is_generated_from_tool_registry() -> None:
    matrix = permission_level_matrix()
    assert [row["level"] for row in matrix] == [0, 1, 2, 3, 4]
    assert matrix[0]["new_tools"]
    assert matrix[1]["new_tools"]
    assert matrix[4]["live_authority"] is True
    assert matrix[4]["requires_password"] is True
    assert set(matrix[0]["tools_available"]).issubset(
        set(matrix[1]["tools_available"])
    )


def test_capability_brief_is_prompt_ready() -> None:
    from forex_ai_agent.agent.prompts import AGENT_LOOP_SYSTEM

    manifest = build_capability_manifest(0, ceiling=4, window={"active": False})
    brief = format_capability_brief(manifest)
    assert "live authority: no" in brief
    assert "Blockers:" in brief
    assert "change permissions" in brief

    prompt = AGENT_LOOP_SYSTEM.format(
        tool_docs="- get_market_data(...)",
        capabilities=brief,
        max_steps=8,
        question="What is the spread?",
    )
    assert "CAPABILITY CONTEXT" in prompt
    assert brief in prompt


def test_permission_change_is_not_reachable_from_agent_tools() -> None:
    from forex_ai_agent.agent.tools import ToolRegistry

    names = {tool.name for tool in ToolRegistry(4).list_tools()}
    assert not {"change_permission", "set_permission", "set_permission_level"} & names

    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "forex_ai_agent"
        / "agent"
        / "tools.py"
    ).read_text(encoding="utf-8")
    assert "permission_service" not in source
    assert "change_permission" not in source


# ---------------------------------------------------------------------------
# Permission service
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_change_permission_low_levels_are_audited(session, password_hash):
    user = await _make_user(session, password_hash, suffix="low")

    audit = await change_permission(
        session, user, level=1, reason="allow experiments", ip="127.0.0.1", ceiling=4
    )
    assert audit.success is True
    assert user.permission_level == 1

    rows = await PermissionAuditRepository(session).recent(user_id=user.id)
    assert rows[0].from_level == 0
    assert rows[0].to_level == 1
    events = await ActivityEventRepository(session).recent(
        category="permission", actor="operator"
    )
    assert any(e.action == "permission.change" for e in events)


@pytest.mark.asyncio
async def test_level4_requires_password_and_locks_after_failures(
    session, password_hash
):
    user = await _make_user(session, password_hash, suffix="pw")
    await change_permission(session, user, level=1, reason="start", ceiling=4)

    with pytest.raises(PermissionChangeError) as missing:
        await change_permission(
            session, user, level=4, reason="go live", password=None, ceiling=4
        )
    assert missing.value.status_code == 403
    assert user.permission_level == 1

    for _ in range(3):
        with pytest.raises(PermissionChangeError):
            await change_permission(
                session, user, level=4, reason="go live", password="wrong", ceiling=4
            )
    assert lockout_remaining(user.id) > 0

    with pytest.raises(PermissionChangeError) as locked:
        await change_permission(
            session,
            user,
            level=4,
            reason="go live",
            password="correct-horse-battery",
            ceiling=4,
        )
    assert locked.value.status_code == 423
    assert user.permission_level == 1

    rows = await PermissionAuditRepository(session).recent(limit=20, user_id=user.id)
    assert sum(1 for row in rows if row.success is False) == 5


@pytest.mark.asyncio
async def test_level4_succeeds_with_password_after_reset(session, password_hash):
    user = await _make_user(session, password_hash, suffix="ok")
    reset_permission_lockouts()

    audit = await change_permission(
        session,
        user,
        level=4,
        reason="signed window starts",
        password="correct-horse-battery",
        ip="10.0.0.5",
        ceiling=4,
    )
    assert audit.success is True
    assert audit.detail["changed"] is True
    assert user.permission_level == 4
    assert lockout_remaining(user.id) == 0


@pytest.mark.asyncio
async def test_environment_ceiling_blocks_level4(session, password_hash):
    user = await _make_user(session, password_hash, suffix="ceil")

    with pytest.raises(PermissionChangeError) as exc:
        await change_permission(
            session,
            user,
            level=4,
            reason="try anyway",
            password="correct-horse-battery",
            ceiling=3,
        )
    assert exc.value.status_code == 403
    assert user.permission_level == 0
    assert lockout_remaining(user.id) == 0


@pytest.mark.asyncio
async def test_noop_change_is_audited_without_password(session, password_hash):
    user = await _make_user(session, password_hash, level=2, suffix="noop")

    audit = await change_permission(
        session, user, level=2, reason="confirm level", ceiling=4
    )
    assert audit.detail["changed"] is False
    assert user.permission_level == 2


# ---------------------------------------------------------------------------
# Instrument routes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_instrument_forces_non_live(session, password_hash):
    user = await _make_user(session, password_hash, level=2, suffix="inst")
    read = await create_instrument(
        InstrumentCreate(
            symbol="audusd",
            asset_class="fx",
            contract_size=Decimal("100000"),
            digits=5,
            point=Decimal("0.00001"),
        ),
        session=session,
        current_user=user,
    )
    assert read.symbol == "AUD/USD"
    assert read.broker_symbol == "AUDUSD"
    assert read.validation_state == "unvalidated"
    assert read.enabled_live is False

    with pytest.raises(ValidationError):
        InstrumentCreate(
            symbol="NZUUSD",
            asset_class="fx",
            contract_size=Decimal("100000"),
            digits=5,
            point=Decimal("0.00001"),
            enabled_live=True,  # extra="forbid"
        )


@pytest.mark.asyncio
async def test_create_instrument_rejects_risk_above_mandate():
    with pytest.raises(ValidationError):
        InstrumentCreate(
            symbol="GBP/USD",
            asset_class="fx",
            contract_size=Decimal("100000"),
            digits=5,
            point=Decimal("0.00001"),
            risk_cap_pct=Decimal("0.50"),
        )


@pytest.mark.asyncio
async def test_gold_cannot_be_enabled_live_through_api(session, password_hash):
    await ensure_default_instruments(session)
    user = await _make_user(session, password_hash, level=3, suffix="gold")
    gold = await InstrumentRepository(session).get_by_symbol("XAU/USD")

    with pytest.raises(HTTPException) as live:
        await update_instrument(
            gold.id,
            InstrumentUpdate(enabled_live=True),
            session=session,
            current_user=user,
        )
    assert live.value.status_code == 409

    with pytest.raises(HTTPException) as promote:
        await update_instrument(
            gold.id,
            InstrumentUpdate(validation_state="live_approved"),
            session=session,
            current_user=user,
        )
    assert promote.value.status_code == 403

    read = await update_instrument(
        gold.id,
        InstrumentUpdate(validation_state="backtested"),
        session=session,
        current_user=user,
    )
    assert read.validation_state == "backtested"
    assert read.enabled_live is False


@pytest.mark.asyncio
async def test_delete_blocks_live_instrument_and_allows_paper_one(
    session, password_hash
):
    await ensure_default_instruments(session)
    user = await _make_user(session, password_hash, level=2, suffix="del")
    repo = InstrumentRepository(session)

    eur = await repo.get_by_symbol("EUR/USD")
    with pytest.raises(HTTPException) as blocked:
        await delete_instrument(eur.id, session=session, current_user=user)
    assert blocked.value.status_code == 409

    created = await create_instrument(
        InstrumentCreate(
            symbol="nzdusd",
            asset_class="fx",
            contract_size=Decimal("100000"),
            digits=5,
            point=Decimal("0.00001"),
        ),
        session=session,
        current_user=user,
    )
    await delete_instrument(created.id, session=session, current_user=user)
    assert await repo.get(created.id) is None


@pytest.mark.asyncio
async def test_instrument_mutations_write_activity(session, password_hash):
    user = await _make_user(session, password_hash, level=2, suffix="act")
    await create_instrument(
        InstrumentCreate(
            symbol="usdchf",
            asset_class="fx",
            contract_size=Decimal("100000"),
            digits=5,
            point=Decimal("0.00001"),
        ),
        session=session,
        current_user=user,
    )
    events = await ActivityEventRepository(session).recent(category="instrument")
    assert any(e.action == "instrument.create" for e in events)
    assert all(e.reason for e in events)
