"""S3 UI restructure: smoke tests and safety invariants.

The SPA is plain scripts with no build step, so these tests read the exact
files the browser loads.  They pin the narrow S3 surface:

* Chat · Monitor · MT5 · Instruments · Risk · Research · Knowledge · Settings
* no manual order entry anywhere in the UI
* the kill switch and permission badge live in the persistent top bar
* Settings carries the 0-4 ladder, password re-auth and audit
* dead page modules are not loaded

The backend read-only helpers are also tested here: open stop risk fails
closed and the closed-equity curve never invents floating P&L.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from forex_ai_agent.interfaces.api.routes.alex import (
    equity_curve_points,
    serialized_positions,
)

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "alex-ui"
PAGES = UI / "js" / "pages"

FINAL_NAV = [
    "chat",
    "monitor",
    "mt5",
    "instruments",
    "risk",
    "research",
    "knowledge",
    "settings",
]

DEAD_PAGES = {
    "dashboard",
    "markets",
    "signals",
    "trading",
    "strategies",
    "experiments",
    "account",
}


def _index() -> str:
    return (UI / "index.html").read_text(encoding="utf-8")


def _page_scripts() -> list[str]:
    return re.findall(r'<script src="js/pages/([a-z0-9_]+)\.js', _index())


def _load(name: str) -> str:
    return (PAGES / f"{name}.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Navigation and page smoke
# ---------------------------------------------------------------------------


def test_only_the_eight_s3_pages_are_loaded() -> None:
    scripts = _page_scripts()
    assert scripts == FINAL_NAV
    assert set(scripts).isdisjoint(DEAD_PAGES)
    for name in scripts:
        path = PAGES / f"{name}.js"
        assert path.is_file(), f"{name}.js is referenced but missing"
        source = path.read_text(encoding="utf-8")
        assert f"Router.register('{name}'" in source, (
            f"{name}.js does not register the expected route"
        )


def test_shell_nav_is_the_final_surface_in_order() -> None:
    shell = (UI / "js" / "shell.js").read_text(encoding="utf-8")
    block = shell.split("const NAV = [", 1)[1].split("];", 1)[0]
    ids = re.findall(r"id:\s*'([a-z0-9_]+)'", block)
    assert ids == FINAL_NAV
    for dead in DEAD_PAGES:
        assert f"id: '{dead}'" not in block


def test_dead_page_modules_are_not_loaded_anywhere() -> None:
    index = _index()
    for dead in DEAD_PAGES:
        assert f"js/pages/{dead}.js" not in index, f"{dead}.js is still loaded"
    # The old control panel must not remain as a hidden route registration.
    loaded = "\n".join(_load(name) for name in FINAL_NAV)
    for dead in DEAD_PAGES:
        assert f"Router.register('{dead}'" not in loaded


# ---------------------------------------------------------------------------
# No manual order entry
# ---------------------------------------------------------------------------


def test_ui_has_no_manual_order_entry() -> None:
    loaded = "\n".join(_load(name) for name in FINAL_NAV)
    forbidden = (
        "/execution/intent",
        "/execution/tokens/grant",
        "/execution/token/consume",
        "createIntent",
        "send_order",
    )
    for token in forbidden:
        assert token not in loaded, f"manual order path leaked into UI: {token}"


def test_kill_switch_is_persistent_from_every_page() -> None:
    index = _index()
    shell = (UI / "js" / "shell.js").read_text(encoding="utf-8")
    assert 'id="btn-kill"' in index
    assert 'id="tb-perm"' in index
    assert 'id="live-banner"' in index
    assert 'id="tb-feed"' in index and 'id="tb-llm"' in index
    assert "el('btn-kill').addEventListener('click', killSwitch)" in shell
    assert "API.post('/execution/governor/trip'" in shell
    assert "modal.confirm" in shell
    # A trip is never silently cleared by the UI.
    assert "governor/arm" not in shell


def test_permission_badge_and_level4_banner() -> None:
    shell = (UI / "js" / "shell.js").read_text(encoding="utf-8")
    assert "API.get('/alex/permissions')" in shell
    assert "live_authority" in shell
    banner = re.search(r"id=\"live-banner\"[^>]*class=\"([^\"]+)\"", _index())
    assert banner and "hidden" in banner.group(1)


# ---------------------------------------------------------------------------
# S3 page contracts
# ---------------------------------------------------------------------------


def test_settings_exposes_audited_0_to_4_ladder() -> None:
    settings = _load("settings")
    assert "data-level=" in settings
    assert "row.level === 4" in settings  # the danger branch is explicit
    assert "Operator password" in settings
    assert "type=\"password\"" in settings
    assert "reason" in settings
    assert "API.post('/alex/permissions'" in settings
    assert "recent_audit" in settings
    assert "capabilities" in settings
    assert "set-cap-cannot" in settings
    assert "level4_password_required" in settings


def test_risk_page_uses_the_enforced_policy_shape() -> None:
    risk = _load("risk")
    assert "API.get('/alex/policy')" in risk
    assert "drawdown_modifier" in risk
    assert "mandate" in risk
    assert "tiers" in risk
    assert "equity-curve" in risk
    assert "governor/audit" in risk
    # No mutation path on the risk page.
    assert "API.post(" not in risk
    assert "API.patch(" not in risk


def test_monitor_is_read_only() -> None:
    monitor = _load("monitor")
    assert "API.get('/alex/positions')" in monitor
    assert "API.get('/alex/activity" in monitor
    assert "API.get('/execution/governor/status')" in monitor
    assert "API.get('/execution/window/status')" in monitor
    assert "API.get('/alex/director/queue')" in monitor
    assert "API.post(" not in monitor
    assert "API.patch(" not in monitor
    assert "API.delete(" not in monitor


def test_instruments_has_staged_enablement_but_no_live_promotion() -> None:
    instruments = _load("instruments")
    assert "API.post('/alex/instruments'" in instruments
    assert "API.patch(" in instruments
    assert "API.delete(" in instruments
    assert "enabled_paper" in instruments
    assert "enabled_demo" in instruments
    assert "Disable live" in instruments
    # The UI must never send the two fields that could promote live.
    assert "enabled_live: true" not in instruments
    assert "validation_state: 'live_approved'" not in instruments
    assert "validation_state: \"live_approved\"" not in instruments
    assert "live_approved is not reachable here" in instruments


def test_knowledge_page_uses_real_s5_endpoints() -> None:
    knowledge = _load("knowledge")
    assert "S5" in knowledge
    assert "API.upload('/alex/knowledge/documents'" in knowledge
    assert "API.get('/alex/knowledge/documents')" in knowledge
    assert "API.post('/alex/knowledge/search'" in knowledge
    assert "API.post('/alex/knowledge/vault/sync" in knowledge
    assert "untrusted" in knowledge.lower()
    assert "Upload arrives in S5" not in knowledge
    assert "API.get('/alex/capabilities')" in knowledge


# ---------------------------------------------------------------------------
# Backend read-only helpers
# ---------------------------------------------------------------------------


def _pos(symbol: str, volume: float, open_price: float, sl: float):
    return SimpleNamespace(
        id="1", symbol=symbol, side="LONG", volume=volume,
        open_price=open_price, current_price=open_price, sl=sl, tp=None,
        profit=0.0, swap=0.0, commission=0.0, magic=0,
        comment="", open_time=datetime(2026, 11, 4, 8, 0),
    )


def test_serialized_positions_verifies_instrument_aware_stop_risk() -> None:
    payload = serialized_positions([
        _pos("EURUSDm", 0.03, 1.1000, 1.0960),   # 40 pips * $10/pip = $12
        _pos("XAUUSDm", 0.02, 4000.00, 3994.00),  # $6 * 100 * 0.02 = $12
    ])
    assert payload["count"] == 2
    assert payload["risk_verified"] is True
    assert payload["open_stop_risk_usd"] == 24.0
    assert payload["clusters"] == {"USD": 24.0}
    assert payload["positions"][0]["canonical_symbol"] == "EUR/USD"
    assert payload["positions"][1]["canonical_symbol"] == "XAU/USD"


def test_serialized_positions_fails_closed_without_a_stop() -> None:
    payload = serialized_positions([_pos("EURUSDm", 0.03, 1.1000, 0.0)])
    assert payload["count"] == 1
    assert payload["risk_verified"] is False
    assert payload["open_stop_risk_usd"] is None
    assert payload["clusters"] is None


def test_serialized_positions_unknown_symbol_is_unverified() -> None:
    payload = serialized_positions([_pos("ZZZUSDm", 0.10, 1.0, 0.9)])
    assert payload["risk_verified"] is False
    assert payload["open_stop_risk_usd"] is None
    assert payload["positions"][0]["stop_risk_usd"] is None


def test_equity_curve_uses_closed_deal_cash_flow_only() -> None:
    today = date(2026, 11, 4)
    deals = [
        {"time": datetime(2026, 11, 2, 12, 0), "profit": 8.0, "commission": -0.5, "swap": -0.2},
        {"time": datetime(2026, 11, 3, 12, 0), "profit": 2.0, "commission": 0.0, "swap": 0.0},
    ]
    points = equity_curve_points(1009.3, deals, days=7, today=today)
    # implied start = 1009.3 - (8 - 0.5 - 0.2 + 2) = 1000.0
    assert points[0]["equity"] == 1000.0
    assert points[-1]["equity"] == 1009.3
    assert points[-1]["date"] == "2026-11-03"


def test_equity_curve_without_deals_is_a_single_honest_point() -> None:
    points = equity_curve_points(5000.0, [], days=30, today=date(2026, 11, 4))
    assert points == [{"date": "2026-11-04", "equity": 5000.0}]
