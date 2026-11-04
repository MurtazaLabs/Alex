"""Machine-generated capability manifest ("what Alex can and cannot do").

The manifest is built from the live tool registry, the permission ladder, the
mandate, the instrument registry and the live-window status.  It is injected
into system prompts and rendered in Settings, so Alex reports capabilities
from code instead of guessing.

It is strictly read-only.  Capability awareness never changes a permission
level, the mandate, an instrument's enablement or the live gate.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

from ..core.permission_manager import PermissionLevel
from ..execution.risk_mandate import ACTIVE_MANDATE

__all__ = [
    "FEATURE_FLAGS",
    "LEVEL_AUTHORITY",
    "build_capability_manifest",
    "format_capability_brief",
    "permission_level_matrix",
]


#: Feature switches shown in the manifest.  Update per delivery stage; a
#: ``False`` value is an honest statement that the feature is not wired yet.
FEATURE_FLAGS: Dict[str, bool] = {
    "instrument_registry": True,
    "permission_audit": True,
    "activity_feed": True,
    "capability_registry": True,
    "capital_policy": False,
    "gold_validation_ladder": False,
    "knowledge_documents": False,
    "advisor_chat": False,
    "subagents": False,
    "obsidian_memory": False,
}

#: Human-readable authority granted by each level.  Tool diffs are generated
#: from the registry; these lines capture non-tool state authority.
LEVEL_AUTHORITY: Dict[int, List[str]] = {
    PermissionLevel.OBSERVE: [
        "read market data, analyse, backtest and research",
    ],
    PermissionLevel.ASSIST: [
        "create strategy drafts, experiments and hypotheses",
    ],
    PermissionLevel.PAPER: [
        "manage paper trading and paper-enabled instruments",
    ],
    PermissionLevel.EXECUTION: [
        "prepare live order intents; cannot send them",
    ],
    PermissionLevel.AUTONOMOUS: [
        "execute per the signed window and deterministic mandate",
        "never bypass the broker gate, window, risk state or kill switch",
    ],
}


def _registry_tools() -> List[Any]:
    """All tool definitions from the registry (order preserved)."""
    from ..agent.tools import get_tool_registry

    return list(get_tool_registry(PermissionLevel.AUTONOMOUS).list_tools())


def _tool_row(tool: Any) -> Dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "required_level": int(tool.min_permission_level),
    }


def permission_level_matrix() -> List[Dict[str, Any]]:
    """Per-level capability diff generated from the tool registry."""
    tools = _registry_tools()
    rows: List[Dict[str, Any]] = []
    for level in range(PermissionLevel.OBSERVE, PermissionLevel.AUTONOMOUS + 1):
        available = [
            t for t in tools if int(t.min_permission_level) <= level
        ]
        newly_granted = [
            t for t in tools if int(t.min_permission_level) == level
        ]
        rows.append(
            {
                "level": level,
                "label": PermissionLevel.label(level),
                "tools_available": [t.name for t in available],
                "new_tools": [t.name for t in newly_granted],
                "authority": list(LEVEL_AUTHORITY.get(level, [])),
                "live_authority": level == PermissionLevel.AUTONOMOUS,
                "requires_password": level == PermissionLevel.AUTONOMOUS,
            }
        )
    return rows


def _instrument_row(instrument: Any) -> Dict[str, Any]:
    return {
        "symbol": instrument.symbol,
        "broker_symbol": instrument.broker_symbol,
        "asset_class": instrument.asset_class,
        "quote_currency": instrument.quote_currency,
        "validation_state": instrument.validation_state,
        "enabled_paper": bool(instrument.enabled_paper),
        "enabled_demo": bool(instrument.enabled_demo),
        "enabled_live": bool(instrument.enabled_live),
        "risk_cap_pct": float(instrument.risk_cap_pct),
        "cluster": instrument.cluster,
        "spec_version": int(instrument.spec_version),
    }


def _window_payload(window: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not window:
        return {"status": "unavailable", "active": False, "source": None}
    state = window.get("state") or {}
    return {
        "status": state.get("status", "unknown"),
        "active": bool(window.get("active")),
        "remaining_days": window.get("remaining_days", 0.0),
        "window_id": state.get("window_id"),
        "signoff_active": bool(window.get("signoff_active")),
        "source": "logs/live_window",
    }


def build_capability_manifest(
    current_level: int,
    *,
    ceiling: Optional[int] = None,
    instruments: Iterable[Any] = (),
    window: Optional[Dict[str, Any]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build the self-awareness manifest for the current permission level."""
    level = max(
        PermissionLevel.OBSERVE,
        min(int(current_level), PermissionLevel.AUTONOMOUS),
    )
    effective = level
    env_ceiling = (
        PermissionLevel.AUTONOMOUS if ceiling is None else int(ceiling)
    )
    if ceiling is not None:
        effective = min(level, max(0, env_ceiling))

    tools = _registry_tools()
    available = [
        t for t in tools if int(t.min_permission_level) <= effective
    ]
    locked = [t for t in tools if int(t.min_permission_level) > effective]

    instrument_rows = [_instrument_row(i) for i in instruments]
    live_authority = effective >= PermissionLevel.AUTONOMOUS

    blockers: List[str] = []
    if effective < PermissionLevel.AUTONOMOUS:
        blockers.append(
            "Live order execution requires permission level 4 "
            f"(effective level {effective})."
        )
    if ceiling is not None and env_ceiling < PermissionLevel.AUTONOMOUS:
        blockers.append(
            "Environment ceiling ALEX_MAX_PERMISSION_LEVEL="
            f"{env_ceiling} prevents raising the level above {env_ceiling}."
        )
    if window is None:
        blockers.append("Live window status is unavailable.")
    elif not window.get("active"):
        blockers.append("No active signed E4 live window; live orders are blocked.")
    for row in instrument_rows:
        if not row["enabled_live"]:
            blockers.append(
                f"{row['symbol']} live trading is disabled "
                f"(validation_state={row['validation_state']})."
            )

    cannot: List[Dict[str, Any]] = [
        {
            "name": t.name,
            "description": t.description,
            "required_level": int(t.min_permission_level),
            "reason": (
                "requires permission level "
                f"{int(t.min_permission_level)}"
            ),
        }
        for t in locked
    ]
    cannot.extend(
        [
            {
                "name": "change_permission_level",
                "description": "Change its own or anyone else's permission level.",
                "required_level": None,
                "reason": "human-only action; Alex may request, never grant",
            },
            {
                "name": "edit_risk_mandate",
                "description": "Edit the mandate's deterministic risk constants.",
                "required_level": None,
                "reason": "code change reviewed by the human",
            },
            {
                "name": "bypass_live_gate",
                "description": (
                    "Place live orders outside the signed E4 window, broker "
                    "gate, risk state or kill switch."
                ),
                "required_level": PermissionLevel.AUTONOMOUS,
                "reason": "deterministic gates are independent of the LLM",
            },
        ]
    )

    features = dict(FEATURE_FLAGS)
    features["gold_live"] = any(
        row["enabled_live"] and row["asset_class"] == "metal"
        for row in instrument_rows
    )

    generated_at = (now or datetime.utcnow()).replace(microsecond=0)
    return {
        "identity": {"name": "Alex", "kind": "bounded autonomous trading system"},
        "generated_at": generated_at.isoformat() + "Z",
        "permission": {
            "current_level": level,
            "effective_level": effective,
            "ceiling": env_ceiling,
            "label": PermissionLevel.label(effective),
            "live_authority": live_authority,
        },
        "capabilities": {
            "can": [_tool_row(t) for t in available],
            "cannot": cannot,
        },
        "blockers": blockers,
        "mandate": ACTIVE_MANDATE.to_dict(),
        "live_gate": {
            "requires_permission_level": PermissionLevel.AUTONOMOUS,
            "requires_active_window": True,
            "window_active": bool(window and window.get("active")),
            "requires_clean_risk_state": True,
            "requires_armed_governor": True,
            "requires_approval_token": True,
        },
        "window": _window_payload(window),
        "instruments": instrument_rows,
        "features": features,
    }


def format_capability_brief(
    manifest: Dict[str, Any], *, max_tools: int = 60
) -> str:
    """Compact prompt block; the manifest remains the full source of truth."""
    permission = manifest.get("permission", {})
    can = manifest.get("capabilities", {}).get("can", [])
    cannot = manifest.get("capabilities", {}).get("cannot", [])
    can_names = [row.get("name", "") for row in can][:max_tools]
    locked = [
        f"{row.get('name')} (level {row.get('required_level')})"
        for row in cannot
        if row.get("required_level") is not None
    ][:max_tools]
    blockers = manifest.get("blockers", [])
    lines = [
        f"- Permission: {permission.get('label', '?')} "
        f"(effective {permission.get('effective_level', '?')}, "
        f"ceiling {permission.get('ceiling', '?')}); "
        f"live authority: {'YES' if permission.get('live_authority') else 'no'}.",
        "- Tools available now: " + (", ".join(can_names) or "none") + ".",
        "- Tools locked: " + (", ".join(locked) or "none") + ".",
        "- You cannot change permissions, edit the mandate or bypass the live gate.",
        "- Blockers: " + (" | ".join(blockers) if blockers else "none") + ".",
    ]
    return "\n".join(lines)
