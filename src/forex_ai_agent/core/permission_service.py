"""Permission-change service (0-4) with audit and level-4 password gate.

This module is the only place that mutates ``User.permission_level``.  It is
called by the human-facing ``POST /alex/permissions`` route, never by an agent
tool.  Level 4 always requires the operator's password, a typed reason and a
bounded lockout after repeated failures; every attempt (including refusals)
writes ``permission_audit``.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Dict, List, Optional
from uuid import UUID

from ..core.permission_manager import PermissionLevel
from ..data.models.governance import ActivityEvent, PermissionAudit

__all__ = [
    "PermissionChangeError",
    "change_permission",
    "lockout_remaining",
    "reset_permission_lockouts",
]

#: Failed level-4 password attempts before a short lockout.
MAX_PASSWORD_FAILURES = 3
LOCKOUT_SECONDS = 60.0
#: Failures older than this are forgotten (a fresh window starts).
FAILURE_WINDOW_SECONDS = 300.0

_failures: Dict[str, List[float]] = {}
_locked_until: Dict[str, float] = {}
_lock = threading.Lock()


class PermissionChangeError(Exception):
    """A refused permission change with an HTTP-ish status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _key(user_id: UUID) -> str:
    return str(user_id)


def _prune(stamps: List[float], now_mono: float) -> List[float]:
    return [s for s in stamps if now_mono - s <= FAILURE_WINDOW_SECONDS]


def lockout_remaining(user_id: UUID) -> float:
    """Seconds until another level-4 attempt is allowed (0 when unlocked)."""
    now_mono = time.monotonic()
    with _lock:
        until = _locked_until.get(_key(user_id), 0.0)
        remaining = max(0.0, until - now_mono)
        if remaining <= 0.0:
            _locked_until.pop(_key(user_id), None)
        return round(remaining, 1)


def reset_permission_lockouts() -> None:
    """Clear in-process failure/lockout state (tests and operator unlock)."""
    with _lock:
        _failures.clear()
        _locked_until.clear()


def _register_password_failure(user_id: UUID) -> int:
    """Record a failed password attempt; return total failures in the window."""
    now_mono = time.monotonic()
    key = _key(user_id)
    with _lock:
        stamps = _prune(_failures.get(key, []), now_mono)
        stamps.append(now_mono)
        _failures[key] = stamps
        if len(stamps) >= MAX_PASSWORD_FAILURES:
            _locked_until[key] = now_mono + LOCKOUT_SECONDS
        return len(stamps)


def _reset_failures(user_id: UUID) -> None:
    with _lock:
        _failures.pop(_key(user_id), None)
        _locked_until.pop(_key(user_id), None)


def _audit_values(
    user,
    *,
    from_level: int,
    to_level: int,
    reason: str,
    ip: Optional[str],
    success: bool,
    detail: Optional[dict] = None,
) -> PermissionAudit:
    return PermissionAudit(
        user_id=user.id,
        from_level=int(from_level),
        to_level=int(to_level),
        reason=reason,
        ip=ip,
        success=bool(success),
        detail=dict(detail or {}),
    )


def _activity(
    user,
    *,
    action: str,
    reason: str,
    severity: str,
    payload: dict,
) -> ActivityEvent:
    return ActivityEvent(
        actor="operator",
        action=action,
        reason=reason,
        category="permission",
        severity=severity,
        payload=payload,
    )


async def _commit_refusal(
    session,
    user,
    *,
    from_level: int,
    to_level: int,
    reason: str,
    ip: Optional[str],
    error: str,
    status_code: int,
    detail: Optional[dict] = None,
    audit_reason: Optional[str] = None,
) -> None:
    """Persist the failed attempt and raise the matching error."""
    payload = {"error": error, **(detail or {})}
    session.add(
        _audit_values(
            user,
            from_level=from_level,
            to_level=to_level,
            reason=audit_reason or reason,
            ip=ip,
            success=False,
            detail=payload,
        )
    )
    session.add(
        _activity(
            user,
            action="permission.change_refused",
            reason=f"permission {from_level}->{to_level} refused: {error}",
            severity="warning",
            payload={"from_level": from_level, "to_level": to_level, **payload},
        )
    )
    await session.commit()
    raise PermissionChangeError(f"{error}", status_code)


async def change_permission(
    session,
    user,
    *,
    level: int,
    reason: str,
    password: Optional[str] = None,
    ip: Optional[str] = None,
    ceiling: Optional[int] = None,
    now: Optional[datetime] = None,
) -> PermissionAudit:
    """Change ``user.permission_level`` after all gates pass.

    ``ceiling`` defaults to ``settings.max_permission_level``.  The env
    ceiling can only lower the maximum, never be exceeded.
    """
    from ..auth import verify_password
    from ..config import get_settings

    try:
        target = int(level)
    except (TypeError, ValueError):
        raise PermissionChangeError("level must be an integer 0-4", 422) from None

    if not (PermissionLevel.OBSERVE <= target <= PermissionLevel.AUTONOMOUS):
        raise PermissionChangeError("level must be between 0 and 4", 422)

    clean_reason = str(reason or "").strip()
    if len(clean_reason) < 3:
        raise PermissionChangeError("a typed reason is required", 422)

    env_ceiling = (
        int(get_settings().max_permission_level)
        if ceiling is None
        else int(ceiling)
    )
    current = int(user.permission_level)

    remaining = lockout_remaining(user.id)
    if remaining > 0:
        await _commit_refusal(
            session,
            user,
            from_level=current,
            to_level=target,
            reason=clean_reason,
            ip=ip,
            error=(
                "permission control is locked after repeated password "
                f"failures; retry in {remaining:.0f}s"
            ),
            status_code=423,
            detail={"lockout_seconds": remaining},
        )

    if target > env_ceiling:
        await _commit_refusal(
            session,
            user,
            from_level=current,
            to_level=target,
            reason=clean_reason,
            ip=ip,
            error=(
                f"level {target} exceeds the environment ceiling "
                f"(ALEX_MAX_PERMISSION_LEVEL={env_ceiling})"
            ),
            status_code=403,
            detail={"ceiling": env_ceiling},
        )

    if target == current:
        audit = _audit_values(
            user,
            from_level=current,
            to_level=target,
            reason=clean_reason,
            ip=ip,
            success=True,
            detail={"changed": False},
        )
        session.add(audit)
        await session.commit()
        await session.refresh(audit)
        return audit

    if target == PermissionLevel.AUTONOMOUS:
        supplied = (
            password.get_secret_value()
            if hasattr(password, "get_secret_value")
            else password
        )
        if not supplied:
            failures = _register_password_failure(user.id)
            await _commit_refusal(
                session,
                user,
                from_level=current,
                to_level=target,
                reason=clean_reason,
                ip=ip,
                error="level 4 requires the operator password",
                status_code=403,
                detail={"attempts": failures},
            )
        if not verify_password(str(supplied), user.password_hash):
            failures = _register_password_failure(user.id)
            locked = lockout_remaining(user.id)
            message = "invalid operator password"
            if locked > 0:
                message += f"; control locked for {locked:.0f}s"
            await _commit_refusal(
                session,
                user,
                from_level=current,
                to_level=target,
                reason=clean_reason,
                ip=ip,
                error=message,
                status_code=403,
                detail={
                    "attempts": failures,
                    "lockout_seconds": locked,
                },
            )
        _reset_failures(user.id)

    user.permission_level = target
    session.add(user)
    audit = _audit_values(
        user,
        from_level=current,
        to_level=target,
        reason=clean_reason,
        ip=ip,
        success=True,
        detail={"changed": True, "at": (now or datetime.utcnow()).isoformat()},
    )
    session.add(audit)
    session.add(
        _activity(
            user,
            action="permission.change",
            reason=f"permission {current}->{target}: {clean_reason}",
            severity="critical" if target == PermissionLevel.AUTONOMOUS else "info",
            payload={
                "from_level": current,
                "to_level": target,
                "ip": ip,
                "reason": clean_reason,
            },
        )
    )
    await session.commit()
    await session.refresh(user)
    await session.refresh(audit)
    return audit
