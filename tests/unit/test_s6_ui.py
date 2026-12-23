"""S6 step 7: Operator/Advisor chat toggle, citations and capability flag."""

from __future__ import annotations

from pathlib import Path

from forex_ai_agent.core.capabilities import (
    FEATURE_FLAGS,
    build_capability_manifest,
)

ROOT = Path(__file__).resolve().parents[2]
CHAT_JS = ROOT / "alex-ui" / "js" / "pages" / "chat.js"


def _chat() -> str:
    return CHAT_JS.read_text(encoding="utf-8")


def test_chat_has_operator_and_advisor_toggle() -> None:
    src = _chat()
    assert 'id="chat-mode-operator"' in src
    assert 'id="chat-mode-advisor"' in src
    assert 'data-mode="operator"' in src
    assert 'data-mode="advisor"' in src
    assert "Advisor · read-only" in src
    assert "setMode('operator')" in src
    assert "setMode('advisor')" in src


def test_chat_uses_mode_specific_endpoints_and_thread_ids() -> None:
    src = _chat()
    assert "'/alex/agent/chat'" in src
    assert "'/advisor/chat'" in src
    assert "threadIds" in src
    assert "const activeMode = mode;" in src
    assert "const body = { message: text };" in src
    assert "body.thread_id = threadIds[activeMode];" in src
    assert "res.thread_id" in src
    # A stale thread id is cleared so the next send can start a fresh thread.
    assert "if (err.status === 404) threadIds[activeMode] = null;" in src


def test_chat_renders_citations_and_read_only_state() -> None:
    src = _chat()
    assert "res.citations" in src
    assert "c.citation" in src
    assert "Citations (untrusted document text)" in src
    assert "citationList" in src
    # Advisor replies never show tool badges or confirmation controls.
    assert "advisor ? [] : (res.tools_used || [])" in src
    assert "if (!advisor && res.pending_confirmation)" in src


def test_chat_keeps_separate_transcripts_per_mode() -> None:
    src = _chat()
    assert 'id="chat-msgs-operator"' in src
    assert 'id="chat-msgs-advisor"' in src
    assert "pane.classList.toggle('hidden', !active)" in src
    assert "msgsEl(activeMode)" in src


def test_advisor_chat_capability_flag_is_enabled() -> None:
    assert FEATURE_FLAGS["advisor_chat"] is True
    manifest = build_capability_manifest(0)
    assert manifest["features"]["advisor_chat"] is True
