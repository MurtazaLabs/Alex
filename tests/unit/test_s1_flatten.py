"""S1: weekend flatten — plan, guarded close, verify zero exposure.

The point of these tests is the safety property, not a happy path: a dry
run must never write, an unauthorized adapter must refuse without touching
the book, each ticket is closed at most once, and "flat" is only ever
reported after a fresh broker read says so.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from forex_ai_agent.brokers.base import OrderAck
from forex_ai_agent.instruments.flatten import (
    flatten_due,
    flatten_positions,
    is_authorized_to_close,
    matching_positions,
    verify_flat,
)
from forex_ai_agent.instruments.spec import EUR_USD_SPEC, XAU_USD_SPEC

FRIDAY_IN_BUFFER = datetime(2026, 11, 6, 20, 30, 0)
FRIDAY_BEFORE = datetime(2026, 11, 6, 20, 10, 0)
WEDNESDAY = datetime(2026, 11, 4, 10, 0, 0)


def _position(ticket: int, symbol: str = "XAUUSDm", volume: float = 0.02):
    return SimpleNamespace(
        ticket=ticket,
        symbol=symbol,
        volume=volume,
        price_open=4000.0,
        sl=3994.0,
        magic=314160,
    )


class _Adapter:
    def __init__(self, positions=(), *, level: int = 4, shadow: bool = False,
                 close_status: str = "CLOSED"):
        self._positions = list(positions)
        self.permission_level = level
        self.shadow_mode = shadow
        self.close_status = close_status
        self.close_calls = []

    def positions(self):
        return list(self._positions)

    def close_position(self, ticket: int, volume=None):
        self.close_calls.append(int(ticket))
        if self.close_status.upper() == "CLOSED":
            self._positions = [p for p in self._positions if p.ticket != ticket]
        return OrderAck(
            sent=self.close_status.upper() == "CLOSED",
            status=self.close_status,
            retcode=10009 if self.close_status.upper() == "CLOSED" else 10004,
            ticket=int(ticket),
        )


class TestPlanning:
    def test_gold_is_due_inside_the_buffer(self):
        check = flatten_due(XAU_USD_SPEC, FRIDAY_IN_BUFFER)
        assert check.due is True
        assert check.in_buffer is True

    def test_gold_is_not_due_before_the_buffer(self):
        check = flatten_due(XAU_USD_SPEC, FRIDAY_BEFORE)
        assert check.due is False
        assert check.in_buffer is False

    def test_eurusd_is_never_force_flattened(self):
        check = flatten_due(EUR_USD_SPEC, FRIDAY_IN_BUFFER)
        assert check.due is False

    def test_matching_accepts_canonical_and_broker_symbols(self):
        rows = [
            _position(1, "XAUUSDm"),
            _position(2, "XAU/USD"),
            _position(3, "EURUSDm"),
        ]
        assert [p.ticket for p in matching_positions(rows, XAU_USD_SPEC)] == [1, 2]

    def test_verify_flat_reports_remaining_tickets(self):
        adapter = _Adapter([_position(5), _position(6, "EURUSDm")])
        assert verify_flat(adapter, XAU_USD_SPEC) == (5,)


class TestAuthorization:
    def test_level_four_with_shadow_off_is_authorized(self):
        assert is_authorized_to_close(_Adapter(level=4, shadow=False)) is True

    def test_shadow_on_is_not_authorized(self):
        assert is_authorized_to_close(_Adapter(level=4, shadow=True)) is False

    def test_level_three_is_not_authorized(self):
        assert is_authorized_to_close(_Adapter(level=3, shadow=False)) is False


class TestExecution:
    def test_dry_run_never_closes(self):
        adapter = _Adapter([_position(1), _position(2)])
        result = flatten_positions(adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER)
        assert result.dry_run is True
        assert result.planned == (1, 2)
        assert result.closed == ()
        assert result.remaining == (1, 2)
        assert result.flat is False
        assert adapter.close_calls == []

    def test_execute_closes_each_ticket_once_and_proves_flat(self):
        adapter = _Adapter([_position(1), _position(2)])
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.closed == (1, 2)
        assert result.failed == ()
        assert result.remaining == ()
        assert result.flat is True and result.ok is True
        assert adapter.close_calls == [1, 2]

    def test_execute_ignores_other_instruments(self):
        adapter = _Adapter([_position(1, "XAUUSDm"), _position(2, "EURUSDm")])
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.closed == (1,)
        assert adapter.close_calls == [1]
        assert adapter.positions()[0].ticket == 2

    def test_unauthorized_execute_refuses_without_writing(self):
        adapter = _Adapter([_position(1)], level=3)
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.refusal == "WRITE_GATE_CLOSED"
        assert result.flat is False and result.ok is False
        assert result.closed == ()
        assert adapter.close_calls == []

    def test_shadow_on_execute_refuses_without_writing(self):
        adapter = _Adapter([_position(1)], shadow=True)
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.refusal == "WRITE_GATE_CLOSED"
        assert adapter.close_calls == []

    def test_failed_close_is_reported_not_retried(self):
        adapter = _Adapter([_position(9)], close_status="REJECTED")
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.closed == ()
        assert [ticket for ticket, _ in result.failed] == [9]
        assert result.remaining == (9,)
        assert result.flat is False
        assert adapter.close_calls == [9]  # exactly one attempt

    def test_mixed_book_closes_only_gold_and_reports_failures(self):
        adapter = _Adapter([_position(1), _position(2, "EURUSDm")])
        adapter.close_status = "REJECTED"
        result = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        )
        assert result.planned == (1,)
        assert result.failed != ()
        assert result.flat is False
        assert result.to_dict()["failed"][0]["ticket"] == 1

    def test_result_serializes_ascii_safe_values(self):
        adapter = _Adapter([_position(1)])
        payload = flatten_positions(
            adapter, XAU_USD_SPEC, FRIDAY_IN_BUFFER, execute=True
        ).to_dict()
        assert payload["symbol"] == "XAU/USD"
        assert payload["deadline"] == "2026-11-06T21:00:00"
        assert payload["flat"] is True
