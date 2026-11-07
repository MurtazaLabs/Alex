"""Integration test: Alembic migrations run cleanly on a fresh database."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

DB_PATH = Path(__file__).parent / "test_migrations.db"


@pytest.fixture
def alembic_env(tmp_path, monkeypatch):
    """Point DATABASE_URL at a temporary SQLite file and run migrations."""
    db_file = tmp_path / "migration_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    cfg = Config(str(Path(__file__).resolve().parent.parent.parent / "alembic.ini"))
    return cfg


def test_upgrade_head_creates_all_tables(alembic_env):
    command.upgrade(alembic_env, "head")

    # Verify tables were created by inspecting alembic's own version table
    cfg = alembic_env
    import sqlite3

    url = cfg.get_main_option("sqlalchemy.url")
    db_path = url.replace("sqlite+aiosqlite:///", "")
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()

    assert "alembic_version" in tables
    assert "pairs" in tables
    assert "market_data" in tables
    assert "signals" in tables
    assert "events" in tables
    assert "paper_trades" in tables


def test_gold_spec_correction_upgrades_only_the_s0_row(alembic_env):
    """0003 moves the gold digits/point to the live broker values.

    Simulate a database seeded by S0 (digits=2, point=0.01) and prove the
    correction lands on gold only; EUR/USD must be untouched.
    """
    import sqlite3

    import pytest

    cfg = alembic_env
    command.upgrade(cfg, "0002")
    db_path = cfg.get_main_option("sqlalchemy.url").replace(
        "sqlite+aiosqlite:///", ""
    )
    conn = sqlite3.connect(db_path)
    conn.execute(
        "UPDATE instruments SET digits=2, point=0.01, spec_version=1 "
        "WHERE symbol='XAU/USD'"
    )
    conn.commit()
    conn.close()

    command.upgrade(cfg, "head")

    conn = sqlite3.connect(db_path)
    gold = conn.execute(
        "SELECT digits, point, spec_version FROM instruments "
        "WHERE symbol='XAU/USD'"
    ).fetchone()
    eur = conn.execute(
        "SELECT digits, point, spec_version FROM instruments "
        "WHERE symbol='EUR/USD'"
    ).fetchone()
    conn.close()

    assert gold[0] == 3
    assert float(gold[1]) == pytest.approx(0.001)
    assert gold[2] == 2
    assert eur[0] == 5
    assert float(eur[1]) == pytest.approx(0.00001)
    assert eur[2] == 1


def test_capital_policy_is_seeded_once_and_dropped(alembic_env):
    """0004 seeds the active S2 policy and downgrade removes the table."""
    import json
    import sqlite3

    cfg = alembic_env
    command.upgrade(cfg, "head")
    db_path = cfg.get_main_option("sqlalchemy.url").replace(
        "sqlite+aiosqlite:///", ""
    )
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT version, is_active, config FROM capital_policy"
    ).fetchall()
    conn.close()

    assert len(rows) == 1
    version, active, raw_config = rows[0]
    assert version == "1.0"
    assert active == 1
    config = json.loads(raw_config)
    assert config["version"] == "1.0"
    assert len(config["tiers"]) == 5
    assert config["drawdown_modifier"]["floor_pct"] == 0.10

    command.downgrade(cfg, "0003")
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert "capital_policy" not in tables


def test_knowledge_tables_are_created_and_dropped(alembic_env):
    """0005 adds the S5 document tables without touching earlier schema."""
    import sqlite3

    cfg = alembic_env
    command.upgrade(cfg, "head")
    db_path = cfg.get_main_option("sqlalchemy.url").replace(
        "sqlite+aiosqlite:///", ""
    )
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()

    assert {"documents", "document_chunks", "document_actions"} <= tables
    # Earlier slices are untouched.
    assert {"pairs", "signals", "capital_policy"} <= tables

    command.downgrade(cfg, "0004")
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert "documents" not in tables
    assert "document_chunks" not in tables
    assert "document_actions" not in tables
    assert "capital_policy" in tables


def test_downgrade_drops_all_tables(alembic_env):
    command.upgrade(alembic_env, "head")
    command.downgrade(alembic_env, "base")

    import sqlite3

    url = alembic_env.get_main_option("sqlalchemy.url")
    db_path = url.replace("sqlite+aiosqlite:///", "")
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert "pairs" not in tables
