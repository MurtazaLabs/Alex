"""Async SQLAlchemy engine, session factory and helpers."""
from __future__ import annotations

from typing import AsyncGenerator, Optional

from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ..config import get_settings
from .models import Base as ModelsBase

settings = get_settings()

_engine = None
_session_factory: Optional[async_sessionmaker] = None


def is_sqlite(url: str) -> bool:
    """Whether a database URL targets a SQLite file / memory."""
    return url.startswith("sqlite")


def _build_engine_kwargs(url: str) -> dict:
    kwargs: dict = {"echo": False, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        # SQLite (especially aiosqlite) doesn't support pre-ping well
        kwargs.pop("pool_pre_ping", None)
    return kwargs


def create_engine_and_factory(database_url: Optional[str] = None):
    """(Re)initialize the global async engine and session factory."""
    global _engine, _session_factory
    url = database_url or settings.database_url
    _engine = create_async_engine(url, **_build_engine_kwargs(url))
    if is_sqlite(url):
        @event.listens_for(_engine.sync_engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            """Use WAL for concurrent readers and a short busy timeout."""
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=5000")
            finally:
                cursor.close()

    _session_factory = async_sessionmaker(
        _engine, class_=AsyncSession, expire_on_commit=False
    )
    return _engine


def get_engine():
    """Return the process-wide async engine, creating it on first use."""
    if _engine is None:
        create_engine_and_factory()
    return _engine


def get_session_factory() -> async_sessionmaker:
    """Return the process-wide session factory, creating it on first use."""
    if _session_factory is None:
        create_engine_and_factory()
    return _session_factory


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields a database session."""
    async with get_session_factory()() as session:
        yield session


async def init_db(database_url: Optional[str] = None) -> None:
    """
    Create all tables directly from the ORM metadata.

    Intended for scripts and tests. Production uses Alembic migrations.
    """
    engine = create_engine_and_factory(database_url)
    async with engine.begin() as conn:
        await conn.run_sync(ModelsBase.metadata.create_all)


async def dispose_engine() -> None:
    """Dispose the global engine, releasing pooled connections."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
