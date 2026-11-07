"""Nightly restic-free backups: SQLite + Obsidian vault + knowledge store.

A backup is a single zip with a manifest.  The database is copied through
SQLite's online backup API (consistent under WAL), then zipped with the
vault and the content-addressed knowledge files.  The restore path validates
the manifest, rejects path traversal/symlinks and refuses to overwrite an
existing tree unless ``force=True``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from ..config import get_settings

__all__ = [
    "BackupError",
    "BACKUP_FORMAT",
    "create_backup",
    "create_backup_from_settings",
    "database_path_from_url",
    "list_backups",
    "prune_backups",
    "restore_backup",
]

logger = logging.getLogger(__name__)

BACKUP_FORMAT = "alex-backup-v1"
_BACKUP_GLOB = "alex-backup-*.zip"
_MAX_RESTORE_BYTES = 2 * 1024 * 1024 * 1024


class BackupError(RuntimeError):
    """A backup or restore could not be completed safely."""


def database_path_from_url(database_url: Optional[str] = None) -> Path:
    """Resolve a SQLite URL to its on-disk path."""
    url = database_url or get_settings().database_url
    try:
        from sqlalchemy.engine import make_url

        parsed = make_url(url)
    except Exception as exc:  # noqa: BLE001
        raise BackupError(f"Could not parse DATABASE_URL: {exc}") from exc
    if not parsed.drivername.startswith("sqlite"):
        raise BackupError(
            "S5 backups support the local SQLite database only; "
            f"DATABASE_URL is {parsed.drivername!r}"
        )
    name = parsed.database
    if not name or name == ":memory:":
        raise BackupError("The configured SQLite database has no on-disk file")
    path = Path(name)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_sqlite(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise BackupError(f"Database file not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(source), timeout=30)
    dst = sqlite3.connect(str(destination))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def _ignore(_directory: str, names: List[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in {"__pycache__", ".git"}:
            ignored.add(name)
        elif name.endswith((".tmp", ".wal", ".shm")):
            ignored.add(name)
        elif name.startswith(".alex-") or name.startswith(".staging-"):
            ignored.add(name)
    return ignored


def _write_manifest(staging: Path, **values: Any) -> Path:
    manifest = {
        "format": BACKUP_FORMAT,
        "created_at": values["created_at"],
        "database": values.get("database"),
        "vault": values.get("vault"),
        "knowledge": values.get("knowledge"),
        "retention_days": values.get("retention_days"),
        "file_count": sum(
            1 for path in staging.rglob("*") if path.is_file()
        ),
    }
    path = staging / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _zip_tree(staging: Path, target: Path) -> None:
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(staging).as_posix())


def prune_backups(
    backup_dir: Path | str,
    retention_days: int = 30,
    *,
    now: Optional[datetime] = None,
    keep: Optional[str] = None,
) -> List[str]:
    """Delete ``alex-backup-*.zip`` older than the retention window."""
    directory = Path(backup_dir)
    if not directory.is_dir():
        return []
    at = now or datetime.utcnow()
    cutoff = at - timedelta(days=max(1, int(retention_days)))
    removed: List[str] = []
    for path in sorted(directory.glob(_BACKUP_GLOB)):
        if keep and path.name == keep:
            continue
        try:
            modified = datetime.utcfromtimestamp(path.stat().st_mtime)
        except OSError:
            continue
        if modified < cutoff:
            try:
                path.unlink()
                removed.append(path.name)
            except OSError as exc:  # noqa: BLE001 - keep the backup
                logger.warning("backup_prune_failed %s: %s", path.name, exc)
    return removed


def create_backup(
    *,
    database_url: Optional[str] = None,
    db_path: Optional[Path | str] = None,
    vault_dir: Optional[Path | str] = None,
    knowledge_dir: Optional[Path | str] = None,
    backup_dir: Optional[Path | str] = None,
    retention_days: Optional[int] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Create one zip and prune expired backups."""
    settings = get_settings()
    at = now or datetime.utcnow()
    target_dir = Path(backup_dir or settings.backup_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    retention = int(
        retention_days
        if retention_days is not None
        else settings.backup_retention_days
    )
    source_db = Path(db_path) if db_path else database_path_from_url(database_url)
    vault = Path(vault_dir or settings.obsidian_vault_dir)
    knowledge = Path(knowledge_dir or settings.knowledge_dir)

    stamp = at.strftime("%Y%m%dT%H%M%SZ")
    staging = target_dir / f".staging-{stamp}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        db_copy = staging / source_db.name
        _copy_sqlite(source_db, db_copy)
        db_info = {
            "path": source_db.name,
            "sha256": _sha256_file(db_copy),
            "size_bytes": db_copy.stat().st_size,
        }

        vault_info: Optional[Dict[str, Any]] = None
        if vault.is_dir():
            vault_target = staging / "obsidian_vault"
            shutil.copytree(vault, vault_target, ignore=_ignore)
            vault_info = {
                "path": "obsidian_vault",
                "files": sum(1 for p in vault_target.rglob("*") if p.is_file()),
            }

        knowledge_info: Optional[Dict[str, Any]] = None
        files_dir = knowledge / "files"
        if files_dir.is_dir():
            knowledge_target = staging / "knowledge" / "files"
            shutil.copytree(files_dir, knowledge_target, ignore=_ignore)
            knowledge_info = {
                "path": "knowledge/files",
                "files": sum(
                    1 for p in knowledge_target.rglob("*") if p.is_file()
                ),
            }

        _write_manifest(
            staging,
            created_at=at.isoformat(timespec="seconds") + "Z",
            database=db_info,
            vault=vault_info,
            knowledge=knowledge_info,
            retention_days=retention,
        )
        target = target_dir / f"alex-backup-{stamp}.zip"
        counter = 1
        while target.exists():
            target = target_dir / f"alex-backup-{stamp}-{counter}.zip"
            counter += 1
        _zip_tree(staging, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    removed = prune_backups(
        target_dir, retention, now=at, keep=target.name
    )
    return {
        "path": str(target),
        "filename": target.name,
        "size_bytes": target.stat().st_size,
        "sha256": _sha256_file(target),
        "database": db_info,
        "vault": vault_info,
        "knowledge": knowledge_info,
        "pruned": removed,
        "created_at": at.isoformat(timespec="seconds") + "Z",
    }


def create_backup_from_settings() -> Dict[str, Any]:
    return create_backup()


def list_backups(backup_dir: Optional[Path | str] = None) -> List[Dict[str, Any]]:
    directory = Path(backup_dir or get_settings().backup_dir)
    if not directory.is_dir():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(directory.glob(_BACKUP_GLOB), reverse=True):
        try:
            stat = path.stat()
        except OSError:
            continue
        rows.append(
            {
                "filename": path.name,
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_at": datetime.utcfromtimestamp(
                    stat.st_mtime
                ).isoformat(timespec="seconds") + "Z",
            }
        )
    return rows


def _safe_member(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or not path.parts:
        raise BackupError(f"Unsafe absolute path in backup: {name!r}")
    if path.parts[0].endswith(":"):
        raise BackupError(f"Unsafe drive path in backup: {name!r}")
    if any(part in {"", ".", ".."} for part in path.parts):
        raise BackupError(f"Unsafe traversal path in backup: {name!r}")
    return path


def _extract_archive(archive_path: Path, staging: Path) -> Dict[str, Any]:
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        total = sum(member.file_size for member in members)
        if total > _MAX_RESTORE_BYTES:
            raise BackupError(
                f"Backup expands to {total / (1024 ** 3):.1f} GB; refusing"
            )
        for member in members:
            path = _safe_member(member.filename)
            mode = (member.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise BackupError(f"Symlink in backup is not allowed: {member.filename}")
            target = staging.joinpath(*path.parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
    manifest_path = staging / "manifest.json"
    if not manifest_path.is_file():
        raise BackupError("Backup has no manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BackupError(f"Backup manifest is unreadable: {exc}") from exc
    if manifest.get("format") != BACKUP_FORMAT:
        raise BackupError(
            f"Unsupported backup format {manifest.get('format')!r}"
        )
    db_info = manifest.get("database") or {}
    if db_info.get("sha256") and db_info.get("path"):
        db_file = staging / db_info["path"]
        if not db_file.is_file():
            raise BackupError("Backup manifest names a missing database file")
        actual = _sha256_file(db_file)
        if actual != db_info["sha256"]:
            raise BackupError(
                "Database checksum mismatch: the backup is corrupt"
            )
    return manifest


def restore_backup(
    archive_path: Path | str,
    target_root: Path | str,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    """Restore a backup into ``target_root``.

    ``target_root`` is the directory that will contain the database file,
    ``obsidian_vault/`` and ``knowledge/files/``.  Existing files are a hard
    error unless ``force`` is set; nothing outside the archive is deleted.
    """
    archive_file = Path(archive_path)
    if not archive_file.is_file():
        raise BackupError(f"Backup not found: {archive_file}")
    target = Path(target_root)
    staging = Path(tempfile.mkdtemp(prefix="alex-restore-"))
    try:
        manifest = _extract_archive(archive_file, staging)
        sources = [
            path
            for path in staging.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        ]
        conflicts = [
            target / path.relative_to(staging)
            for path in sources
            if (target / path.relative_to(staging)).exists()
        ]
        if conflicts and not force:
            preview = ", ".join(str(path) for path in conflicts[:5])
            raise BackupError(
                f"{len(conflicts)} target file(s) already exist "
                f"(first: {preview}); pass --force to overwrite"
            )
        restored = 0
        for path in sources:
            destination = target / path.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            restored += 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {
        "restored": restored,
        "target": str(target),
        "created_at": manifest.get("created_at"),
        "database": manifest.get("database"),
        "vault": manifest.get("vault"),
        "knowledge": manifest.get("knowledge"),
    }
