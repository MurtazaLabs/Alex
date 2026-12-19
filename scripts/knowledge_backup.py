"""Create / list / restore S5 backups (SQLite + vault + knowledge files).

ASCII output only (Windows console).  The API is never required.

Usage:
  python scripts/knowledge_backup.py --create
  python scripts/knowledge_backup.py --list
  python scripts/knowledge_backup.py --restore data/backups/alex-backup-....zip --target .
  python scripts/knowledge_backup.py --restore ... --target . --force

Run a restore with the app stopped.  Existing files are left untouched
unless ``--force`` is passed; files outside the archive are never deleted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.knowledge.backup import (  # noqa: E402
    create_backup,
    list_backups,
    restore_backup,
)


def _create(args: argparse.Namespace) -> int:
    result = create_backup(retention_days=args.retention_days)
    print("BACKUP CREATED")
    print(f"  file:      {result['path']}")
    print(f"  size:      {result['size_bytes']} bytes")
    print(f"  sha256:    {result['sha256']}")
    print(f"  created:   {result['created_at']}")
    if result.get("pruned"):
        print(f"  pruned:    {', '.join(result['pruned'])}")
    return 0


def _list(args: argparse.Namespace) -> int:
    rows = list_backups()
    if not rows:
        print("No backups found.")
        return 0
    print(f"{len(rows)} backup(s):")
    for row in rows:
        print(
            f"  {row['filename']}  {row['size_bytes']} bytes  "
            f"{row['modified_at']}"
        )
    return 0


def _restore(args: argparse.Namespace) -> int:
    target = Path(args.target or ROOT)
    result = restore_backup(args.restore, target, force=bool(args.force))
    print("BACKUP RESTORED")
    print(f"  archive:   {args.restore}")
    print(f"  target:    {result['target']}")
    print(f"  files:     {result['restored']}")
    print(f"  created:   {result['created_at']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--create", action="store_true", help="create a backup now")
    group.add_argument("--list", action="store_true", help="list backups")
    group.add_argument("--restore", metavar="ZIP", help="restore a backup zip")
    parser.add_argument(
        "--target",
        default=str(ROOT),
        help="directory to restore into (default: repo root)",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=None,
        help="delete backups older than this many days (default: settings)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files during restore",
    )
    args = parser.parse_args()
    if args.create:
        return _create(args)
    if args.list:
        return _list(args)
    return _restore(args)


if __name__ == "__main__":
    raise SystemExit(main())
