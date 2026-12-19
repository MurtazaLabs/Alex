"""Sync the one-way Obsidian vault and queue inbox notes for ingestion.

Usage:
  python scripts/obsidian_mirror.py --sync
  python scripts/obsidian_mirror.py --sync --scan-inbox
  python scripts/obsidian_mirror.py --scan-inbox --process
  python scripts/obsidian_mirror.py --stats
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.data.database import get_session_factory  # noqa: E402
from forex_ai_agent.knowledge.ingestion import DocumentIngestionAgent  # noqa: E402
from forex_ai_agent.knowledge.obsidian import ObsidianMirror, scan_inbox  # noqa: E402
from forex_ai_agent.knowledge.service import document_stats  # noqa: E402


async def _run(args: argparse.Namespace) -> int:
    if args.sync:
        result = await ObsidianMirror().sync_all()
        print("VAULT SYNCED")
        print(f"  vault:  {result.vault_dir}")
        for key, value in sorted(result.generated.items()):
            print(f"  {key}: {value}")
        if result.errors:
            print("  warnings:")
            for error in result.errors:
                print(f"    - {error}")

    if args.scan_inbox:
        result = await scan_inbox()
        print("INBOX SCANNED")
        print(f"  scanned:       {result['scanned']}")
        print(f"  queued:        {result['queued']}")
        print(f"  deduplicated:  {result['deduplicated']}")
        for error in result.get("errors", []):
            print(f"  warning:       {error}")

    if args.process:
        result = await DocumentIngestionAgent().run_until_empty(
            max_documents=args.max_documents
        )
        print("INGESTION")
        print(f"  processed: {result['processed']}")
        for item in result["documents"]:
            print(
                f"    {item.get('filename')}: {item.get('status')} "
                f"({item.get('chunks', 0)} chunks, "
                f"{item.get('proposals', 0)} proposals)"
            )

    if args.stats:
        async with get_session_factory()() as session:
            stats = await document_stats(session)
        print("KNOWLEDGE STATS")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true", help="regenerate the vault")
    parser.add_argument(
        "--scan-inbox", action="store_true", help="queue files dropped in 90 Inbox"
    )
    parser.add_argument(
        "--process", action="store_true", help="drain queued documents now"
    )
    parser.add_argument(
        "--max-documents", type=int, default=20, help="bound for --process"
    )
    parser.add_argument("--stats", action="store_true", help="print document counts")
    args = parser.parse_args()
    if not any((args.sync, args.scan_inbox, args.process, args.stats)):
        parser.print_help()
        return 0
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
