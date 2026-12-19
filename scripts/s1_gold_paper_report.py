"""Gold paper-stage report (plan 5.1.4, stage 3).

Reads CLOSED paper trades for an instrument from the database and prints
the ladder's paper evidence: trade count, day span, PnL, win rate,
expectancy, profit factor, drawdown and risk per trade.

``--ingest`` appends only unseen trade keys to the validation ladder
(``data/validation_ladder.jsonl`` by default).  That makes the report the
single honest bridge from "paper trades happened" to "the ladder knows".

It never creates, edits or closes a trade and cannot promote anything.

Usage:
  .venv311/Scripts/python.exe scripts/s1_gold_paper_report.py
  .venv311/Scripts/python.exe scripts/s1_gold_paper_report.py --ingest
  .venv311/Scripts/python.exe scripts/s1_gold_paper_report.py --json

ASCII output only (cp1252 console safe).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.instruments.validation import (  # noqa: E402
    default_ladder_path,
)


def _console() -> None:
    """Best-effort UTF-8 console so a report never dies on cp1252."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - not every stream supports it
            pass


async def _run(args: argparse.Namespace) -> int:
    from forex_ai_agent.data.database import dispose_engine, get_session_factory
    from forex_ai_agent.instruments.paper_report import (
        aggregate_paper_trades,
        ingest_paper_trades,
        load_closed_paper_trades,
        render_paper_report,
    )
    from forex_ai_agent.instruments.validation import (
        ValidationLadderStore,
        summarize,
    )

    since = None
    if args.since:
        try:
            since = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
        except ValueError:
            print(f"error: --since is not an ISO timestamp: {args.since!r}")
            return 2

    try:
        async with get_session_factory()() as session:
            records = await load_closed_paper_trades(
                session, args.symbol, since=since
            )
    except Exception as exc:  # noqa: BLE001 - a missing table is a report
        print(f"error: cannot read paper_trades: {type(exc).__name__}: {exc}")
        print("note: initialise the database with `python -m scripts.init_db`; "
              "an empty report is honest, a fabricated one is not")
        return 2
    finally:
        try:
            await dispose_engine()
        except Exception:  # noqa: BLE001
            pass

    report = aggregate_paper_trades(records, args.symbol)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"\n=== {report.symbol} PAPER STAGE ===\n")
        print(render_paper_report(report))
        if not report.ready:
            print(
                "\nnext: keep paper trading until the sample reaches "
                f"{report.trades_required} trades over "
                f"{report.days_required} calendar days; nothing else counts"
            )

    if args.ingest:
        store = ValidationLadderStore(Path(args.ladder))
        summary = ingest_paper_trades(store, args.symbol, report.trades)
        print(
            f"\nladder: {store.path}\n"
            f"  seen {summary['seen']} closed paper trades, "
            f"recorded {summary['recorded']} new key(s), "
            f"skipped {summary['skipped_existing']} already on file"
        )
        print(summarize(store.status(args.symbol)))
    else:
        print(
            "\nnote: report only. Pass --ingest to record unseen keys in "
            f"{Path(args.ladder)}"
        )
    return 0


def main() -> int:
    _console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAU/USD")
    parser.add_argument("--since", default="", help="ISO timestamp (closed_at >=)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="append unseen closed trades to the validation ladder",
    )
    parser.add_argument(
        "--ladder",
        default=str(default_ladder_path(ROOT)),
        help="validation ladder JSONL path",
    )
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
