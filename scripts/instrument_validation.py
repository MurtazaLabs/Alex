"""Instrument validation ladder CLI (plan 5.1.4).

Record evidence for a new instrument and inspect its live-rights ladder.
This tool NEVER changes ``instruments.validation_state``: promoting an
instrument to ``live_approved`` remains a human-only database action after
the ladder is green and a named sign-off is on file.

Examples:

  python scripts/instrument_validation.py status --symbol XAU/USD
  python scripts/instrument_validation.py record-stage --symbol XAU/USD \
      --stage backtest --evidence "{\"data_years\": 2.4, \"trades\": 180}"
  python scripts/instrument_validation.py record-trade --symbol XAU/USD \
      --key paper-001 --opened 2026-11-02T09:00:00Z \
      --closed 2026-11-02T12:00:00Z --pnl 8.25
  python scripts/instrument_validation.py signoff --symbol XAU/USD \
      --approver murtaza --declaration "gold paper evidence reviewed"

Output is ASCII-only.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.instruments.validation import (  # noqa: E402
    STAGE_ORDER,
    ValidationLadderStore,
    default_ladder_path,
    summarize,
)


def _print_status(status) -> None:
    print(summarize(status))
    print("  note: validation_state is unchanged; promotion is human-only")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default=str(default_ladder_path(ROOT)),
                        help="ladder JSONL path")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="show one instrument's ladder")
    status.add_argument("--symbol", required=True)
    status.add_argument("--json", action="store_true")

    listing = sub.add_parser("list", help="show every instrument in the log")
    listing.add_argument("--json", action="store_true")

    stage = sub.add_parser("record-stage", help="record backtest/walk-forward/...")
    stage.add_argument("--symbol", required=True)
    stage.add_argument("--stage", required=True, choices=[
        name for name in STAGE_ORDER
        if name not in ("paper", "human_signoff")
    ])
    stage.add_argument("--evidence", default="{}",
                       help="JSON object with the stage's required evidence")
    stage.add_argument("--failed", action="store_true",
                       help="record a failure instead of a pass")
    stage.add_argument("--note", default="")

    trade = sub.add_parser("record-trade", help="record one closed paper trade")
    trade.add_argument("--symbol", required=True)
    trade.add_argument("--key", required=True, help="unique trade/order key")
    trade.add_argument("--opened", required=True, help="ISO timestamp")
    trade.add_argument("--closed", required=True, help="ISO timestamp")
    trade.add_argument("--pnl", type=float, default=0.0)
    trade.add_argument("--evidence", default="{}",
                       help="optional JSON object (caps, strategy, ...)")

    signoff = sub.add_parser(
        "signoff", help="record a human sign-off (prior stages must pass)"
    )
    signoff.add_argument("--symbol", required=True)
    signoff.add_argument("--approver", required=True)
    signoff.add_argument("--declaration", required=True)
    signoff.add_argument("--evidence", default="{}")

    args = parser.parse_args()
    store = ValidationLadderStore(Path(args.path))

    try:
        if args.command == "status":
            result = store.status(args.symbol)
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                _print_status(result)
            return 0

        if args.command == "list":
            results = store.status_for_all()
            if args.json:
                print(json.dumps([r.to_dict() for r in results], indent=2))
            elif not results:
                print("no instruments recorded")
            else:
                for result in results:
                    _print_status(result)
            return 0

        if args.command == "record-stage":
            evidence = json.loads(args.evidence)
            if not isinstance(evidence, dict):
                raise ValueError("--evidence must be a JSON object")
            event = store.record_stage(
                args.symbol,
                args.stage,
                passed=not args.failed,
                evidence=evidence,
                note=args.note,
            )
            print(f"recorded {event['stage']} for {event['symbol']}: "
                  f"passed={event['passed']}")
            _print_status(store.status(args.symbol))
            return 0

        if args.command == "record-trade":
            evidence = json.loads(args.evidence)
            if not isinstance(evidence, dict):
                raise ValueError("--evidence must be a JSON object")
            event = store.record_paper_trade(
                args.symbol,
                trade_key=args.key,
                opened_at=args.opened,
                closed_at=args.closed,
                pnl=args.pnl,
                evidence=evidence,
            )
            print(f"recorded paper trade {event['trade_key']} "
                  f"for {event['symbol']}")
            _print_status(store.status(args.symbol))
            return 0

        if args.command == "signoff":
            evidence = json.loads(args.evidence)
            if not isinstance(evidence, dict):
                raise ValueError("--evidence must be a JSON object")
            event = store.record_signoff(
                args.symbol,
                approver=args.approver,
                declaration=args.declaration,
                evidence=evidence,
            )
            print(f"sign-off recorded for {event['symbol']} "
                  f"by {args.approver} at {datetime.utcnow().isoformat()}Z")
            _print_status(store.status(args.symbol))
            print("  next: a human sets validation_state=live_approved "
                  "(API deliberately refuses this)")
            return 0
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
