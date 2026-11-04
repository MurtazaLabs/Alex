"""Gold weekend flatten (plan D7 / section 5.1.3).

Reports whether gold must be flat and which tickets are still open.  With
``--execute`` it closes every gold position exactly once through the
broker's double-gated write path (level 4 + shadow off) and prints the
post-close broker read as proof of zero exposure.

Dry-run is the default and never writes.  There is no retry loop: a failed
close is reported for a human to inspect.

Usage:
  .venv311/Scripts/python.exe scripts/s1_gold_flatten.py
  .venv311/Scripts/python.exe scripts/s1_gold_flatten.py --execute \
      --reason "Friday pre-weekend flatten"

ASCII output only (cp1252 console safe).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LOG_DIR = ROOT / "logs" / "gold_flatten"


def _console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    _console()
    from forex_ai_agent.brokers import MT5Adapter
    from forex_ai_agent.config import get_settings
    from forex_ai_agent.core.permission_manager import (
        PermissionLevel,
        PermissionManager,
    )
    from forex_ai_agent.instruments.flatten import (
        flatten_due,
        flatten_positions,
        matching_positions,
    )
    from forex_ai_agent.instruments.spec import instrument_spec_for

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAU/USD")
    parser.add_argument("--execute", action="store_true",
                        help="close open positions (level 4, shadow off)")
    parser.add_argument("--reason", default="",
                        help="human reason; required with --execute")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.execute and not args.reason.strip():
        print("REFUSED: --reason is required with --execute "
              "(this is a human risk decision)")
        return 2

    spec = instrument_spec_for(args.symbol)
    if spec is None:
        print(f"REFUSED: unknown instrument {args.symbol!r}")
        return 2

    settings = get_settings()
    level = (
        PermissionLevel.AUTONOMOUS if args.execute else PermissionLevel.OBSERVE
    )
    ctor_kwargs = {}
    if settings.mt5_login and settings.mt5_password and settings.mt5_server:
        ctor_kwargs.update(
            login=int(settings.mt5_login),
            password=settings.mt5_password,
            server=settings.mt5_server,
        )
    if settings.mt5_path:
        ctor_kwargs["path"] = settings.mt5_path

    adapter = MT5Adapter(
        PermissionManager(level),
        shadow_mode=not args.execute,
        **ctor_kwargs,
    )
    try:
        adapter.connect()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: cannot connect to the MT5 terminal: {exc}")
        return 2

    now = datetime.utcnow()
    check = flatten_due(spec, now)
    print(f"\n=== WEEKEND FLATTEN - {spec.symbol} ({spec.broker_symbol}) ===\n")
    print(f"  now (UTC):    {now.isoformat(timespec='seconds')}")
    print(f"  flatten:       due={check.due} in_buffer={check.in_buffer} "
          f"reason={check.reason}")
    print(f"  deadline:      "
          f"{check.deadline.isoformat() if check.deadline else 'n/a'}")
    print(f"  write gate:    level={adapter.permission_level} "
          f"shadow={adapter.shadow_mode}")

    if args.execute:
        result = flatten_positions(adapter, spec, now, execute=True)
    else:
        result = flatten_positions(adapter, spec, now, execute=False)
        open_now = matching_positions(adapter.positions(), spec)
        print(f"  open tickets:  {[int(p.ticket) for p in open_now] or 'none'}")
        print("  dry run: nothing was written (pass --execute to close)")

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    elif args.execute:
        print(f"  planned:       {list(result.planned) or 'none'}")
        print(f"  closed:        {list(result.closed) or 'none'}")
        if result.failed:
            print(f"  FAILED:        {list(result.failed)}")
        print(f"  remaining:     {list(result.remaining) or 'none'}")
        print(f"  flat:          {result.flat}")
        if result.refusal:
            print(f"  refusal:       {result.refusal}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    path = LOG_DIR / f"gold_flatten_{stamp}.json"
    payload = result.to_dict()
    payload["reason"] = args.reason.strip()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  evidence:      {path}")

    if args.execute and not result.flat:
        print("\nRESULT: FAIL - gold exposure remains; inspect the broker now")
        return 1
    print("\nRESULT: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
