"""S2: deterministic capital-policy and $5k demo sizing report.

Plan section 5.2: equity tiers, the drawdown modifier, the min-capital
math and the promotion/demotion gates.  This script is read-only: it does
not touch the broker, the database or the execution stack.

Default output is the **$5,000 demo account** sizing:

* equity tier and base risk,
* per-trade budget and aggregate remaining,
* EUR/USD (40-pip stop) and gold (0.01 lot, $5 stop) sizes,
* the minimum equity each minimum lot needs at the active and mandate
  risk, and
* the same numbers at the 2.5% de-risk and 5% halt thresholds.

Usage:
  .venv311/Scripts/python.exe scripts/s2_capital_report.py
  .venv311/Scripts/python.exe scripts/s2_capital_report.py --equity 10000
  .venv311/Scripts/python.exe scripts/s2_capital_report.py --drawdown-pct 2.5
  .venv311/Scripts/python.exe scripts/s2_capital_report.py --json
  .venv311/Scripts/python.exe scripts/s2_capital_report.py --out logs/capital/s2.json

ASCII output only (cp1252 console safe).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forex_ai_agent.execution.capital_policy import (  # noqa: E402
    CAPITAL_POLICY,
    DD_DE_RISK_PCT,
    MAX_AGGREGATE_STOP_RISK_PCT,
    MAX_CLUSTER_STOP_RISK_PCT,
    MAX_CONCURRENT_POSITIONS,
    MAX_DAILY_LOSS_PCT,
    MAX_DRAWDOWN_PCT,
    MAX_WEEKLY_LOSS_PCT,
    PROMOTION_MIN_CLOSED_TRADES,
    PROMOTION_MIN_PROFIT_FACTOR,
    PROMOTION_MAX_DRAWDOWN_PCT,
)
from forex_ai_agent.instruments.spec import (  # noqa: E402
    EUR_USD_SPEC,
    XAU_USD_SPEC,
)

#: The report's two canonical stop examples from plan 5.2.
EUR_STOP_PRICE = 0.0040  # 40 pips
GOLD_STOP_PRICE = 5.00  # $5.00
EUR_STOP_LABEL = "40 pips"
GOLD_STOP_LABEL = "$5.00"
TIER_SAMPLES = (1_600.0, 3_000.0, 5_000.0, 10_000.0)


def _console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - not every stream supports it
            pass


def _size_row(spec, equity: float, stop: float, label: str, risk_pct: float) -> Dict[str, Any]:
    sized = CAPITAL_POLICY.size(
        spec,
        equity=equity,
        stop_distance_price=stop,
        risk_pct=risk_pct,
    )
    row = sized.to_dict()
    row["stop_label"] = label
    return row


def build_report(
    *,
    equity: float = 5_000.0,
    equity_hwm: Optional[float] = None,
    drawdown_pct: Optional[float] = None,
    daily_loss_pct: float = 0.0,
    weekly_loss_pct: float = 0.0,
    open_positions: int = 0,
    open_stop_risk_usd: Optional[float] = 0.0,
) -> Dict[str, Any]:
    """Build the deterministic report payload (JSON-safe)."""
    decision = CAPITAL_POLICY.decide(
        equity,
        equity_hwm=equity_hwm,
        drawdown_pct=drawdown_pct,
        daily_loss_pct=daily_loss_pct,
        weekly_loss_pct=weekly_loss_pct,
        open_positions=open_positions,
        open_stop_risk_usd=open_stop_risk_usd,
    )
    sizes = [
        _size_row(EUR_USD_SPEC, decision.equity, EUR_STOP_PRICE, EUR_STOP_LABEL, decision.risk_pct),
        _size_row(
            XAU_USD_SPEC, decision.equity, GOLD_STOP_PRICE, GOLD_STOP_LABEL, decision.risk_pct
        ),
    ]

    ladder = []
    for sample in TIER_SAMPLES:
        sample_decision = CAPITAL_POLICY.decide(sample)
        ladder.append(
            {
                "equity": sample,
                "decision": sample_decision.to_dict(),
                "sizes": [
                    _size_row(
                        EUR_USD_SPEC,
                        sample,
                        EUR_STOP_PRICE,
                        EUR_STOP_LABEL,
                        sample_decision.risk_pct,
                    ),
                    _size_row(
                        XAU_USD_SPEC,
                        sample,
                        GOLD_STOP_PRICE,
                        GOLD_STOP_LABEL,
                        sample_decision.risk_pct,
                    ),
                ],
            }
        )

    drawdown_rows = []
    for dd in (0.0, DD_DE_RISK_PCT, MAX_DRAWDOWN_PCT):
        scenario_equity = round(float(equity) * (1.0 - dd / 100.0), 2)
        scenario = CAPITAL_POLICY.decide(
            scenario_equity,
            equity_hwm=float(equity),
            drawdown_pct=dd,
            daily_loss_pct=daily_loss_pct,
            weekly_loss_pct=weekly_loss_pct,
            open_positions=open_positions,
            open_stop_risk_usd=open_stop_risk_usd,
        )
        drawdown_rows.append(
            {
                "drawdown_pct": dd,
                "equity": scenario_equity,
                "decision": scenario.to_dict(),
                "sizes": [
                    _size_row(
                        EUR_USD_SPEC,
                        scenario_equity,
                        EUR_STOP_PRICE,
                        EUR_STOP_LABEL,
                        scenario.risk_pct,
                    ),
                    _size_row(
                        XAU_USD_SPEC,
                        scenario_equity,
                        GOLD_STOP_PRICE,
                        GOLD_STOP_LABEL,
                        scenario.risk_pct,
                    ),
                ],
            }
        )

    return {
        "script": "s2_capital_report",
        "policy": CAPITAL_POLICY.to_dict(),
        "decision": decision.to_dict(),
        "sizes": sizes,
        "tier_ladder": ladder,
        "drawdown_scenarios": drawdown_rows,
        "guards": {
            "max_aggregate_stop_risk_pct": MAX_AGGREGATE_STOP_RISK_PCT,
            "max_cluster_stop_risk_pct": MAX_CLUSTER_STOP_RISK_PCT,
            "max_positions": MAX_CONCURRENT_POSITIONS,
            "daily_loss_pct": MAX_DAILY_LOSS_PCT,
            "weekly_loss_pct": MAX_WEEKLY_LOSS_PCT,
            "drawdown_pct": MAX_DRAWDOWN_PCT,
        },
        "promotion": {
            "closed_trades": PROMOTION_MIN_CLOSED_TRADES,
            "expectancy": "> $0.00",
            "profit_factor": PROMOTION_MIN_PROFIT_FACTOR,
            "max_drawdown_pct": f"< {PROMOTION_MAX_DRAWDOWN_PCT:.1f}%",
            "reconciliation": "clean",
            "open_trips": 0,
            "human_signoff": "required",
            "status": "evidence required (review_promotion)",
        },
    }


def _fmt_money(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):,.2f}"


def _fmt_size(size: Dict[str, Any]) -> str:
    if not size.get("fundable"):
        return (
            f"REFUSED ({size.get('reason')}); min-lot risk "
            f"{_fmt_money(size.get('min_lot_risk_usd'))} > budget "
            f"{_fmt_money(size.get('budget_usd'))}"
        )
    return (
        f"{float(size.get('volume', 0.0)):.2f} lots, risk "
        f"{_fmt_money(size.get('planned_risk_usd'))} "
        f"({float(size.get('budget_used_pct', 0.0)):.0f}% of budget)"
    )


def render_report(report: Dict[str, Any]) -> str:
    policy = report["policy"]
    decision = report["decision"]
    lines = []
    lines.append("")
    lines.append(
        f"=== ALEX S2 CAPITAL POLICY v{policy['version']} "
        f"(mandate v{policy['mandate']['version']}) ==="
    )
    lines.append("")
    lines.append(f"[1] Account decision at equity {_fmt_money(decision['equity'])}")
    lines.append(f"  tier: {decision['tier']} ({decision['tier_label']})")
    lines.append(
        f"  base risk: {decision['base_risk_pct']:.2f}% "
        f"(band {decision['risk_band_pct'][0]:.2f}-"
        f"{decision['risk_band_pct'][1]:.2f}%)"
    )
    lines.append(
        f"  drawdown: {decision['drawdown_pct']:.2f}% "
        f"(hwm {_fmt_money(decision['equity_hwm'])})"
    )
    lines.append(
        f"  risk per trade: {_fmt_money(decision['risk_usd'])} " f"({decision['risk_pct']:.2f}%)"
    )
    aggregate = decision["aggregate"]
    lines.append(
        f"  aggregate: {_fmt_money(aggregate['open_usd'])} open + "
        f"{_fmt_money(decision['risk_usd'])} = "
        f"{_fmt_money(aggregate['projected_usd'])} / "
        f"{_fmt_money(aggregate['limit_usd'])} "
        f"({aggregate['limit_pct']:.2f}%)"
    )
    lines.append(f"  status: {decision['status'].upper()}")
    if decision["reasons"]:
        lines.append(f"  reasons: {', '.join(decision['reasons'])}")
    if decision["modifiers"]:
        lines.append(f"  modifiers: {', '.join(decision['modifiers'])}")
    lines.append("")

    lines.append(
        f"[2] Sizing at {_fmt_money(decision['equity'])} "
        f"({decision['risk_pct']:.2f}% = "
        f"{_fmt_money(decision['risk_usd'])})"
    )
    for size in report["sizes"]:
        lines.append(
            f"  {size['symbol']:<8} {size['stop_label']:<8} "
            f"min-lot risk {_fmt_money(size['min_lot_risk_usd']):>8}  -> "
            f"{_fmt_size(size)}"
        )
        lines.append(
            f"           equity_min at {size['risk_pct']:.2f}%: "
            f"{_fmt_money(size['equity_min_usd'])}; at cap "
            f"{size['cap_risk_pct']:.2f}%: "
            f"{_fmt_money(size['equity_min_at_cap_usd'])}"
        )
    lines.append("")

    lines.append("[3] Tier ladder (base risk is the top of each band)")
    for row in report["tier_ladder"]:
        dec = row["decision"]
        eur, gold = row["sizes"]
        lines.append(
            f"  {_fmt_money(row['equity']):>10}  {dec['tier']:<14} "
            f"{dec['risk_pct']:.2f}% ({_fmt_money(dec['risk_usd'])})  "
            f"EUR {_fmt_size(eur)}; XAU {_fmt_size(gold)}"
        )
    lines.append("  note: the plan's $1,600 EUR/USD minimum assumes the 0.25% cap; " "at the 0.15%")
    lines.append(
        "  tier the minimum lot is unfundable, so the engine refuses rather " "than clamp up."
    )
    lines.append("")

    lines.append("[4] Drawdown modifier (equity marked down from the hwm)")
    for row in report["drawdown_scenarios"]:
        dec = row["decision"]
        eur, gold = row["sizes"]
        lines.append(
            f"  DD {row['drawdown_pct']:.1f}%  equity "
            f"{_fmt_money(row['equity'])}  risk {dec['risk_pct']:.2f}%  "
            f"status {dec['status']}  EUR {_fmt_size(eur)}; "
            f"XAU {_fmt_size(gold)}"
        )
    lines.append("")

    gates = report["promotion"]
    lines.append("[5] Promotion gates (all required; no implicit approval)")
    lines.append(
        f"  closed trades >= {gates['closed_trades']}; "
        f"expectancy {gates['expectancy']}; "
        f"profit factor >= {gates['profit_factor']:.2f}"
    )
    lines.append(
        f"  max DD {gates['max_drawdown_pct']}; reconciliation "
        f"{gates['reconciliation']}; open trips = {gates['open_trips']}; "
        f"human sign-off {gates['human_signoff']}"
    )
    lines.append(f"  status: {gates['status']}")
    lines.append("")
    lines.append(
        "Demotion: automatic at >= 2.5% drawdown or any trip (0.10% floor); "
        ">= 5% halts everything."
    )
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    _console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equity", type=float, default=5_000.0)
    parser.add_argument(
        "--equity-hwm",
        type=float,
        default=None,
        help="equity high-water mark (default: --equity)",
    )
    parser.add_argument(
        "--drawdown-pct",
        type=float,
        default=None,
        help="explicit drawdown %% (default: computed from --equity-hwm)",
    )
    parser.add_argument("--daily-loss-pct", type=float, default=0.0)
    parser.add_argument("--weekly-loss-pct", type=float, default=0.0)
    parser.add_argument("--open-positions", type=int, default=0)
    parser.add_argument(
        "--open-risk-usd",
        type=float,
        default=0.0,
        help="verified open+pending stop risk in USD",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--out",
        default="",
        help="optional JSON evidence path (created if missing)",
    )
    args = parser.parse_args(argv)

    if args.equity <= 0:
        print("error: --equity must be positive")
        return 2
    if args.equity_hwm is not None and args.equity_hwm <= 0:
        print("error: --equity-hwm must be positive")
        return 2

    report = build_report(
        equity=args.equity,
        equity_hwm=args.equity_hwm,
        drawdown_pct=args.drawdown_pct,
        daily_loss_pct=args.daily_loss_pct,
        weekly_loss_pct=args.weekly_loss_pct,
        open_positions=args.open_positions,
        open_stop_risk_usd=args.open_risk_usd,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_report(report))

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not args.json:
            print(f"\nevidence: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
