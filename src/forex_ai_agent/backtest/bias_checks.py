"""Independent look-ahead and recursive-indicator bias checks.

The checks compare a full-history backtest with point-in-time replays whose
history ends at the probe bar:

* look-ahead bias: signals at probe bars must be identical.
* recursive-indicator bias: full-run indicators at probe bars must match an
  independent causal (trailing-window) calculation.

Any mismatch or error is a failure; the validator treats it fail-closed. This
module uses only numpy/pandas and the existing engine types; it adds no new
dependencies and does not copy external code.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .engine import BacktestConfig, BarData

# Deterministic probes late in the history, after engine warm-up (60 bars)
# and after the engine starts computing indicators (bar 50).
PROBE_FRACTIONS: Tuple[float, ...] = (0.5, 0.75, 0.9)
MIN_PROBE_INDEX = 62

_INDICATOR_START = 50
_LOOKBACK = 200
_REL_TOL = 1e-8
_ABS_TOL = 1e-10


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas scalars and containers to JSON-safe values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return str(f)
        return f
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return str(value)
    return str(value)


def _ema(data: np.ndarray, period: int) -> float:
    if len(data) < period:
        return float(data[-1])
    alpha = 2 / (period + 1)
    ema = float(data[-period])
    for v in data[-period + 1:]:
        ema = alpha * float(v) + (1 - alpha) * ema
    return ema


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
    if len(highs) < period + 1:
        return float(highs[-1] - lows[-1])
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    return float(np.mean(tr[-period:]))


def _rsi(closes: np.ndarray, period: int) -> float:
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = float(np.mean(gains[-period:]))
    avg_loss = float(np.mean(losses[-period:]))
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _causal_indicators(
    all_closes: np.ndarray,
    all_highs: np.ndarray,
    all_lows: np.ndarray,
    idx: int,
) -> Dict[str, float]:
    """Trailing-window indicators at ``idx``; reads no bar after ``idx``."""
    start = max(0, idx - _LOOKBACK)
    closes = all_closes[start: idx + 1]
    highs = all_highs[start: idx + 1]
    lows = all_lows[start: idx + 1]
    sma_20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else float(closes[-1])
    bb_window = closes[-20:] if len(closes) >= 20 else closes
    bb_middle = float(np.mean(bb_window))
    bb_std = float(np.std(bb_window))
    return {
        "sma_20": sma_20,
        "sma_50": float(np.mean(closes[-50:])) if len(closes) >= 50 else float(closes[-1]),
        "ema_20": _ema(closes, 20),
        "atr_14": _atr(highs, lows, closes, 14),
        "rsi_14": _rsi(closes, 14),
        "bb_middle": bb_middle,
        "bb_upper": bb_middle + 2.0 * bb_std,
        "bb_lower": bb_middle - 2.0 * bb_std,
    }


class RecordingSignalGenerator:
    """Transparent wrapper that records per-bar indicators and signals."""

    def __init__(self, generator: Any) -> None:
        self.generator = generator
        self.trace: Dict[pd.Timestamp, Dict[str, Any]] = {}

    def generate_signals(
        self,
        timestamp: Any,
        data: Dict[str, Any],
        indicators: Dict[str, Dict[str, float]],
    ) -> List[Dict]:
        result = self.generator.generate_signals(timestamp, data, indicators)
        signals = list(result) if result else []
        self.trace[pd.Timestamp(timestamp)] = {
            "indicators": {
                str(s): _json_safe(dict(vals))
                for s, vals in (indicators or {}).items()
            },
            "signals": _json_safe(signals),
        }
        return signals


def select_probes(
    n_bars: int,
    *,
    min_index: int = MIN_PROBE_INDEX,
    fractions: Tuple[float, ...] = PROBE_FRACTIONS,
) -> List[int]:
    """Deterministic probe bar indices, after warm-up and indicator start."""
    if n_bars <= min_index:
        return []
    probes: List[int] = []
    for frac in fractions:
        idx = max(min_index, min(int(n_bars * frac), n_bars - 1))
        if idx not in probes:
            probes.append(idx)
    return sorted(probes)


def _close_enough(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        lf, rf = float(left), float(right)
        if math.isnan(lf) and math.isnan(rf):
            return True
        return math.isclose(lf, rf, rel_tol=_REL_TOL, abs_tol=_ABS_TOL)
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            _close_enough(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _close_enough(a, b) for a, b in zip(left, right)
        )
    return left == right


def replay_signals_to_probe(
    candles_df: pd.DataFrame,
    symbol: str,
    generator: Any,
    probe_index: int,
    probe_timestamp: Any,
    snapshots: Dict[int, Dict[str, float]],
    warmup_snapshot: Dict[str, float],
) -> Optional[List[Dict]]:
    """Signal-only causal replay on ``candles_df.iloc[:probe_index + 1]``.

    Feeds a fresh generator only bars and independently computed trailing
    indicators visible up to each bar (bars before 50 see the warm-up snapshot,
    matching the engine). No orders or positions are simulated. Returns the
    signals emitted at the probe bar, or ``None`` if the probe was not reached.
    """
    df = candles_df.iloc[: probe_index + 1]
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    volumes = df["volume"].to_numpy() if "volume" in df.columns else None
    target = pd.Timestamp(probe_timestamp)

    for i in range(probe_index + 1):
        ts = df.index[i]
        ind = warmup_snapshot if i < _INDICATOR_START else snapshots.get(i, {})
        bar = BarData(
            timestamp=ts,
            open=float(opens[i]),
            high=float(highs[i]),
            low=float(lows[i]),
            close=float(closes[i]),
            volume=float(volumes[i]) if volumes is not None else 0.0,
        )
        signals = generator.generate_signals(
            ts, {symbol: bar}, {symbol: dict(ind)}
        )
        if pd.Timestamp(ts) == target:
            return _json_safe(list(signals) if signals else [])
    return None


def failed_bias_result(error: str) -> Dict[str, Any]:
    """Fail-closed result shape."""
    return {
        "passed": False,
        "lookahead": {"passed": False, "probes_checked": [], "mismatches": []},
        "recursive_indicators": {"passed": False, "probes_checked": [], "mismatches": []},
        "error": str(error),
    }


def run_bias_checks(
    candles_df: pd.DataFrame,
    symbol: str,
    config: BacktestConfig,
    recorder: RecordingSignalGenerator,
    generator_factory: Callable[[], Any],
    *,
    probe_fractions: Tuple[float, ...] = PROBE_FRACTIONS,
) -> Dict[str, Any]:
    """Run both bias checks against a recorded full-history run.

    Never raises: any failure (missing probe, replay error, incomplete trace)
    returns ``passed=False`` with an error message so the gate fails closed.
    """
    try:
        warmup = int(getattr(config, "warmup_bars", 60))
        probes = select_probes(
            len(candles_df),
            min_index=max(MIN_PROBE_INDEX, warmup + 2),
            fractions=probe_fractions,
        )
        if not probes:
            return failed_bias_result("no probe bars available")

        closes = candles_df["close"].to_numpy()
        highs = candles_df["high"].to_numpy()
        lows = candles_df["low"].to_numpy()
        # Precompute independent causal indicator snapshots once. Bars before
        # 50 see the engine's last warm-up snapshot; probes are after warm-up.
        snapshots = {
            i: _causal_indicators(closes, highs, lows, i)
            for i in range(_INDICATOR_START, probes[-1] + 1)
        }
        warmup_idx = min(warmup, len(candles_df) - 1)
        warmup_snapshot = (
            _causal_indicators(closes, highs, lows, warmup_idx)
            if warmup_idx >= _INDICATOR_START
            else {}
        )

        lookahead: Dict[str, Any] = {
            "passed": False,
            "probes_checked": list(probes),
            "mismatches": [],
        }
        recursive: Dict[str, Any] = {
            "passed": False,
            "probes_checked": list(probes),
            "mismatches": [],
        }
        for p in probes:
            probe_ts = pd.Timestamp(candles_df.index[p])
            entry = recorder.trace.get(probe_ts)

            # --- recursive-indicator check (independent calculation) ---
            expected = snapshots[p]
            actual = ((entry or {}).get("indicators") or {}).get(symbol)
            if not isinstance(actual, dict):
                recursive["mismatches"].append(
                    {
                        "bar_index": p,
                        "timestamp": str(probe_ts),
                        "key": "indicators",
                        "full": None,
                        "expected": expected,
                    }
                )
            else:
                for key, exp_val in expected.items():
                    act_val = actual.get(key)
                    if act_val is None or not _close_enough(act_val, exp_val):
                        recursive["mismatches"].append(
                            {
                                "bar_index": p,
                                "timestamp": str(probe_ts),
                                "key": key,
                                "full": act_val,
                                "expected": exp_val,
                            }
                        )

            # --- look-ahead check (full history vs truncated replay) ---
            full_signals = (entry or {}).get("signals")
            replay_signals = replay_signals_to_probe(
                candles_df,
                symbol,
                generator_factory(),
                p,
                probe_ts,
                snapshots,
                warmup_snapshot,
            )
            if full_signals is None or replay_signals is None or not _close_enough(
                full_signals, replay_signals
            ):
                lookahead["mismatches"].append(
                    {
                        "bar_index": p,
                        "timestamp": str(probe_ts),
                        "full_signals": full_signals,
                        "replay_signals": replay_signals,
                    }
                )

        lookahead["passed"] = not lookahead["mismatches"]
        recursive["passed"] = not recursive["mismatches"]
        return {
            "passed": lookahead["passed"] and recursive["passed"],
            "lookahead": lookahead,
            "recursive_indicators": recursive,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — bias checks fail closed
        return failed_bias_result(f"{type(exc).__name__}: {exc}")
