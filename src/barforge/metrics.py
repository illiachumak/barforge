"""Metrics for the barforge engine.

summarize(trades, risk_pct, stats=None) -> dict. Trades close sequentially (one
position at a time) so the exit-ordered compounded equity curve is exact.
`stats` is the second return value of engine.run_backtest (cancels/ambiguity).
"""
from __future__ import annotations

import math


def _max_dd_and_final(rs):
    """Compounded equity at 1R == 1% (rs already in R). Return (max_dd_pct, final_ret_pct)."""
    eq = peak = 1.0
    dd = 0.0
    for r in rs:
        eq *= (1.0 + r / 100.0)
        if eq <= 0:
            return 100.0, -100.0
        peak = max(peak, eq)
        dd = max(dd, (peak - eq) / peak)
    return dd * 100.0, (eq - 1.0) * 100.0


def summarize(trades: list[dict], risk_pct: float = 0.01,
              stats: dict | None = None) -> dict:
    """trades: dicts with 'R', 'entry_time'/'exit_time', 'entry_bar'/'exit_bar'."""
    rs = [t["R"] for t in trades]
    n = len(rs)
    stats = stats or {}
    base = {
        "n": n, "ev_R": 0.0, "median_R": 0.0, "win_rate": 0.0, "pf": 0.0,
        "total_R": 0.0, "max_dd_pct": 0.0, "final_return_pct": 0.0,
        "cagr_pct": 0.0, "trades_per_year": 0.0, "avg_hold_bars": 0.0,
        "yearly": {},
        "n_cancelled": stats.get("n_cancelled", 0),
        "n_ambiguous": stats.get("n_ambiguous", 0),
        "n_flipped": stats.get("n_flipped", 0),
    }
    if n == 0:
        return base

    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    srt = sorted(rs)
    median_R = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2

    max_dd, final_ret = _max_dd_and_final(rs)

    # yearly breakdown by exit calendar year
    yearly: dict[int, dict] = {}
    for t in trades:
        y = t["exit_time"].year
        d = yearly.setdefault(y, {"total_R": 0.0, "n": 0})
        d["total_R"] += t["R"]; d["n"] += 1

    # span in years from first entry to last exit
    t0 = min(t["entry_time"] for t in trades)
    t1 = max(t["exit_time"] for t in trades)
    years = max((t1 - t0).total_seconds() / (365.25 * 86400), 1e-9)
    eq_mult = 1.0 + final_ret / 100.0
    cagr = (eq_mult ** (1.0 / years) - 1.0) * 100.0 if eq_mult > 0 else -100.0
    avg_hold = sum(t["exit_bar"] - t["entry_bar"] for t in trades) / n

    base.update({
        "ev_R": sum(rs) / n,
        "median_R": median_R,
        "win_rate": len(wins) / n * 100.0,
        "pf": (gross_win / gross_loss) if gross_loss > 0 else math.inf,
        "total_R": sum(rs),
        "max_dd_pct": max_dd,
        "final_return_pct": final_ret,
        "cagr_pct": cagr,
        "trades_per_year": n / years,
        "avg_hold_bars": avg_hold,
        "yearly": {y: yearly[y] for y in sorted(yearly)},
    })
    return base
