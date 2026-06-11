"""Reusable fixtures + reference implementations for the lowtf engine audit.

Everything here is deterministic (seeded numpy). No network, no parquet cache.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from barforge.types import Side
from barforge.engine import _hit_sl, _hit_tp
from barforge.data import make_ohlc, make_1m_5m


# ---- reference strategies -----------------------------------------------
class CausalMomentum:
    """Market entry when the last `lb` closes are strictly monotone. SL/TP from
    a causal rolling range. Reads ONLY data up to bar i -> lookahead-free."""
    risk_pct = 0.01
    max_bars = 20

    def __init__(self, lb=3, tp_mult=2.0):
        self.lb = lb
        self.tp_mult = tp_mult

    def prepare(self, df, ctx):
        self.c = df["Close"].to_numpy()
        rng = pd.Series(df["High"].to_numpy() - df["Low"].to_numpy()).rolling(self.lb).mean()
        self.rng = rng.to_numpy()

    def on_bar(self, i):
        if i < self.lb or not np.isfinite(self.rng[i]) or self.rng[i] <= 0:
            return None
        c, lb, r = self.c, self.lb, self.rng[i]
        up = all(c[i - k] > c[i - k - 1] for k in range(lb))
        dn = all(c[i - k] < c[i - k - 1] for k in range(lb))
        if up:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c[i] - r, "tp": c[i] + self.tp_mult * r, "ttl_bars": 1}
        if dn:
            return {"side": Side.SHORT, "type": "market", "price": None,
                    "sl": c[i] + r, "tp": c[i] - self.tp_mult * r, "ttl_bars": 1}
        return None

    def manage(self, i, pos):
        return None


class CheatingMomentum(CausalMomentum):
    """Identical shape, but decides direction from the close 5 bars in the
    FUTURE. A correct audit harness MUST catch this."""
    def prepare(self, df, ctx):
        super().prepare(df, ctx)
        c = self.c
        self.fut = np.full(len(c), np.nan)
        if len(c) > 5:
            self.fut[:-5] = c[5:]

    def on_bar(self, i):
        if i < self.lb or not np.isfinite(self.rng[i]) or self.rng[i] <= 0:
            return None
        if not np.isfinite(self.fut[i]):
            return None
        c, r = self.c, self.rng[i]
        if self.fut[i] > c[i]:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c[i] - r, "tp": c[i] + self.tp_mult * r, "ttl_bars": 1}
        if self.fut[i] < c[i]:
            return {"side": Side.SHORT, "type": "market", "price": None,
                    "sl": c[i] + r, "tp": c[i] - self.tp_mult * r, "ttl_bars": 1}
        return None


class ScriptedMarket:
    """Places one market order at signal bar `at` with explicit sl/tp. For
    controlled single-trade tests (entry-bar exit, funding)."""
    risk_pct = 0.01

    def __init__(self, at, side, sl, tp, entry_bar_exit="skip", max_bars=None):
        self.at = at
        self.side = side
        self.sl = sl
        self.tp = tp
        self.entry_bar_exit = entry_bar_exit
        if max_bars is not None:
            self.max_bars = max_bars

    def prepare(self, df, ctx):
        pass

    def on_bar(self, i):
        if i == self.at:
            return {"side": self.side, "type": "market", "price": None,
                    "sl": self.sl, "tp": self.tp, "ttl_bars": 1}
        return None

    def manage(self, i, pos):
        return None


# ---- corruption / perturbation ------------------------------------------
def corrupt_after(df, t, seed=99):
    """Replace all rows with index position > t by fresh valid-but-unrelated
    OHLC. Rows 0..t are left byte-identical."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    if t + 1 >= n:
        return out
    m = n - (t + 1)
    o = rng.uniform(50, 150, m)
    c = o + rng.normal(0, 5, m)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, 2, m))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 2, m))
    cols = out.columns.get_indexer(["Open", "High", "Low", "Close"])
    out.iloc[t + 1:, cols] = np.column_stack([o, hi, lo, c])
    return out


def perturb_bar(df, j, factor=1.05):
    """Scale bar j's OHLC by `factor` (keeps it a valid bar)."""
    out = df.copy()
    cols = out.columns.get_indexer(["Open", "High", "Low", "Close"])
    out.iloc[j, cols] = out.iloc[j, cols].to_numpy() * factor
    return out


# ---- trade comparison ----------------------------------------------------
def entries_by_signal(trades, t):
    """Signal-decision fingerprint of all trades whose SIGNAL bar is <= t.

    Entry price is intentionally excluded: `corrupt_after(df, t)` replaces bars
    strictly after t, so the fill (open of bar t+1) legitimately changes even
    for a causal strategy.  What must NOT change is the signal *direction*
    (side) — that depends only on data up to bar t.
    """
    return sorted(
        (tr["signal_bar"], str(tr["side"]))
        for tr in trades if tr["signal_bar"] <= t
    )


def trades_done_by(trades, t):
    """Full fingerprint of trades that both entered and exited at bars <= t."""
    return sorted(
        (tr["entry_bar"], tr["exit_bar"], str(tr["side"]),
         round(float(tr["entry"]), 6), round(float(tr["exit_price"]), 6),
         tr["exit_reason"], round(float(tr["R"]), 6))
        for tr in trades if tr["exit_bar"] <= t
    )


# ---- naive reference engine ---------------------------------------------
def naive_run(df, strat):
    """Deliberately-simple reference: decide@on_bar(i) (FLAT only), fill MARKET
    at open of i+1, then from i+2 onward check SL/TP each bar with SL priority
    on collision; honor strat.max_bars (market@close) and finalize@last close.
    Entry bar is NOT exit-tested (matches engine.py skip). Returns structural
    records: {signal_bar, entry_bar, side, exit_bar, exit_reason}."""
    strat.prepare(df, {})
    max_bars = getattr(strat, "max_bars", None)
    o = df["Open"].to_numpy(); h = df["High"].to_numpy()
    l = df["Low"].to_numpy(); c = df["Close"].to_numpy()
    n = len(df)
    out = []
    pending = None
    pos = None
    i = 0
    while i < n:
        if pos is not None:
            side = pos["side"]; sl = pos["sl"]; tp = pos["tp"]
            hsl = _hit_sl(side, sl, o[i], h[i], l[i])
            htp = _hit_tp(side, tp, o[i], h[i], l[i]) if tp is not None else None
            reason = None
            if hsl is not None:
                reason = "sl"
            elif htp is not None:
                reason = "tp"
            elif max_bars is not None and (i - pos["entry_bar"]) >= max_bars:
                reason = "time"
            elif i == n - 1:
                reason = "finalize"
            if reason is not None:
                out.append({"signal_bar": pos["signal_bar"], "entry_bar": pos["entry_bar"],
                            "side": side, "exit_bar": i, "exit_reason": reason})
                pos = None
            i += 1
            continue
        if pending is not None:
            pos = {"side": pending["side"], "sl": pending["sl"], "tp": pending["tp"],
                   "entry_bar": i, "signal_bar": pending["signal_bar"]}
            pending = None
            i += 1  # entry bar not exit-tested
            continue
        if i < n - 1:
            order = strat.on_bar(i)
            if order is not None:
                pending = {"side": order["side"], "sl": order["sl"],
                           "tp": order.get("tp"), "signal_bar": i}
        i += 1
    if pos is not None:
        last = n - 1
        out.append({"signal_bar": pos["signal_bar"], "entry_bar": pos["entry_bar"],
                    "side": pos["side"], "exit_bar": last, "exit_reason": "finalize"})
    return out
