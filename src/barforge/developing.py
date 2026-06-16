"""Developing-HTF backtest engine.

Runs higher-timeframe (HTF) strategy logic while the current HTF bar DEVELOPS
step-by-step from lower-timeframe (LTF) bars. The strategy is written in HTF
terms and treats the developing (not-yet-closed) last bar exactly like a closed
bar; the engine substitutes it for the last HTF row and advances it one LTF bar
at a time. Execution (fills, SL/TP, costs) happens on the LTF timeline.

Reduces EXACTLY to run_backtest when the LTF period equals the HTF period.
"""
from __future__ import annotations

import pandas as pd

from .types import Side
from .resample import resample, _rule
from .engine import (
    _fill_market, _fill_limit_entry, _fill_stop_entry,
    _hit_sl, _hit_tp, _entry_bar_exit, _mk_pending, _close, SLIPPAGE,
)


def developing_bars(df_ltf: pd.DataFrame, htf_rule: str) -> pd.DataFrame:
    """For each LTF bar, the HTF bar as developed so far within its bucket.

    Columns: bucket_time (HTF open label), devOpen (bucket's first open, fixed),
    devHigh (running cummax), devLow (running cummin), devClose (current LTF
    close), n_sub (count of LTF bars so far in the bucket). Causal: row t depends
    only on LTF bars <= t. At the last LTF bar of a bucket, devO/H/L/C equals the
    closed HTF bar from resample(df_ltf, htf_rule)."""
    label = df_ltf.index.floor(_rule(htf_rule))
    out = pd.DataFrame(index=df_ltf.index)
    out["bucket_time"] = label
    out["devOpen"] = df_ltf.groupby(label)["Open"].transform("first")
    out["devHigh"] = df_ltf.groupby(label)["High"].cummax()
    out["devLow"] = df_ltf.groupby(label)["Low"].cummin()
    out["devClose"] = df_ltf["Close"].to_numpy()
    out["n_sub"] = df_ltf.groupby(label).cumcount() + 1
    return out


def run_developing_htf_backtest(df_ltf: pd.DataFrame, htf_rule: str, strategy,
                                ctx: dict | None = None,
                                funding: pd.Series | None = None
                                ) -> tuple[list[dict], dict]:
    """Walk df_ltf bar by bar; at each LTF bar present the strategy with the
    developing HTF view (closed HTF bars + a developing last row) and run its
    HTF on_bar/manage. Fills/exits/costs use the LTF timeline. One position at a
    time. Returns (trades, stats) with the same shape as run_backtest.

    Strategy contract: the existing Strategy (on_bar(i)/manage(i, pos)/risk_pct/
    max_bars/entry_bar_exit) plus two optional members:
      features(htf_df) -> DataFrame   live indicators over the HTF view; the
                                      engine stores the result on strategy.feat.
      feature_window: int | None      trailing HTF bars passed to features()/
                                      prepare() (default 300; None = full history).
    If features is absent the engine calls prepare(H, ctx) each LTF step instead.
    on_bar(i) and manage(i, pos) are BOTH called with i = the developing (last) row
    index of the view (len(H) - 1), NOT the LTF bar index. Strategies must not use
    this index to address LTF-length arrays; the engine records trades using the LTF
    bar index internally (signal/entry/exit/funding). max_bars counts LTF bars (the
    execution timeline), not HTF bars.
    """
    ctx = ctx or {}
    risk_pct = getattr(strategy, "risk_pct", 0.01)
    max_bars = getattr(strategy, "max_bars", None)
    entry_bar_exit = getattr(strategy, "entry_bar_exit", "skip")
    feature_window = getattr(strategy, "feature_window", 300)
    r_unit = risk_pct * 100.0

    htf_full = resample(df_ltf, htf_rule)
    dev = developing_bars(df_ltf, htf_rule)
    b_of = htf_full.index.get_indexer(dev["bucket_time"].to_numpy())

    devO = dev["devOpen"].to_numpy(); devH = dev["devHigh"].to_numpy()
    devL = dev["devLow"].to_numpy(); devC = dev["devClose"].to_numpy()

    o = df_ltf["Open"].to_numpy(); h = df_ltf["High"].to_numpy()
    l = df_ltf["Low"].to_numpy(); c = df_ltf["Close"].to_numpy()
    index = df_ltf.index
    n = len(df_ltf)
    period = pd.Timedelta(pd.Series(index).diff().dropna().median()) \
        if n >= 2 else pd.Timedelta("5min")

    f_idx = f_cum = None
    if funding is not None and len(funding):
        f_idx = funding.index
        f_cum = funding.to_numpy().cumsum()

    has_features = hasattr(strategy, "features")
    htf_index = htf_full.index
    hO = htf_full["Open"].to_numpy(); hH = htf_full["High"].to_numpy()
    hL = htf_full["Low"].to_numpy(); hC = htf_full["Close"].to_numpy()

    def _view(i):
        b = b_of[i]
        lo = max(0, b + 1 - feature_window) if feature_window else 0
        idx = pd.DatetimeIndex(list(htf_index[lo:b]) + [htf_index[b]],
                               name=index.name)
        return pd.DataFrame({
            "Open": list(hO[lo:b]) + [devO[i]],
            "High": list(hH[lo:b]) + [devH[i]],
            "Low": list(hL[lo:b]) + [devL[i]],
            "Close": list(hC[lo:b]) + [devC[i]],
        }, index=idx)

    closed: list[dict] = []
    n_cancelled = n_ambiguous = 0
    pending = None
    pos = None

    i = 0
    while i < n:
        H = _view(i)
        if has_features:
            strategy.df = H
            strategy.feat = strategy.features(H)
        else:
            strategy.prepare(H, ctx)
            strategy.df = H
        h_idx = len(H) - 1

        # ---- (A) in a position: manage / test exits on THIS LTF bar ----------
        if pos is not None:
            side = pos["side"]; sl = pos["sl"]; tp = pos["tp"]
            sl_px = _hit_sl(side, sl, o[i], h[i], l[i])
            tp_px = _hit_tp(side, tp, o[i], h[i], l[i]) if tp is not None else None
            xp = reason = None; fill_maker = False
            if sl_px is not None:
                xp, reason = sl_px, "sl"          # SL priority on same-LTF collision
                if tp_px is not None:
                    n_ambiguous += 1
            elif tp_px is not None:
                xp, reason, fill_maker = tp_px, "tp", True
            elif max_bars is not None and (i - pos["entry_bar"]) >= max_bars:
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG else c[i] * (1 + SLIPPAGE)
                reason = "time"
            elif i == n - 1:
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG else c[i] * (1 + SLIPPAGE)
                reason = "finalize"
            if reason is not None:
                _close(pos, i, index[i], float(xp), reason, fill_maker,
                       risk_pct, r_unit, f_idx, f_cum, closed)
                pos = None
            else:
                new_sl = strategy.manage(h_idx, pos) if hasattr(strategy, "manage") else None
                if new_sl is not None:
                    new_sl = float(new_sl)
                    pos["sl"] = max(pos["sl"], new_sl) if side == Side.LONG \
                        else min(pos["sl"], new_sl)
            i += 1
            continue

        # ---- (B) flat with a resting order: try to fill on THIS LTF bar ------
        if pending is not None:
            side = pending["side"]; typ = pending["type"]
            if typ == "market":
                fill = _fill_market(side, o[i]); otype = "market"
            elif typ == "limit":
                fill = _fill_limit_entry(side, pending["price"], o[i], h[i], l[i]); otype = "limit"
            else:
                fill = _fill_stop_entry(side, pending["price"], o[i], h[i], l[i]); otype = "stop"
            if fill is not None:
                sl = float(pending["sl"])
                tp = None if pending["tp"] is None else float(pending["tp"])
                ok = (side == Side.LONG and sl < fill) or (side == Side.SHORT and sl > fill)
                if ok:
                    pos = {
                        "side": side, "entry": fill, "sl": sl, "tp": tp,
                        "init_sl": sl, "order_type": otype,
                        "entry_bar": i, "entry_time": index[i],
                        "signal_bar": pending["signal_bar"], "fill_bar": i,
                        "fill_lag_bars": i - pending["signal_bar"],
                        "_entry_maker": (otype == "limit"),
                    }
                    # entry-bar exit at LTF granularity (no finer sub-frame -> m1=None)
                    ebx = _entry_bar_exit(pos, otype, pending["price"], index[i],
                                          period, None,
                                          o[i], h[i], l[i], entry_bar_exit)
                    if ebx is not None:
                        xp_e, reason_e, maker_e = ebx
                        _close(pos, i, index[i], float(xp_e), reason_e, maker_e,
                               risk_pct, r_unit, f_idx, f_cum, closed)
                        pos = None
                pending = None
                i += 1
                continue
            pending["age"] += 1
            if pending["age"] >= pending["ttl_bars"]:
                n_cancelled += 1
                pending = None
            i += 1
            continue

        # ---- (C) flat & no pending: ask the strategy on the developing bar ---
        if i < n - 1:
            order = strategy.on_bar(h_idx)
            if order is not None:
                pending = _mk_pending(order, i)
        i += 1

    if pos is not None:
        last = n - 1
        side = pos["side"]
        xp = c[last] * (1 - SLIPPAGE) if side == Side.LONG else c[last] * (1 + SLIPPAGE)
        _close(pos, last, index[last], float(xp), "finalize", False,
               risk_pct, r_unit, f_idx, f_cum, closed)

    # n_flipped stays 0: no sub-LTF replay here, so SL always wins an ambiguous bar.
    stats = {"n_cancelled": n_cancelled, "n_ambiguous": n_ambiguous, "n_flipped": 0}
    return closed, stats
