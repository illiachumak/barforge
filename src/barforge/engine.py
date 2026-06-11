"""Low-timeframe backtest engine with a realistic order lifecycle.

Lifecycle per trade:  signal -> order placement -> fill (or cancel) -> exit.

Unlike a simpler decide-and-fill-at-close engine, this one separates the
decision bar from the execution bar and models maker/taker fees, queue position
(strict trade-through for limits/TP), stop-gap fills, TTL cancels, and optional
1m sub-bar replay to resolve same-bar SL/TP ambiguity exactly.

Strategy contract (duck-typed, see README.md):
  prepare(df_exec, ctx)         ctx = dict of aligned higher-TF frames (no leak).
  on_bar(i) -> order|None       called at END of bar i when FLAT. order dict:
      {"side": Side, "type": "market"|"limit"|"stop",
       "price": float,          # trigger for limit/stop; ignored for market
       "sl": float, "tp": float|None,
       "ttl_bars": int}         # cancel unfilled limit/stop after N bars
  manage(i, pos) -> new_sl|None called at END of each in-position bar; engine
                                enforces monotonic tightening.
  max_bars (optional int)       time stop: market-exit at Close after N bars.

R is measured vs the INITIAL stop (entry -> init_sl). Fees are per leg by the
actual order type used (maker entry possible). Funding charged over hold in R.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .types import Side

# Representative perp-futures fees (maker = resting limit; taker = market/stop/SL).
# Adjust MAKER_FEE/TAKER_FEE/SLIPPAGE for your venue.
MAKER_FEE = 0.0002
TAKER_FEE = 0.0005
SLIPPAGE = 0.0003          # taker-only price slippage (fraction of price)


# --------------------------------------------------------------------------
# fill helpers (return fill price or None) — all operate on one bar j
# --------------------------------------------------------------------------
def _fill_market(side, o):
    """Market fills at next-bar open + slippage (adverse). Taker."""
    if side == Side.LONG:
        return o * (1 + SLIPPAGE)
    return o * (1 - SLIPPAGE)


def _fill_limit_entry(side, price, o, h, l):
    """Limit entry: requires strict trade-THROUGH (models queue position).
    BUY at p fills only if Low < p; SELL at p only if High > p. Maker, no slip.
    Fill price = p (or better at the open if the bar gapped past it)."""
    if side == Side.LONG:
        if l < price:
            return min(price, o)         # gapped below -> better fill at open
    else:
        if h > price:
            return max(price, o)
    return None


def _fill_stop_entry(side, price, o, h, l):
    """Stop entry: BUY triggers when High >= price, fills at max(price,open)+slip
    (gap-up fills worse at open). Taker. Mirror for SELL."""
    if side == Side.LONG:
        if h >= price:
            base = max(price, o)
            return base * (1 + SLIPPAGE)
    else:
        if l <= price:
            base = min(price, o)
            return base * (1 - SLIPPAGE)
    return None


def _hit_sl(side, sl, o, h, l):
    """Stop-market exit. Fill at sl, or worse at open if the bar gapped through.
    Taker + slippage. Returns fill price or None."""
    if side == Side.LONG:
        if l <= sl:
            base = min(sl, o)            # gap-down through stop -> fill at open
            return base * (1 - SLIPPAGE)
    else:
        if h >= sl:
            base = max(sl, o)
            return base * (1 + SLIPPAGE)
    return None


def _hit_tp(side, tp, o, h, l):
    """TP is a resting limit: requires strict trade-through. Maker, no slip.
    LONG sells at tp if High > tp; SHORT buys at tp if Low < tp. Gap improves."""
    if side == Side.LONG:
        if h > tp:
            return max(tp, o)
    else:
        if l < tp:
            return min(tp, o)
    return None


# --------------------------------------------------------------------------
# 1m sub-bar ambiguity resolution
# --------------------------------------------------------------------------
def _resolve_1m(side, sl, tp, bar_open_time, period, m1):
    """When one exec bar hits BOTH sl and tp, replay 1m bars covering it to find
    which came first. Returns 'sl' or 'tp' or None (no 1m data -> caller falls
    back to SL). m1 = 1m OHLC frame (UTC index). period = exec bar duration."""
    if m1 is None:
        return None
    sub = m1.loc[bar_open_time: bar_open_time + period - pd.Timedelta("1ns")]
    if len(sub) == 0:
        return None
    hi = sub["High"].to_numpy(); lo = sub["Low"].to_numpy()
    for k in range(len(sub)):
        if side == Side.LONG:
            sl_k = lo[k] <= sl
            tp_k = hi[k] > tp
        else:
            sl_k = hi[k] >= sl
            tp_k = lo[k] < tp
        if sl_k and tp_k:
            continue                     # still ambiguous inside this 1m bar
        if sl_k:
            return "sl"
        if tp_k:
            return "tp"
    return "sl"                          # ambiguous to the 1m level -> conservative


def _find_fill_subbar(side, otype, trigger, so, sh, slo):
    """Index of the 1m sub-bar where an entry fills within its exec bar.
    market -> 0 (fills at the bar open). stop -> first sub-bar whose range
    crosses the trigger. limit -> first sub-bar that trades through. None if a
    stop/limit never triggers inside the bar (shouldn't happen: the exec bar
    already filled)."""
    if otype == "market":
        return 0
    n = len(so)
    if otype == "stop":
        for k in range(n):
            if side == Side.LONG and sh[k] >= trigger:
                return k
            if side == Side.SHORT and slo[k] <= trigger:
                return k
        return None
    if otype == "limit":
        for k in range(n):
            if side == Side.LONG and slo[k] < trigger:
                return k
            if side == Side.SHORT and sh[k] > trigger:
                return k
        return None
    return 0


def _entry_bar_exit(pos, otype, trigger, bar_open_time, period, m1,
                    o, h, l, policy):
    """Resolve whether SL/TP triggers on the SAME bar a position just filled.
    Returns (exit_price, reason, exit_maker) or None.

    With 1m data: find the fill sub-bar, then scan sub-bars at/after it (SL
    priority on a within-1m collision -> conservative). Without 1m: 'skip'
    returns None (optimistic, original behavior); 'pessimistic' returns an SL
    fill if the exec bar's own range touches the stop."""
    side = pos["side"]; sl = pos["sl"]; tp = pos["tp"]
    if m1 is not None:
        sub = m1.loc[bar_open_time: bar_open_time + period - pd.Timedelta("1ns")]
        if len(sub):
            so = sub["Open"].to_numpy(); sh = sub["High"].to_numpy()
            slo = sub["Low"].to_numpy()
            k0 = _find_fill_subbar(side, otype, trigger, so, sh, slo)
            if k0 is not None:
                for k in range(k0, len(sub)):
                    hsl = _hit_sl(side, sl, so[k], sh[k], slo[k])
                    htp = _hit_tp(side, tp, so[k], sh[k], slo[k]) if tp is not None else None
                    # SL priority, incl. a within-1m SL/TP collision (matches
                    # _resolve_1m's conservative bias). Resolved at the first
                    # sub-bar to hit either; not resolvable finer than 1m.
                    if hsl is not None:
                        return (hsl, "sl", False)
                    if htp is not None:
                        return (htp, "tp", True)
            return None
        # m1 supplied but no 1m sub-bars cover this exec bar (gap) -> fall
        # through to the policy fallback below.
    if policy == "pessimistic":
        hsl = _hit_sl(side, sl, o, h, l)
        if hsl is not None:
            return (hsl, "sl", False)
    return None


# --------------------------------------------------------------------------
# main loop
# --------------------------------------------------------------------------
def run_backtest(df_exec: pd.DataFrame, strategy, ctx: dict | None = None,
                 funding: pd.Series | None = None,
                 df_1m: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    """Walk df_exec bar by bar, one position at a time. Returns (trades, stats).

    stats: {"n_cancelled", "n_ambiguous", "n_flipped"}.
    """
    ctx = ctx or {}
    strategy.prepare(df_exec, ctx)
    risk_pct = getattr(strategy, "risk_pct", 0.01)
    max_bars = getattr(strategy, "max_bars", None)
    entry_bar_exit = getattr(strategy, "entry_bar_exit", "skip")
    r_unit = risk_pct * 100.0            # price->R conversion carries this factor

    o = df_exec["Open"].to_numpy(); h = df_exec["High"].to_numpy()
    l = df_exec["Low"].to_numpy(); c = df_exec["Close"].to_numpy()
    index = df_exec.index
    n = len(df_exec)
    period = pd.Timedelta(pd.Series(index).diff().dropna().median()) \
        if n >= 2 else pd.Timedelta("5min")

    f_idx = f_cum = None
    if funding is not None and len(funding):
        f_idx = funding.index
        f_cum = funding.to_numpy().cumsum()

    closed: list[dict] = []
    n_cancelled = n_ambiguous = n_flipped = 0
    pending = None     # resting order awaiting fill
    pos = None         # open position

    i = 0
    while i < n:
        # ---- (A) in a position: manage / test exits on THIS bar --------------
        if pos is not None:
            side = pos["side"]; sl = pos["sl"]; tp = pos["tp"]
            sl_px = _hit_sl(side, sl, o[i], h[i], l[i])
            tp_px = _hit_tp(side, tp, o[i], h[i], l[i]) if tp is not None else None
            xp = reason = None; fill_maker = False

            if sl_px is not None and tp_px is not None:
                # both hit this bar -> ambiguous. resolve by 1m replay if given.
                n_ambiguous += 1
                if _resolve_1m(side, sl, tp, index[i], period, df_1m) == "tp":
                    n_flipped += 1
                    xp, reason, fill_maker = tp_px, "tp", True
                else:
                    xp, reason = sl_px, "sl"          # conservative fallback
            elif sl_px is not None:
                xp, reason = sl_px, "sl"
            elif tp_px is not None:
                xp, reason, fill_maker = tp_px, "tp", True
            elif max_bars is not None and (i - pos["entry_bar"]) >= max_bars:
                # time stop = market at this bar's close (taker + adverse slip)
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG \
                    else c[i] * (1 + SLIPPAGE)
                reason = "time"
            elif i == n - 1:
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG \
                    else c[i] * (1 + SLIPPAGE)
                reason = "finalize"

            if reason is not None:
                _close(pos, i, index[i], float(xp), reason, fill_maker,
                       risk_pct, r_unit, f_idx, f_cum, closed)
                pos = None
            else:
                new_sl = strategy.manage(i, pos) if hasattr(strategy, "manage") \
                    else None
                if new_sl is not None:
                    new_sl = float(new_sl)
                    pos["sl"] = max(pos["sl"], new_sl) if side == Side.LONG \
                        else min(pos["sl"], new_sl)
            i += 1
            continue

        # ---- (B) flat with a resting order: try to fill it on THIS bar -------
        if pending is not None:
            side = pending["side"]; typ = pending["type"]
            if typ == "market":
                fill = _fill_market(side, o[i]); otype = "market"     # taker
            elif typ == "limit":
                fill = _fill_limit_entry(side, pending["price"], o[i], h[i], l[i])
                otype = "limit"                                       # maker
            else:  # stop
                fill = _fill_stop_entry(side, pending["price"], o[i], h[i], l[i])
                otype = "stop"                                        # taker
            if fill is not None:
                sl = float(pending["sl"])
                tp = None if pending["tp"] is None else float(pending["tp"])
                ok = (side == Side.LONG and sl < fill) or \
                     (side == Side.SHORT and sl > fill)
                if ok:
                    pos = {
                        "side": side, "entry": fill, "sl": sl, "tp": tp,
                        "init_sl": sl, "order_type": otype,
                        "entry_bar": i, "entry_time": index[i],
                        "signal_bar": pending["signal_bar"], "fill_bar": i,
                        "fill_lag_bars": i - pending["signal_bar"],
                        "_entry_maker": (otype == "limit"),
                    }
                    # resolve a same-bar SL/TP using 1m sub-bars (or policy)
                    ebx = _entry_bar_exit(pos, otype, pending["price"], index[i],
                                          period, df_1m, o[i], h[i], l[i],
                                          entry_bar_exit)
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

        # ---- (C) flat & no pending: ask strategy for an order ----------------
        if i < n - 1:                    # nothing can fill after the last bar
            order = strategy.on_bar(i)
            if order is not None:
                pending = _mk_pending(order, i)
        i += 1

    # finalize a position still open at the end (e.g. filled on the last bar):
    # market-exit at the last close.
    if pos is not None:
        last = n - 1
        side = pos["side"]
        xp = c[last] * (1 - SLIPPAGE) if side == Side.LONG \
            else c[last] * (1 + SLIPPAGE)
        _close(pos, last, index[last], float(xp), "finalize", False,
               risk_pct, r_unit, f_idx, f_cum, closed)

    stats = {"n_cancelled": n_cancelled, "n_ambiguous": n_ambiguous,
             "n_flipped": n_flipped}
    return closed, stats


def _mk_pending(order: dict, i: int) -> dict:
    typ = order.get("type", "market")
    return {
        "side": order["side"], "type": typ,
        "price": float(order["price"]) if order.get("price") is not None else None,
        "sl": order["sl"], "tp": order.get("tp"),
        "ttl_bars": int(order.get("ttl_bars", 1)) if typ != "market" else 1,
        "signal_bar": i, "age": 0,
    }


def _close(pos, i, t, xp, reason, exit_maker, risk_pct, r_unit,
           f_idx, f_cum, closed):
    """Finalize a trade dict with gross/fee/funding/net R and append."""
    side = pos["side"]; entry = pos["entry"]; init_sl = pos["init_sl"]
    dist = abs(entry - init_sl)
    move = (xp - entry) if side == Side.LONG else (entry - xp)
    gross_R = r_unit * (move / dist) if dist > 0 else 0.0

    # per-leg fee: entry rate by entry order type, exit rate by exit type.
    entry_rate = MAKER_FEE if pos["_entry_maker"] else (TAKER_FEE + SLIPPAGE)
    exit_rate = MAKER_FEE if exit_maker else (TAKER_FEE + SLIPPAGE)
    # cost in price units = entry*entry_rate + exit*exit_rate; ->R via /dist*r_unit
    fee_R = (entry * entry_rate + xp * exit_rate) / dist * r_unit if dist > 0 else 0.0

    funding_R = 0.0
    if f_idx is not None and dist > 0:
        lo = f_idx.searchsorted(pos["entry_time"], side="right")
        hi = f_idx.searchsorted(t, side="right")
        if hi > lo:
            sum_fr = f_cum[hi - 1] - (f_cum[lo - 1] if lo > 0 else 0.0)
            sign = 1.0 if side == Side.LONG else -1.0
            funding_R = sign * sum_fr * entry / dist * r_unit

    pos.update({
        "exit_bar": i, "exit_time": t, "exit_price": xp, "exit_reason": reason,
        "gross_R": gross_R, "fee_R": fee_R, "funding_R": funding_R,
        "R": gross_R - fee_R - funding_R,
    })
    pos.pop("_entry_maker", None)
    closed.append(pos)
