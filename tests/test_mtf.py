import numpy as np
import pandas as pd

from barforge.mtf import align_higher_tf, _infer_period
from barforge.resample import resample
from tests.helpers import make_ohlc
from barforge.types import Side
from barforge.engine import run_backtest
from tests.helpers import corrupt_after, entries_by_signal


def _brute_align(exec_idx, htf_idx, period):
    """For each exec open-time t, the chosen HTF open-time = max htf whose
    close_time (= htf_open + period) is <= t, else NaT."""
    close_times = htf_idx + period
    chosen = []
    for t in exec_idx:
        mask = close_times <= t
        chosen.append(htf_idx[mask][-1] if mask.any() else pd.NaT)
    return chosen


def test_align_matches_bruteforce_and_never_leaks():
    df_exec = make_ohlc(n=300, seed=31, tf="5min")
    df_htf = resample(make_ohlc(n=300, seed=31, tf="5min"), "1h")
    period = _infer_period(df_htf.index)
    tagged = df_htf.copy()
    tagged["__open"] = tagged.index                # carry HTF open-time through
    aligned = align_higher_tf(df_exec, tagged)
    brute = _brute_align(df_exec.index, df_htf.index, period)
    got = aligned["__open"].tolist()
    for t, g, b in zip(df_exec.index, got, brute):
        if pd.isna(b):
            assert pd.isna(g), f"expected NaN before first HTF close at {t}"
        else:
            assert g == b, f"mismatch at exec {t}: got {g} want {b}"
            # explicit no-leak: chosen HTF must have CLOSED at or before t
            assert g + period <= t, f"leak at {t}: htf {g} closes after open"


def test_align_visibility_monotonic():
    df_exec = make_ohlc(n=300, seed=32, tf="5min")
    df_htf = resample(make_ohlc(n=300, seed=32, tf="5min"), "1h")
    tagged = df_htf.copy(); tagged["__open"] = tagged.index
    got = align_higher_tf(df_exec, tagged)["__open"]
    seen = got.dropna()
    # the visible HTF open-time must be non-decreasing as exec time advances
    assert (seen.values[1:] >= seen.values[:-1]).all()


def test_resample_left_closed_convention():
    """resample stamps a bar by its OPEN time and covers [open, open+tf): the
    Open of each 5m bar equals the first 1m Open inside its window."""
    df_1m = make_ohlc(n=100, seed=33, tf="1min")
    df_5m = resample(df_1m, "5m")
    first = df_5m.index[0]
    window = df_1m.loc[first: first + pd.Timedelta("5min") - pd.Timedelta("1ns")]
    assert df_5m.loc[first, "Open"] == window["Open"].iloc[0]
    assert df_5m.loc[first, "High"] == window["High"].max()
    assert df_5m.loc[first, "Low"] == window["Low"].min()
    assert df_5m.loc[first, "Close"] == window["Close"].iloc[-1]


class MtfMomentum:
    """Trades exec momentum gated by agreement with the last COMPLETED higher-TF
    close (consumed from ctx['htf'], which align_higher_tf made lookahead-free)."""
    risk_pct = 0.01
    max_bars = 20

    def prepare(self, df, ctx):
        self.c = df["Close"].to_numpy()
        self.htf_close = ctx["htf"]["Close"].to_numpy()
        rng = pd.Series(df["High"].to_numpy() - df["Low"].to_numpy()).rolling(3).mean()
        self.rng = rng.to_numpy()

    def on_bar(self, i):
        if i < 3 or not np.isfinite(self.rng[i]) or self.rng[i] <= 0:
            return None
        if not np.isfinite(self.htf_close[i]):
            return None
        c, r = self.c, self.rng[i]
        if c[i] > self.htf_close[i]:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c[i] - r, "tp": c[i] + 2 * r, "ttl_bars": 1}
        if c[i] < self.htf_close[i]:
            return {"side": Side.SHORT, "type": "market", "price": None,
                    "sl": c[i] + r, "tp": c[i] - 2 * r, "ttl_bars": 1}
        return None

    def manage(self, i, pos):
        return None


def _corrupt_htf_future(htf, period, cutoff, seed):
    """Replace OHLC of HTF bars whose CLOSE time is after `cutoff` (i.e. not yet
    visible at the cut) with fresh valid values. Visible bars are untouched."""
    rng = np.random.default_rng(seed)
    out = htf.copy()
    mask = (out.index + period) > cutoff
    m = int(mask.sum())
    if m == 0:
        return out
    o = rng.uniform(50, 150, m)
    c = o + rng.normal(0, 5, m)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, 2, m))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 2, m))
    out.loc[mask, "Open"] = o
    out.loc[mask, "High"] = hi
    out.loc[mask, "Low"] = lo
    out.loc[mask, "Close"] = c
    return out


def test_mtf_future_shuffle_invariance():
    """End-to-end MTF leak proof: a strategy consuming ctx['htf'] must not see
    future HTF data. Corrupting exec bars after t AND the not-yet-visible HTF
    bars (close > exec_open[t]) must leave every entry decided by t unchanged."""
    exec_df = make_ohlc(n=400, seed=61, tf="5min")
    htf = resample(make_ohlc(n=400, seed=62, tf="5min"), "1h")
    period = _infer_period(htf.index)

    def ctx_for(e, h):
        return {"htf": align_higher_tf(e, h)}

    base, _ = run_backtest(exec_df, MtfMomentum(), ctx=ctx_for(exec_df, htf))
    assert len(base) >= 3, "MTF strategy produced too few trades to be meaningful"
    for t in [120, 200, 280]:
        cutoff = exec_df.index[t]
        e2 = corrupt_after(exec_df, t, seed=1000 + t)
        h2 = _corrupt_htf_future(htf, period, cutoff, seed=2000 + t)
        cor, _ = run_backtest(e2, MtfMomentum(), ctx=ctx_for(e2, h2))
        assert entries_by_signal(base, t) == entries_by_signal(cor, t), f"MTF leak at cut {t}"
