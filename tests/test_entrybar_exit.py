import pandas as pd

from barforge.types import Side
from barforge.engine import run_backtest
from tests.helpers import ScriptedMarket


def _five_min_df(bars):
    """bars: list of (Open,High,Low,Close). Index = consecutive 5m bars."""
    idx = pd.date_range("2024-01-01", periods=len(bars), freq="5min", tz="UTC")
    df = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"], index=idx)
    df["Volume"] = 1.0
    df.index.name = "open_time"
    return df


def _one_min_for_entry_bar(df_5m, entry_pos, sub_ohlc):
    """Build a 1m frame: trivial 1-min copies for every 5m bar EXCEPT the entry
    bar, which is replaced by the explicit `sub_ohlc` (list of 5 1m OHLC) so we
    control the intrabar path."""
    rows = []
    for pos, (t, row) in enumerate(df_5m.iterrows()):
        if pos == entry_pos:
            for k, (o, h, l, c) in enumerate(sub_ohlc):
                rows.append((t + pd.Timedelta(minutes=k), o, h, l, c))
        else:
            for k in range(5):
                o = row["Open"]; c = row["Close"]
                rows.append((t + pd.Timedelta(minutes=k),
                             o, max(o, c), min(o, c), c))
    idx = pd.DatetimeIndex([r[0] for r in rows], tz="UTC")
    out = pd.DataFrame([r[1:] for r in rows], columns=["Open", "High", "Low", "Close"], index=idx)
    out.index.name = "open_time"
    return out


# entry fills at bar-2 open=100; within that 5m bar price rises then crashes to
# 98.5 (below SL=99) then recovers to close 100.5. SL must trigger on the entry
# bar. Bar 3 stays well above SL (so the OLD skip path would never stop out).
BARS = [
    (100, 101, 99.5, 100),      # 0
    (100, 100.5, 99.5, 100),    # 1  (signal here)
    (100, 100.8, 98.5, 100.5),  # 2  entry bar: dips to 98.5 intrabar
    (100.5, 101.5, 100.4, 101), # 3  stays above SL=99
    (101, 101.5, 100.5, 101),   # 4
]
SUB = [  # 1m sub-bars for the entry bar (open 100, dip to 98.5 in minute 2)
    (100.0, 100.8, 100.0, 100.6),
    (100.6, 100.7, 98.5, 98.7),   # hits SL=99 here
    (98.7, 99.2, 98.6, 99.0),
    (99.0, 100.2, 99.0, 100.2),
    (100.2, 100.6, 100.1, 100.5),
]


def test_entry_bar_exit_resolved_with_1m():
    df = _five_min_df(BARS)
    m1 = _one_min_for_entry_bar(df, entry_pos=2, sub_ohlc=SUB)
    strat = ScriptedMarket(at=1, side=Side.LONG, sl=99.0, tp=110.0)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["entry_bar"] == 2
    assert tr["exit_bar"] == 2          # exits on the SAME bar it entered
    assert tr["exit_reason"] == "sl"


def test_entry_bar_exit_skipped_without_1m():
    """Default no-1m behavior is UNCHANGED (optimistic skip): the entry bar is
    not exit-tested, so the trade survives past bar 2."""
    df = _five_min_df(BARS)
    strat = ScriptedMarket(at=1, side=Side.LONG, sl=99.0, tp=110.0)
    trades, _ = run_backtest(df, strat)   # no df_1m
    assert len(trades) == 1
    assert trades[0]["exit_bar"] > 2


def test_entry_bar_exit_pessimistic_without_1m():
    """Opt-in pessimistic policy stops out on the entry bar using the exec bar's
    own range when no 1m data is available."""
    df = _five_min_df(BARS)
    strat = ScriptedMarket(at=1, side=Side.LONG, sl=99.0, tp=110.0,
                           entry_bar_exit="pessimistic")
    trades, _ = run_backtest(df, strat)   # no df_1m
    assert trades[0]["exit_bar"] == 2
    assert trades[0]["exit_reason"] == "sl"


class ScriptedStop:
    """Places one stop-entry order at signal bar `at`. For covering the stop
    branch of _find_fill_subbar / the entry-bar resolver."""
    risk_pct = 0.01

    def __init__(self, at, side, price, sl, tp, ttl_bars=3):
        self.at = at
        self.side = side
        self.price = price
        self.sl = sl
        self.tp = tp
        self.ttl = ttl_bars

    def prepare(self, df, ctx):
        pass

    def on_bar(self, i):
        if i == self.at:
            return {"side": self.side, "type": "stop", "price": self.price,
                    "sl": self.sl, "tp": self.tp, "ttl_bars": self.ttl}
        return None

    def manage(self, i, pos):
        return None


def test_entry_bar_exit_short_sl_with_1m():
    bars = [
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),     # signal at 1
        (100, 101.5, 99.7, 99.6),    # entry bar: spikes up through SL=101
        (99.6, 100.0, 99.0, 99.5),
        (99.5, 100.0, 99.0, 99.5),
    ]
    sub = [
        (100.0, 100.3, 99.8, 100.1),
        (100.1, 101.5, 100.1, 101.2),  # high 101.5 >= SL 101
        (101.2, 101.3, 100.5, 100.8),
        (100.8, 100.9, 99.7, 99.8),
        (99.8, 100.0, 99.6, 99.6),
    ]
    df = _five_min_df(bars)
    m1 = _one_min_for_entry_bar(df, entry_pos=2, sub_ohlc=sub)
    strat = ScriptedMarket(at=1, side=Side.SHORT, sl=101.0, tp=90.0)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["entry_bar"] == 2 and tr["exit_bar"] == 2
    assert tr["exit_reason"] == "sl"
    assert tr["R"] < 0


def test_entry_bar_exit_long_tp_with_1m():
    bars = [
        (100, 100.2, 99.8, 100),
        (100, 100.2, 99.8, 100),     # signal at 1
        (100, 101.0, 99.8, 100.8),   # entry bar: rises through TP=100.5
        (100.8, 101.0, 100.5, 100.9),
        (100.9, 101.0, 100.5, 100.9),
    ]
    sub = [
        (100.0, 100.2, 99.9, 100.1),
        (100.1, 100.6, 100.0, 100.5),  # high 100.6 > TP 100.5
        (100.5, 100.8, 100.4, 100.7),
        (100.7, 100.9, 100.5, 100.8),
        (100.8, 101.0, 100.6, 100.8),
    ]
    df = _five_min_df(bars)
    m1 = _one_min_for_entry_bar(df, entry_pos=2, sub_ohlc=sub)
    strat = ScriptedMarket(at=1, side=Side.LONG, sl=95.0, tp=100.5)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["entry_bar"] == 2 and tr["exit_bar"] == 2
    assert tr["exit_reason"] == "tp"
    assert tr["R"] > 0


def test_entry_bar_exit_on_last_bar_with_1m():
    """A fill on the LAST bar that resolves an entry-bar exit must produce one
    SL trade (not a 'finalize' double-close)."""
    bars = [
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),
        (100, 100.5, 99.5, 100),     # signal at 3
        (101, 101.2, 99.0, 100.5),   # last bar = entry bar; dips to 99
    ]
    sub = [
        (101.0, 101.2, 100.8, 101.0),
        (101.0, 101.0, 99.0, 99.5),  # hits SL=100
        (99.5, 100.0, 99.0, 99.8),
        (99.8, 100.2, 99.6, 100.0),
        (100.0, 100.5, 99.8, 100.5),
    ]
    df = _five_min_df(bars)
    m1 = _one_min_for_entry_bar(df, entry_pos=4, sub_ohlc=sub)
    strat = ScriptedMarket(at=3, side=Side.LONG, sl=100.0, tp=110.0)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["entry_bar"] == 4 and tr["exit_bar"] == 4
    assert tr["exit_reason"] == "sl"


def test_entry_bar_stop_entry_subbar_collision_with_1m():
    """Stop entry triggers and stops out within the same 1m sub-bar -> the
    stop branch of _find_fill_subbar runs, then a within-1m collision resolves
    to SL."""
    bars = [
        (100, 100.2, 99.8, 100),
        (100, 100.2, 99.8, 100),     # signal at 1 (stop @100.5)
        (100, 100.8, 99.0, 99.5),    # entry bar: triggers stop, then crashes
        (99.5, 100.0, 99.0, 99.5),
        (99.5, 100.0, 99.0, 99.5),
    ]
    sub = [
        (100.0, 100.2, 99.9, 100.1),   # no trigger (high < 100.5)
        (100.1, 100.8, 99.0, 99.3),    # triggers (high>=100.5) AND SL (low<=99.5)
        (99.3, 99.6, 99.0, 99.4),
        (99.4, 99.8, 99.1, 99.5),
        (99.5, 100.0, 99.3, 99.5),
    ]
    df = _five_min_df(bars)
    m1 = _one_min_for_entry_bar(df, entry_pos=2, sub_ohlc=sub)
    strat = ScriptedStop(at=1, side=Side.LONG, price=100.5, sl=99.5, tp=110.0)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["order_type"] == "stop"
    assert tr["entry_bar"] == 2 and tr["exit_bar"] == 2
    assert tr["exit_reason"] == "sl"


class ScriptedLimit:
    """Places one limit-entry order at signal bar `at`. Covers the limit branch
    of _find_fill_subbar / the entry-bar resolver."""
    risk_pct = 0.01

    def __init__(self, at, side, price, sl, tp, ttl_bars=3):
        self.at = at
        self.side = side
        self.price = price
        self.sl = sl
        self.tp = tp
        self.ttl = ttl_bars

    def prepare(self, df, ctx):
        pass

    def on_bar(self, i):
        if i == self.at:
            return {"side": self.side, "type": "limit", "price": self.price,
                    "sl": self.sl, "tp": self.tp, "ttl_bars": self.ttl}
        return None

    def manage(self, i, pos):
        return None


def test_entry_bar_exit_limit_entry_with_1m():
    """A LONG limit buy fills mid-bar when price trades down through it, then
    stops out lower within the SAME 5m bar -> the limit branch of
    _find_fill_subbar runs and the entry-bar exit resolves to SL."""
    bars = [
        (100, 100.2, 99.8, 100),
        (100, 100.2, 99.8, 100),     # signal at 1 (limit buy @99.5)
        (100, 100.2, 98.0, 99.0),    # entry bar: dips through 99.5, then to 98.0
        (99.0, 99.5, 98.8, 99.2),
        (99.2, 99.6, 99.0, 99.4),
    ]
    sub = [
        (100.0, 100.2, 99.7, 99.8),   # low 99.7, no limit fill (not < 99.5)
        (99.8, 99.9, 99.0, 99.2),     # low 99.0 < 99.5 -> limit fills here
        (99.2, 99.3, 98.0, 98.3),     # low 98.0 <= SL 98.5 -> stop out
        (98.3, 99.0, 98.2, 98.8),
        (98.8, 99.2, 98.6, 99.0),
    ]
    df = _five_min_df(bars)
    m1 = _one_min_for_entry_bar(df, entry_pos=2, sub_ohlc=sub)
    strat = ScriptedLimit(at=1, side=Side.LONG, price=99.5, sl=98.5, tp=110.0)
    trades, _ = run_backtest(df, strat, df_1m=m1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["order_type"] == "limit"
    assert tr["entry_bar"] == 2 and tr["exit_bar"] == 2
    assert tr["exit_reason"] == "sl"
