import numpy as np
import pandas as pd

from barforge.developing import run_developing_htf_backtest
from barforge.indicators import ema
from barforge.types import Side


def _frame(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="6h", tz="UTC")  # 4 LTF bars/day
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)
    df.index.name = "open_time"
    return df


def test_features_path_live_ema_on_developing_row():
    """A strategy exposing features(H) gets strategy.feat set each LTF step; the
    last row is the live EMA over [closed bars + developing close]."""
    df = _frame([
        # day 1 (4 x 6h)
        [100, 101, 99, 100], [100, 102, 99, 101], [101, 103, 100, 102], [102, 104, 101, 103],
        # day 2
        [103, 105, 102, 104], [104, 106, 103, 105], [105, 107, 104, 106], [106, 108, 105, 107],
    ])
    captured = []

    class Probe:
        risk_pct = 0.01
        feature_window = None

        def features(self, H):
            out = pd.DataFrame(index=H.index)
            out["ema2"] = ema(H["Close"], 2)
            return out

        def on_bar(self, i):
            # record (developing close, live ema at the last/developing row)
            captured.append((float(self.df["Close"].iloc[i]),
                             float(self.feat["ema2"].iloc[i])))
            return None

    run_developing_htf_backtest(df, "1d", Probe())
    # The first LTF bar of day 2 is the only step whose developing close == 104
    # (day-1 closes are 100,101,102,103). There the view is [day1-closed(103),
    # developing day2 row(104)]; ema2 with adjust=False over [103,104]:
    #   e0 = 103;  e1 = 103 + (2/3)*(104-103) = 103.6667
    day2_open = [e for c, e in captured if c == 104.0]
    assert len(day2_open) == 1
    assert np.isclose(day2_open[0], 103.0 + (2.0 / 3.0) * 1.0)


def test_intraday_entry_and_exit_within_one_htf_bucket():
    """Long fills intraday on an LTF bar and TP is hit later the SAME day."""
    df = _frame([
        # day 1 — flat structure, no signal
        [100, 100.5, 99.5, 100], [100, 100.5, 99.5, 100],
        [100, 100.5, 99.5, 100], [100, 100.5, 99.5, 100],
        # day 2 — bar0 sets up, bar1 we enter at open, bar2 hits TP, bar3 idle
        [100, 100.2, 99.8, 100],   # LTF idx 4 (day2 open): signal here
        [100, 100.3, 99.9, 100],   # LTF idx 5: market fills at open=100
        [100, 106.0, 99.9, 105],   # LTF idx 6: high 106 -> TP at 104 trades through
        [105, 105.2, 104.8, 105],  # LTF idx 7
    ])

    # Deterministic strategy: prepare() is called once per LTF bar at the top of
    # the engine loop, so a counter tracks the LTF position. Fire on LTF bar 4
    # (day-2 open). Signal -> fill next LTF bar (5) -> TP later the same day (6).
    class FireAt:
        risk_pct = 0.01
        t = -1
        def prepare(self, H, ctx):
            self.t += 1
        def on_bar(self, i):
            if self.t == 4:
                return {"side": Side.LONG, "type": "market", "price": None,
                        "sl": 98.0, "tp": 104.0, "ttl_bars": 1}
            return None

    trades, _ = run_developing_htf_backtest(df, "1d", FireAt())
    assert len(trades) == 1
    tr = trades[0]
    assert tr["signal_bar"] == 4          # decided on day-2 open LTF bar
    assert tr["entry_bar"] == 5           # filled next LTF bar (intraday)
    assert tr["exit_bar"] == 6            # TP hit later the SAME day
    assert tr["exit_reason"] == "tp"
    assert tr["side"] == Side.LONG
