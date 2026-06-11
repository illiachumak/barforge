import pytest
import pandas as pd

from barforge.types import Side
from barforge.engine import _resolve_1m, run_backtest
from tests.helpers import make_ohlc, ScriptedMarket


def _bar(t, o, h, l, c):
    return pd.DataFrame({"Open": [o], "High": [h], "Low": [l], "Close": [c]},
                        index=pd.DatetimeIndex([t], tz="UTC"))


def test_resolve_1m_stays_within_exec_bar():
    """_resolve_1m must read only sub-bars inside [open, open+period). The
    in-window sub-bars hit NEITHER sl nor tp, so the resolver falls through to
    its conservative 'sl'. A poison sub-bar stamped at exactly open+period (the
    NEXT exec bar) would flip the answer to 'tp' if the slice leaked."""
    period = pd.Timedelta("5min")
    t0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")
    sl, tp = 99.0, 101.0
    inside = pd.concat([
        _bar(t0 + pd.Timedelta(f"{k}min"), 100, 100.5, 99.5, 100) for k in range(5)
    ])
    poison = _bar(t0 + period, 100, 200.0, 100.0, 150.0)   # TP spike, next bar
    m1 = pd.concat([inside, poison])
    res = _resolve_1m(Side.LONG, sl=sl, tp=tp, bar_open_time=t0, period=period, m1=m1)
    assert res == "sl"   # poison outside [t0, t0+period) is ignored


def test_funding_boundary_excludes_entry_includes_exit():
    """Funding summed over (entry_time, exit_time]: a row exactly at entry_time
    is excluded; one exactly at exit_time is included -> exactly ONE row's
    contribution."""
    df = make_ohlc(n=40, seed=41)
    c = df["Close"].to_numpy()
    base = ScriptedMarket(at=5, side=Side.LONG, sl=c[5] - 2.0, tp=None, max_bars=10)
    trades, _ = run_backtest(df, base)
    assert len(trades) == 1
    tr = trades[0]
    entry_t, exit_t = tr["entry_time"], tr["exit_time"]
    assert entry_t < exit_t
    funding = pd.Series([0.001, 0.001],
                        index=pd.DatetimeIndex([entry_t, exit_t], tz="UTC"),
                        name="fundingRate")
    trades_f, _ = run_backtest(
        df, ScriptedMarket(at=5, side=Side.LONG, sl=c[5] - 2.0, tp=None, max_bars=10),
        funding=funding)
    trf = trades_f[0]
    dist = abs(trf["entry"] - trf["init_sl"])
    one_row = 0.001 * trf["entry"] / dist * (base.risk_pct * 100.0)
    assert trf["funding_R"] == pytest.approx(one_row, rel=1e-9)
