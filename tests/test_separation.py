from barforge.types import Side
from barforge.engine import run_backtest
from tests.helpers import make_ohlc, ScriptedMarket


def test_market_order_never_fills_on_signal_bar():
    df = make_ohlc(n=60, seed=11)
    c = df["Close"].to_numpy()
    strat = ScriptedMarket(at=10, side=Side.LONG, sl=c[10] - 3, tp=c[10] + 6)
    trades, _ = run_backtest(df, strat)
    assert len(trades) == 1
    tr = trades[0]
    assert tr["signal_bar"] == 10
    assert tr["entry_bar"] == 11           # fill is the NEXT bar
    assert tr["fill_lag_bars"] >= 1


def test_no_order_on_last_bar():
    # an order requested at the final eligible bar cannot fill -> no trade
    df = make_ohlc(n=30, seed=12)
    c = df["Close"].to_numpy()
    strat = ScriptedMarket(at=29, side=Side.LONG, sl=c[29] - 3, tp=c[29] + 6)
    trades, _ = run_backtest(df, strat)
    assert trades == []
