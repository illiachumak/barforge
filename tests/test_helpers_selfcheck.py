import numpy as np

from barforge.resample import resample
from tests.helpers import make_ohlc, make_1m_5m, corrupt_after, CausalMomentum
from barforge.engine import run_backtest


def test_make_ohlc_valid_bars():
    df = make_ohlc(n=100, seed=1)
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-9).all()
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-9).all()
    assert df.index.tz is not None


def test_make_1m_5m_consistent():
    df_1m, df_5m = make_1m_5m(n_5m=50, seed=2)
    again = resample(df_1m, "5m")
    assert len(df_5m) == len(again)
    assert np.allclose(df_5m["Close"].to_numpy(), again["Close"].to_numpy())


def test_corrupt_after_preserves_prefix():
    df = make_ohlc(n=80, seed=3)
    df2 = corrupt_after(df, 40, seed=7)
    assert df.iloc[:41].equals(df2.iloc[:41])
    assert not np.allclose(df.iloc[41:]["Close"], df2.iloc[41:]["Close"])


def test_causal_strategy_produces_trades():
    df = make_ohlc(n=400, seed=5)
    trades, _ = run_backtest(df, CausalMomentum())
    assert len(trades) >= 3
