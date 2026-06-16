from barforge.engine import run_backtest
from barforge.developing import run_developing_htf_backtest
from tests.helpers import make_ohlc, CausalMomentum, trades_done_by


def test_reduction_equals_run_backtest_when_ltf_eq_htf():
    """LTF period == HTF period -> developing engine == run_backtest, trade for
    trade (same signal/entry/exit bars, prices, reasons, R)."""
    df = make_ohlc(n=400, seed=21, tf="5min")   # 5min bars
    base, _ = run_backtest(df, CausalMomentum())
    dev, _ = run_developing_htf_backtest(df, "5m", CausalMomentum())
    # full structural fingerprint over all trades (t large enough to include all)
    assert trades_done_by(base, 10_000) == trades_done_by(dev, 10_000)
    assert len(base) == len(dev) and len(base) > 0


def test_reduction_holds_with_small_feature_window():
    """A finite trailing window must not change the reduction for a rolling
    feature whose lookback fits in the window."""
    class WindowedCausal(CausalMomentum):
        feature_window = 50
    df = make_ohlc(n=400, seed=22, tf="5min")
    base, _ = run_backtest(df, CausalMomentum())
    dev, _ = run_developing_htf_backtest(df, "5m", WindowedCausal())
    assert trades_done_by(base, 10_000) == trades_done_by(dev, 10_000)


def test_manage_receives_developing_row_index():
    """manage(i, pos) gets the developing-row index (= len(view)-1), which is far
    smaller than the LTF bar index once several HTF buckets have closed. If the
    engine wrongly passed the LTF index, i != len(self.df)-1 and this fails."""
    from barforge.types import Side
    from barforge.developing import run_developing_htf_backtest
    from tests.helpers import make_ohlc

    df = make_ohlc(n=400, seed=7, tf="15min", start="2024-01-01")  # ~5 daily buckets
    seen = []

    class LongOnceManage:
        risk_pct = 0.01
        t = -1
        def prepare(self, H, ctx):
            self.df = H
            self.t += 1
        def on_bar(self, i):
            if self.t == 30:   # signal on an early LTF bar; wide SL so it holds
                return {"side": Side.LONG, "type": "market", "price": None,
                        "sl": float(self.df["Close"].iloc[i]) * 0.8,
                        "tp": None, "ttl_bars": 1}
            return None
        def manage(self, i, pos):
            seen.append((i, len(self.df) - 1))
            return None

    run_developing_htf_backtest(df, "1d", LongOnceManage())
    assert seen, "manage was never called"
    assert all(i == last for i, last in seen), "manage got non-developing index"
    assert any(last < 30 for _, last in seen), "h_idx should be << LTF index"
