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
