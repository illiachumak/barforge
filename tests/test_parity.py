from barforge.engine import run_backtest
from tests.helpers import make_ohlc, CausalMomentum, naive_run


def _structural(trades):
    return sorted((t["signal_bar"], t["entry_bar"], str(t["side"]),
                   t["exit_bar"], t["exit_reason"]) for t in trades)


def _structural_naive(records):
    return sorted((r["signal_bar"], r["entry_bar"], str(r["side"]),
                   r["exit_bar"], r["exit_reason"]) for r in records)


def test_engine_matches_naive_reference_structurally():
    """The realistic engine and an independent naive engine must agree on WHICH
    bars trades enter/exit and WHY. Prices/R differ (slippage, fees) by design;
    bar-level structure must not."""
    df = make_ohlc(n=400, seed=51)
    real, _ = run_backtest(df, CausalMomentum())          # no df_1m -> skip path
    naive = naive_run(df, CausalMomentum())
    assert _structural(real) == _structural_naive(naive)
