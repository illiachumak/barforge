from barforge.engine import run_backtest
from tests.helpers import (
    make_ohlc, corrupt_after, CausalMomentum, CheatingMomentum,
    entries_by_signal, trades_done_by,
)

# Spread cut points for the causal-invariance proof, and a DENSE set for the
# peek-detector (a future-peeking strategy must be caught at >= 1 of these).
LEGIT_CUTS = list(range(40, 360, 20))
PEEK_CUTS = list(range(10, 390, 2))


def test_future_shuffle_invariance_legit():
    """Corrupting data strictly after bar t leaves every entry decided at/before
    t and every trade completed by t unchanged, for a lookahead-free strategy."""
    df = make_ohlc(n=400, seed=21)
    base, _ = run_backtest(df, CausalMomentum())
    for t in LEGIT_CUTS:
        cor, _ = run_backtest(corrupt_after(df, t, seed=t), CausalMomentum())
        assert entries_by_signal(base, t) == entries_by_signal(cor, t), f"entry leak at cut {t}"
        assert trades_done_by(base, t) == trades_done_by(cor, t), f"trade leak at cut {t}"


def test_peek_detector_catches_cheater():
    """Meta-test: the future-shuffle invariant MUST fail for a future-peeking
    strategy at >= 1 cut. Scanning many cuts makes this robust to the seed: if
    the harness were vacuous it would pass here, which we must not allow."""
    df = make_ohlc(n=400, seed=21)
    base, _ = run_backtest(df, CheatingMomentum())
    n_differ = 0
    for t in PEEK_CUTS:
        cor, _ = run_backtest(corrupt_after(df, t, seed=t), CheatingMomentum())
        if entries_by_signal(base, t) != entries_by_signal(cor, t):
            n_differ += 1
    assert n_differ > 0, "future-shuffle harness failed to detect a known cheater at ANY cut"


def test_causal_prefix_equivalence():
    """Running on df[:k] reproduces every trade fully contained in [0, k-1).
    Trades open at the prefix boundary get force-finalized in the prefix run,
    so we compare only trades that closed BEFORE the boundary for a non-finalize
    reason."""
    df = make_ohlc(n=400, seed=22)
    full, _ = run_backtest(df, CausalMomentum())
    for k in [120, 200, 280]:
        part, _ = run_backtest(df.iloc[:k], CausalMomentum())
        def contained(trades):
            return trades_done_by(
                [tr for tr in trades if tr["exit_reason"] != "finalize"], k - 2)
        assert contained(full) == contained(part), f"prefix mismatch at k={k}"


def test_perturbation_locality():
    """Mutating one bar j changes nothing for trades that fully completed
    before j."""
    from tests.helpers import perturb_bar
    df = make_ohlc(n=400, seed=23)
    base, _ = run_backtest(df, CausalMomentum())
    for j in [100, 180, 260]:
        pert, _ = run_backtest(perturb_bar(df, j, 1.05), CausalMomentum())
        # trades whose exit_bar < j are entirely before the mutation
        b = [t for t in trades_done_by(base, j - 1) if t[1] < j]
        p = [t for t in trades_done_by(pert, j - 1) if t[1] < j]
        assert b == p, f"perturbation at j={j} leaked backward"
