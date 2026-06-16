import numpy as np

from barforge.developing import run_developing_htf_backtest
from barforge.types import Side
from tests.helpers import (
    make_ohlc, corrupt_after, CausalMomentum,
    entries_by_signal, trades_done_by,
)

LEGIT_CUTS = list(range(40, 360, 20))
PEEK_CUTS = list(range(20, 380, 4))


def _ltf(seed):
    return make_ohlc(n=400, seed=seed, tf="15min", start="2024-01-01")


def test_developing_future_shuffle_invariance_legit():
    df = _ltf(21)
    base, _ = run_developing_htf_backtest(df, "1d", CausalMomentum())
    for t in LEGIT_CUTS:
        cor, _ = run_developing_htf_backtest(corrupt_after(df, t, seed=t), "1d", CausalMomentum())
        assert entries_by_signal(base, t) == entries_by_signal(cor, t), f"entry leak at cut {t}"
        assert trades_done_by(base, t) == trades_done_by(cor, t), f"trade leak at cut {t}"


class LtfPeeker:
    """Deliberate cheater: at construction it captures the FULL LTF close array
    and decides direction from a value AHEAD of its current decision. A causal
    engine cannot stop it reading the captured array, so corrupting the future
    must change its decisions -> the future-shuffle invariant MUST catch it. The
    counter `_k` advances once per decision (monotonic, <= the current LTF bar);
    precise alignment is unnecessary — only that it reads future data."""
    risk_pct = 0.01
    feature_window = None
    _k = -1

    def __init__(self, future_close):
        self._fut = np.asarray(future_close, float)

    def prepare(self, H, ctx):
        pass

    def on_bar(self, i):
        self._k += 1
        k = self._k
        if k + 5 >= len(self._fut):
            return None
        if self._fut[k + 5] > self._fut[k]:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": self._fut[k] * 0.98, "tp": self._fut[k] * 1.04, "ttl_bars": 1}
        return {"side": Side.SHORT, "type": "market", "price": None,
                "sl": self._fut[k] * 1.02, "tp": self._fut[k] * 0.96, "ttl_bars": 1}


def test_developing_peek_detector_catches_cheater():
    df = _ltf(21)
    fut = df["Close"].to_numpy()
    base, _ = run_developing_htf_backtest(df, "1d", LtfPeeker(fut))
    n_differ = 0
    for t in PEEK_CUTS:
        cor_df = corrupt_after(df, t, seed=t)
        cor, _ = run_developing_htf_backtest(cor_df, "1d", LtfPeeker(cor_df["Close"].to_numpy()))
        if entries_by_signal(base, t) != entries_by_signal(cor, t):
            n_differ += 1
    assert n_differ > 0, "future-shuffle harness failed to detect a known cheater"
