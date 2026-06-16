import numpy as np
import pandas as pd

from barforge.data import make_ohlc
from barforge.resample import resample
from barforge.developing import developing_bars
from tests.helpers import corrupt_after


def _ltf_15m(n=8 * 24, seed=3):
    # 15min bars spanning several days
    return make_ohlc(n=n, seed=seed, tf="15min", start="2024-01-01")


def test_developing_equals_resample_at_bucket_close():
    df = _ltf_15m()
    rule = "1d"
    dev = developing_bars(df, rule)
    htf = resample(df, rule)
    # last LTF bar of each bucket -> developing aggregate must equal closed bar
    last_pos = dev.reset_index().groupby("bucket_time").tail(1).index
    for p in last_pos:
        bt = dev["bucket_time"].iloc[p]
        assert np.isclose(dev["devOpen"].iloc[p], htf.loc[bt, "Open"])
        assert np.isclose(dev["devHigh"].iloc[p], htf.loc[bt, "High"])
        assert np.isclose(dev["devLow"].iloc[p], htf.loc[bt, "Low"])
        assert np.isclose(dev["devClose"].iloc[p], htf.loc[bt, "Close"])


def test_developing_running_monotonic_within_bucket():
    df = _ltf_15m()
    dev = developing_bars(df, "1d")
    for _, grp in dev.groupby("bucket_time"):
        assert grp["devHigh"].is_monotonic_increasing
        assert grp["devLow"].is_monotonic_decreasing
        assert list(grp["n_sub"]) == list(range(1, len(grp) + 1))
        # running open is constant within the bucket
        assert grp["devOpen"].nunique() == 1


def test_developing_is_causal():
    """Rows 0..t of developing_bars depend only on LTF bars 0..t."""
    df = _ltf_15m()
    base = developing_bars(df, "1d")
    for t in [30, 60, 120]:
        cor = developing_bars(corrupt_after(df, t, seed=t), "1d")
        cols = ["devOpen", "devHigh", "devLow", "devClose", "n_sub"]
        assert np.allclose(base[cols].to_numpy()[: t + 1],
                           cor[cols].to_numpy()[: t + 1]), f"leak at t={t}"


def test_full_bucket_aggregation_would_leak():
    """Meta-test: the WRONG developing (full-bucket high/low, using future
    sub-bars) MUST fail the causal prefix test at >= 1 cut -> proves the causal
    test above is not vacuous."""
    df = _ltf_15m()
    label = df.index.floor("1D")
    wrong = df.groupby(label)["High"].transform("max").to_numpy()  # whole-bucket max
    differ = 0
    for t in [30, 60, 120]:
        cor = corrupt_after(df, t, seed=t)
        wrong_cor = cor.groupby(cor.index.floor("1D"))["High"].transform("max").to_numpy()
        if not np.allclose(wrong[: t + 1], wrong_cor[: t + 1]):
            differ += 1
    assert differ > 0
