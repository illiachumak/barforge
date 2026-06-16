import numpy as np
import pandas as pd

from barforge.indicators import ema, sma


def _series():
    idx = pd.date_range("2024-01-01", periods=6, freq="1D", tz="UTC")
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx)


def test_ema_matches_recursive_definition():
    s = _series()
    span = 3
    alpha = 2.0 / (span + 1)
    out = ema(s, span).to_numpy()
    # adjust=False recursion: e0 = x0; e_t = e_{t-1} + alpha*(x_t - e_{t-1})
    expected = [s.iloc[0]]
    for x in s.to_numpy()[1:]:
        expected.append(expected[-1] + alpha * (x - expected[-1]))
    assert np.allclose(out, expected)


def test_ema_is_causal_prefix_stable():
    """ema at index t depends only on data up to t: computing on a prefix gives
    the same value at the prefix's last index."""
    s = _series()
    full = ema(s, 3).to_numpy()
    pref = ema(s.iloc[:4], 3).to_numpy()
    assert np.isclose(full[3], pref[-1])


def test_sma_window():
    s = _series()
    out = sma(s, 2).to_numpy()
    assert np.isnan(out[0])
    assert np.isclose(out[1], 1.5)
    assert np.isclose(out[5], 5.5)
