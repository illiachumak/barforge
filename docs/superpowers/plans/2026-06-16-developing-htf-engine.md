# Developing-HTF Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a backtest engine to barforge that runs higher-timeframe (HTF) strategy logic while the current HTF bar develops step-by-step from lower-timeframe (LTF) bars, so a strategy can decide on the daily structure but enter/manage intraday at LTF granularity.

**Architecture:** A new `run_developing_htf_backtest(df_ltf, htf_rule, strategy, ...)` walks the LTF frame. At each LTF bar it rebuilds a "developing" HTF view — the real closed HTF bars plus one synthetic last row aggregated from the LTF bars seen so far in the current HTF bucket — and feeds it to the *unchanged* `Strategy` contract (`on_bar(i)`/`manage(i, pos)`), which treats the developing last row exactly like a closed bar. Fills, SL/TP and costs run on the LTF timeline by reusing the existing `engine.py` helpers. When the LTF period equals the HTF period the new engine reduces exactly to `run_backtest`.

**Tech Stack:** Python, numpy, pandas. No new dependencies (no ta-lib). pytest with `pythonpath=[".","src"]` (already configured in `pyproject.toml`).

**Key conventions (read before starting):**
- DataFrames have a tz-aware UTC `DatetimeIndex` named `open_time`, columns `Open/High/Low/Close` (+ optional `Volume`). Bars are stamped by OPEN time, left-closed/left-labeled (`resample.py:37`).
- The engine's timing convention is `signal at bar i → fill at bar i+1 open` (`engine.py`). The new engine keeps this on the LTF timeline.
- Fill/exit/cost helpers in `engine.py` are pure per-bar functions and are reused: `_fill_market`, `_fill_limit_entry`, `_fill_stop_entry`, `_hit_sl`, `_hit_tp`, `_entry_bar_exit`, `_mk_pending`, `_close`, and the module constant `SLIPPAGE`.
- `resample(df, tf)` (`resample.py:30`) and `_rule(tf)` (`resample.py:17`) map short codes (`"1d"→"1D"`, `"5m"→"5min"`, `"4h"→"4h"`). `_rule` output is also a valid pandas `floor` freq.
- Run tests with `pytest` from the repo root `/Users/illiachumak/ai-agent/barforge`. **The existing engine and its 28 tests must stay untouched and green.**

---

### Task 1: Indicators module (`ema`, `sma`)

**Files:**
- Create: `src/barforge/indicators.py`
- Test: `tests/test_indicators.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_indicators.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_indicators.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'barforge.indicators'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/barforge/indicators.py
"""Causal indicators for barforge strategies (thin pandas wrappers, no ta-lib).

Every indicator here is causal: the value at index t depends only on data at
indices <= t, so it is safe to read inside a strategy's decision for bar t.
"""
from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average (adjust=False recursion). Causal."""
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, n: int) -> pd.Series:
    """Simple moving average over a window of n bars. Causal (NaN until warm)."""
    return series.rolling(n).mean()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_indicators.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add src/barforge/indicators.py tests/test_indicators.py
git commit -m "feat(indicators): causal ema/sma helpers"
```

---

### Task 2: `developing_bars` — per-LTF-bar developing HTF aggregate

**Files:**
- Create: `src/barforge/developing.py` (this task adds only `developing_bars`; the engine comes in Task 3)
- Test: `tests/test_developing_bars.py`

`developing_bars(df_ltf, htf_rule)` returns, for each LTF bar, the HTF bar as developed so far within its bucket: running open (fixed = bucket's first open), running high (cummax), running low (cummin), running close (= current LTF close), the bucket open-time label, and `n_sub` (count of LTF bars so far in the bucket). It must be causal and, at the LAST LTF bar of a bucket, equal the closed HTF bar from `resample(df_ltf, htf_rule)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_developing_bars.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_developing_bars.py -v`
Expected: FAIL with `ImportError: cannot import name 'developing_bars'` (module/function missing).

- [ ] **Step 3: Write minimal implementation**

```python
# src/barforge/developing.py
"""Developing-HTF backtest engine.

Runs higher-timeframe (HTF) strategy logic while the current HTF bar DEVELOPS
step-by-step from lower-timeframe (LTF) bars. The strategy is written in HTF
terms and treats the developing (not-yet-closed) last bar exactly like a closed
bar; the engine substitutes it for the last HTF row and advances it one LTF bar
at a time. Execution (fills, SL/TP, costs) happens on the LTF timeline.

Reduces EXACTLY to run_backtest when the LTF period equals the HTF period.
"""
from __future__ import annotations

import pandas as pd

from .resample import resample, _rule


def developing_bars(df_ltf: pd.DataFrame, htf_rule: str) -> pd.DataFrame:
    """For each LTF bar, the HTF bar as developed so far within its bucket.

    Columns: bucket_time (HTF open label), devOpen (bucket's first open, fixed),
    devHigh (running cummax), devLow (running cummin), devClose (current LTF
    close), n_sub (count of LTF bars so far in the bucket). Causal: row t depends
    only on LTF bars <= t. At the last LTF bar of a bucket, devO/H/L/C equals the
    closed HTF bar from resample(df_ltf, htf_rule)."""
    label = df_ltf.index.floor(_rule(htf_rule))
    out = pd.DataFrame(index=df_ltf.index)
    out["bucket_time"] = label
    out["devOpen"] = df_ltf.groupby(label)["Open"].transform("first")
    out["devHigh"] = df_ltf.groupby(label)["High"].cummax()
    out["devLow"] = df_ltf.groupby(label)["Low"].cummin()
    out["devClose"] = df_ltf["Close"].to_numpy()
    out["n_sub"] = df_ltf.groupby(label).cumcount() + 1
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_developing_bars.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add src/barforge/developing.py tests/test_developing_bars.py
git commit -m "feat(developing): developing_bars per-LTF HTF aggregate"
```

---

### Task 3: `run_developing_htf_backtest` engine + reduction proof

**Files:**
- Modify: `src/barforge/developing.py` (append the engine function + imports)
- Test: `tests/test_developing_reduction.py`

The reduction invariant: when the LTF period equals the HTF period, each bucket holds exactly one LTF bar, the developing bar equals the closed bar, and the engine must produce trades identical to `run_backtest`. We prove it by driving the SAME existing `CausalMomentum` strategy (which has no `features` method, so the engine uses the `prepare(H)`-per-step fallback) through both engines on 5min data with `htf_rule="5m"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_developing_reduction.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_developing_reduction.py -v`
Expected: FAIL with `ImportError: cannot import name 'run_developing_htf_backtest'`.

- [ ] **Step 3: Write minimal implementation**

Append to `src/barforge/developing.py`. First extend the import block at the top of the file (it currently imports only from `.resample`):

```python
# src/barforge/developing.py  — replace the existing import block with:
from __future__ import annotations

import pandas as pd

from .types import Side
from .resample import resample, _rule
from .engine import (
    _fill_market, _fill_limit_entry, _fill_stop_entry,
    _hit_sl, _hit_tp, _entry_bar_exit, _mk_pending, _close, SLIPPAGE,
)
```

Then append the engine function at the end of the file:

```python
def run_developing_htf_backtest(df_ltf: pd.DataFrame, htf_rule: str, strategy,
                                ctx: dict | None = None,
                                funding: pd.Series | None = None
                                ) -> tuple[list[dict], dict]:
    """Walk df_ltf bar by bar; at each LTF bar present the strategy with the
    developing HTF view (closed HTF bars + a developing last row) and run its
    HTF on_bar/manage. Fills/exits/costs use the LTF timeline. One position at a
    time. Returns (trades, stats) with the same shape as run_backtest.

    Strategy contract: the existing Strategy (on_bar(i)/manage(i, pos)/risk_pct/
    max_bars/entry_bar_exit) plus two optional members:
      features(htf_df) -> DataFrame   live indicators over the HTF view; the
                                      engine stores the result on strategy.feat.
      feature_window: int | None      trailing HTF bars passed to features()/
                                      prepare() (default 300; None = full history).
    If features is absent the engine calls prepare(H, ctx) each LTF step instead.
    on_bar/manage are called with the index of the developing (last) row of the
    view; trade records use the LTF bar index for signal/entry/exit/funding.
    """
    ctx = ctx or {}
    risk_pct = getattr(strategy, "risk_pct", 0.01)
    max_bars = getattr(strategy, "max_bars", None)
    entry_bar_exit = getattr(strategy, "entry_bar_exit", "skip")
    feature_window = getattr(strategy, "feature_window", 300)
    r_unit = risk_pct * 100.0

    htf_full = resample(df_ltf, htf_rule)
    dev = developing_bars(df_ltf, htf_rule)
    b_of = htf_full.index.get_indexer(dev["bucket_time"].to_numpy())

    devO = dev["devOpen"].to_numpy(); devH = dev["devHigh"].to_numpy()
    devL = dev["devLow"].to_numpy(); devC = dev["devClose"].to_numpy()

    o = df_ltf["Open"].to_numpy(); h = df_ltf["High"].to_numpy()
    l = df_ltf["Low"].to_numpy(); c = df_ltf["Close"].to_numpy()
    index = df_ltf.index
    n = len(df_ltf)

    f_idx = f_cum = None
    if funding is not None and len(funding):
        f_idx = funding.index
        f_cum = funding.to_numpy().cumsum()

    has_features = hasattr(strategy, "features")
    htf_index = htf_full.index
    hO = htf_full["Open"].to_numpy(); hH = htf_full["High"].to_numpy()
    hL = htf_full["Low"].to_numpy(); hC = htf_full["Close"].to_numpy()

    def _view(i):
        b = b_of[i]
        lo = max(0, b + 1 - feature_window) if feature_window else 0
        idx = pd.DatetimeIndex(list(htf_index[lo:b]) + [htf_index[b]],
                               name=index.name)
        return pd.DataFrame({
            "Open": list(hO[lo:b]) + [devO[i]],
            "High": list(hH[lo:b]) + [devH[i]],
            "Low": list(hL[lo:b]) + [devL[i]],
            "Close": list(hC[lo:b]) + [devC[i]],
        }, index=idx)

    closed: list[dict] = []
    n_cancelled = n_ambiguous = 0
    pending = None
    pos = None

    i = 0
    while i < n:
        H = _view(i)
        if has_features:
            strategy.df = H
            strategy.feat = strategy.features(H)
        else:
            strategy.prepare(H, ctx)
            strategy.df = H
        h_idx = len(H) - 1

        # ---- (A) in a position: manage / test exits on THIS LTF bar ----------
        if pos is not None:
            side = pos["side"]; sl = pos["sl"]; tp = pos["tp"]
            sl_px = _hit_sl(side, sl, o[i], h[i], l[i])
            tp_px = _hit_tp(side, tp, o[i], h[i], l[i]) if tp is not None else None
            xp = reason = None; fill_maker = False
            if sl_px is not None:
                xp, reason = sl_px, "sl"          # SL priority on same-LTF collision
                if tp_px is not None:
                    n_ambiguous += 1
            elif tp_px is not None:
                xp, reason, fill_maker = tp_px, "tp", True
            elif max_bars is not None and (i - pos["entry_bar"]) >= max_bars:
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG else c[i] * (1 + SLIPPAGE)
                reason = "time"
            elif i == n - 1:
                xp = c[i] * (1 - SLIPPAGE) if side == Side.LONG else c[i] * (1 + SLIPPAGE)
                reason = "finalize"
            if reason is not None:
                _close(pos, i, index[i], float(xp), reason, fill_maker,
                       risk_pct, r_unit, f_idx, f_cum, closed)
                pos = None
            else:
                new_sl = strategy.manage(h_idx, pos) if hasattr(strategy, "manage") else None
                if new_sl is not None:
                    new_sl = float(new_sl)
                    pos["sl"] = max(pos["sl"], new_sl) if side == Side.LONG \
                        else min(pos["sl"], new_sl)
            i += 1
            continue

        # ---- (B) flat with a resting order: try to fill on THIS LTF bar ------
        if pending is not None:
            side = pending["side"]; typ = pending["type"]
            if typ == "market":
                fill = _fill_market(side, o[i]); otype = "market"
            elif typ == "limit":
                fill = _fill_limit_entry(side, pending["price"], o[i], h[i], l[i]); otype = "limit"
            else:
                fill = _fill_stop_entry(side, pending["price"], o[i], h[i], l[i]); otype = "stop"
            if fill is not None:
                sl = float(pending["sl"])
                tp = None if pending["tp"] is None else float(pending["tp"])
                ok = (side == Side.LONG and sl < fill) or (side == Side.SHORT and sl > fill)
                if ok:
                    pos = {
                        "side": side, "entry": fill, "sl": sl, "tp": tp,
                        "init_sl": sl, "order_type": otype,
                        "entry_bar": i, "entry_time": index[i],
                        "signal_bar": pending["signal_bar"], "fill_bar": i,
                        "fill_lag_bars": i - pending["signal_bar"],
                        "_entry_maker": (otype == "limit"),
                    }
                    # entry-bar exit at LTF granularity (no finer sub-frame -> m1=None)
                    ebx = _entry_bar_exit(pos, otype, pending["price"], index[i],
                                          pd.Timedelta("0ns"), None,
                                          o[i], h[i], l[i], entry_bar_exit)
                    if ebx is not None:
                        xp_e, reason_e, maker_e = ebx
                        _close(pos, i, index[i], float(xp_e), reason_e, maker_e,
                               risk_pct, r_unit, f_idx, f_cum, closed)
                        pos = None
                pending = None
                i += 1
                continue
            pending["age"] += 1
            if pending["age"] >= pending["ttl_bars"]:
                n_cancelled += 1
                pending = None
            i += 1
            continue

        # ---- (C) flat & no pending: ask the strategy on the developing bar ---
        if i < n - 1:
            order = strategy.on_bar(h_idx)
            if order is not None:
                pending = _mk_pending(order, i)
        i += 1

    if pos is not None:
        last = n - 1
        side = pos["side"]
        xp = c[last] * (1 - SLIPPAGE) if side == Side.LONG else c[last] * (1 + SLIPPAGE)
        _close(pos, last, index[last], float(xp), "finalize", False,
               risk_pct, r_unit, f_idx, f_cum, closed)

    stats = {"n_cancelled": n_cancelled, "n_ambiguous": n_ambiguous, "n_flipped": 0}
    return closed, stats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_developing_reduction.py -v`
Expected: PASS (2 tests). If the structural fingerprints differ, the most likely causes are (a) `htf_rule` not collapsing to one bar per LTF bar — verify `make_ohlc(tf="5min")` timestamps are exactly on 5-minute boundaries; (b) `feature_window` smaller than the strategy's lookback.

- [ ] **Step 5: Run the FULL suite to confirm no regression**

Run: `pytest -q`
Expected: all previous 28 tests still pass plus the new ones.

- [ ] **Step 6: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add src/barforge/developing.py tests/test_developing_reduction.py
git commit -m "feat(developing): run_developing_htf_backtest engine + reduction proof"
```

---

### Task 4: Leak-free guarantees for the developing engine

**Files:**
- Test: `tests/test_developing_causality.py`

Reuse the existing `CausalMomentum` (legit) and `CheatingMomentum` (peeks 5 bars ahead) through the developing engine. Because the developing engine only ever exposes data up to the current LTF bar, future-shuffling LTF bars after `t` must not change any decision made at/before `t`. The peek-detector meta-test guards against a vacuous harness: a strategy that reads a planted future value MUST be caught.

Note: `CheatingMomentum` peeks relative to the *frame it is prepared on*. Under the developing engine its decision bar is always the developing last row, whose "future" is genuinely absent — so it cannot trade and would make a vacuous test. We therefore add a small explicit peeking strategy that stores the full LTF future at construction and is caught by the invariant.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_developing_causality.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_developing_causality.py -v`
Expected: FAIL — `test_developing_future_shuffle_invariance_legit` and the peek meta-test cannot pass until the engine exists; if Task 3 is already merged, run anyway and expect either PASS (legit) or assertion detail. The meta-test (`test_developing_peek_detector_catches_cheater`) is the one that must end up GREEN, proving the legit test is non-vacuous.

- [ ] **Step 3: Implementation**

No new source code — this task only adds tests that exercise the Task 3 engine. If `test_developing_future_shuffle_invariance_legit` fails, the engine leaks future data; debug `_view`/`developing_bars` (a leak means closed HTF rows or the developing aggregate are reading bars after `i`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_developing_causality.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add tests/test_developing_causality.py
git commit -m "test(developing): future-shuffle invariance + peek detector"
```

---

### Task 5: Live-feature path + scripted intraday entry/exit

**Files:**
- Test: `tests/test_developing_intraday.py`

This task validates two things the reduction test does not: (1) the `features(H)` path (a strategy with a `features` method, indicators computed live on the developing view, read at the last row); (2) a deterministic intraday entry that happens *inside* an HTF bucket at LTF granularity and exits the same day.

We hand-build a tiny LTF frame so prices are fully controlled. The strategy goes long the first LTF bar of the second day whose developing low has dipped to a target level, with a TP that is hit later the same day.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_developing_intraday.py
import numpy as np
import pandas as pd

from barforge.developing import run_developing_htf_backtest
from barforge.indicators import ema
from barforge.types import Side


def _frame(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows), freq="6h", tz="UTC")  # 4 LTF bars/day
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)
    df.index.name = "open_time"
    return df


def test_features_path_live_ema_on_developing_row():
    """A strategy exposing features(H) gets strategy.feat set each LTF step; the
    last row is the live EMA over [closed bars + developing close]."""
    df = _frame([
        # day 1 (4 x 6h)
        [100, 101, 99, 100], [100, 102, 99, 101], [101, 103, 100, 102], [102, 104, 101, 103],
        # day 2
        [103, 105, 102, 104], [104, 106, 103, 105], [105, 107, 104, 106], [106, 108, 105, 107],
    ])
    captured = []

    class Probe:
        risk_pct = 0.01
        feature_window = None

        def features(self, H):
            out = pd.DataFrame(index=H.index)
            out["ema2"] = ema(H["Close"], 2)
            return out

        def on_bar(self, i):
            # record (developing close, live ema at the last/developing row)
            captured.append((float(self.df["Close"].iloc[i]),
                             float(self.feat["ema2"].iloc[i])))
            return None

    run_developing_htf_backtest(df, "1d", Probe())
    # The first LTF bar of day 2 is the only step whose developing close == 104
    # (day-1 closes are 100,101,102,103). There the view is [day1-closed(103),
    # developing day2 row(104)]; ema2 with adjust=False over [103,104]:
    #   e0 = 103;  e1 = 103 + (2/3)*(104-103) = 103.6667
    day2_open = [e for c, e in captured if c == 104.0]
    assert len(day2_open) == 1
    assert np.isclose(day2_open[0], 103.0 + (2.0 / 3.0) * 1.0)


def test_intraday_entry_and_exit_within_one_htf_bucket():
    """Long fills intraday on an LTF bar and TP is hit later the SAME day."""
    df = _frame([
        # day 1 — flat structure, no signal
        [100, 100.5, 99.5, 100], [100, 100.5, 99.5, 100],
        [100, 100.5, 99.5, 100], [100, 100.5, 99.5, 100],
        # day 2 — bar0 sets up, bar1 we enter at open, bar2 hits TP, bar3 idle
        [100, 100.2, 99.8, 100],   # LTF idx 4 (day2 open): signal here
        [100, 100.3, 99.9, 100],   # LTF idx 5: market fills at open=100
        [100, 106.0, 99.9, 105],   # LTF idx 6: high 106 -> TP at 104 trades through
        [105, 105.2, 104.8, 105],  # LTF idx 7
    ])

    # Deterministic strategy: prepare() is called once per LTF bar at the top of
    # the engine loop, so a counter tracks the LTF position. Fire on LTF bar 4
    # (day-2 open). Signal -> fill next LTF bar (5) -> TP later the same day (6).
    class FireAt:
        risk_pct = 0.01
        t = -1
        def prepare(self, H, ctx):
            self.t += 1
        def on_bar(self, i):
            if self.t == 4:
                return {"side": Side.LONG, "type": "market", "price": None,
                        "sl": 98.0, "tp": 104.0, "ttl_bars": 1}
            return None

    trades, _ = run_developing_htf_backtest(df, "1d", FireAt())
    assert len(trades) == 1
    tr = trades[0]
    assert tr["signal_bar"] == 4          # decided on day-2 open LTF bar
    assert tr["entry_bar"] == 5           # filled next LTF bar (intraday)
    assert tr["exit_bar"] == 6            # TP hit later the SAME day
    assert tr["exit_reason"] == "tp"
    assert tr["side"] == Side.LONG
```

- [ ] **Step 2: Run test to verify it fails (or passes against the Task 3 engine)**

Run: `pytest tests/test_developing_intraday.py -v`
Expected: with the Task 3 engine present, these should drive real behavior. If `FireAt`'s `prepare` counter mis-tracks (prepare is called once per LTF bar, so `self.t` increments each LTF bar starting at 0), confirm `self.t == 4` lands on the 5th LTF bar = day-2 open. Fix the offset if the asserted bars are off by one.

- [ ] **Step 3: Implementation**

No new source — these tests exercise the Task 3 engine. Only `FireAt` and `Probe` are needed; keep the test minimal and deterministic.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_developing_intraday.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add tests/test_developing_intraday.py
git commit -m "test(developing): live features path + intraday entry/exit"
```

---

### Task 6: Public API exports, example, README

**Files:**
- Modify: `src/barforge/__init__.py`
- Create: `examples/developing_htf.py`
- Modify: `README.md` (append a section)
- Test: `tests/test_examples.py` (extend) OR a new `tests/test_developing_example.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_developing_example.py
import runpy


def test_developing_example_runs():
    """The example script runs end-to-end without error and prints a summary."""
    ns = runpy.run_path("examples/developing_htf.py")
    assert "trades" in ns
    assert isinstance(ns["trades"], list)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_developing_example.py -v`
Expected: FAIL with `FileNotFoundError: examples/developing_htf.py`.

- [ ] **Step 3: Implementation — exports**

Edit `src/barforge/__init__.py` to export the new API. Replace the imports/`__all__` block:

```python
# src/barforge/__init__.py  (add these two import lines after the existing ones)
from .developing import run_developing_htf_backtest, developing_bars
from .indicators import ema, sma
```

And extend `__all__`:

```python
__all__ = [
    "run_backtest", "run_developing_htf_backtest", "developing_bars",
    "ema", "sma",
    "Strategy", "StrategyLike", "Side", "Order", "Trade",
    "align_higher_tf", "resample", "summarize",
    "make_ohlc", "make_1m_5m", "load_csv", "__version__",
]
```

- [ ] **Step 4: Implementation — example**

```python
# examples/developing_htf.py
"""Developing-HTF demo on SYNTHETIC data.

A 12/21 EMA "touch" strategy: decide on the daily (HTF) structure but enter
intraday on 15min (LTF) bars. Only goes long while the daily 12 EMA is above the
21 EMA (uptrend) and the developing daily bar has dipped to touch the 12 EMA.
This is a demo of the API, not a tuned strategy.
"""
from __future__ import annotations

from barforge import (
    make_ohlc, run_developing_htf_backtest, ema, summarize, Side,
)
import pandas as pd


class EmaTouchLong:
    risk_pct = 0.01
    feature_window = 300
    max_bars = 96  # time stop in LTF bars (96 x 15min = 1 day)

    def features(self, H: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=H.index)
        out["ema12"] = ema(H["Close"], 12)
        out["ema21"] = ema(H["Close"], 21)
        return out

    def on_bar(self, i: int):
        f = self.feat
        d = self.df
        if i < 21:
            return None
        e12 = float(f["ema12"].iloc[i]); e21 = float(f["ema21"].iloc[i])
        low = float(d["Low"].iloc[i]); close = float(d["Close"].iloc[i])
        # uptrend + developing low has reached down to the 12 EMA = a "touch"
        if e12 > e21 and low <= e12 <= close:
            sl = e21                      # stop below the slower EMA
            if sl >= e12:
                return None
            tp = close + 2.0 * (close - sl)
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": sl, "tp": tp, "ttl_bars": 1}
        return None


# Run at module level so `runpy.run_path` can capture `trades` in the namespace.
# 15min LTF bars across ~60 days.
df_ltf = make_ohlc(n=4 * 24 * 60, seed=7, tf="15min", start="2024-01-01")
trades, stats = run_developing_htf_backtest(df_ltf, "1d", EmaTouchLong())
print(f"trades={len(trades)} stats={stats}")
print(summarize(trades) if trades else "no trades")
```

- [ ] **Step 5: Implementation — README**

Append a section to `README.md` documenting the developing engine. Include this content:

```markdown
## Developing-HTF backtests (reverse multi-timeframe)

`run_developing_htf_backtest(df_ltf, htf_rule, strategy)` runs your higher-
timeframe (HTF) strategy logic while the current HTF bar **develops** from
lower-timeframe (LTF) bars. The strategy is written in HTF terms and treats the
developing (not-yet-closed) last bar exactly like a closed one — the engine just
advances it one LTF bar at a time and fills orders on the LTF timeline.

```python
from barforge import make_ohlc, run_developing_htf_backtest, ema, Side

class EmaTouchLong:
    risk_pct = 0.01
    feature_window = 300            # trailing HTF bars passed to features(); None = full

    def features(self, H):          # live indicators over the developing HTF view
        import pandas as pd
        out = pd.DataFrame(index=H.index)
        out["ema12"] = ema(H["Close"], 12)
        out["ema21"] = ema(H["Close"], 21)
        return out

    def on_bar(self, i):            # i = index of the developing (last) row
        f, d = self.feat, self.df
        if i < 21: return None
        e12, e21 = f["ema12"].iloc[i], f["ema21"].iloc[i]
        if e12 > e21 and d["Low"].iloc[i] <= e12 <= d["Close"].iloc[i]:
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": e21, "tp": d["Close"].iloc[i] + 2*(d["Close"].iloc[i]-e21),
                    "ttl_bars": 1}
        return None

df_ltf = make_ohlc(n=4*24*60, seed=7, tf="15min")
trades, stats = run_developing_htf_backtest(df_ltf, "1d", EmaTouchLong())
```

**Contract.** Reuses the standard `Strategy` interface (`on_bar(i)`/`manage(i,
pos)`/`risk_pct`/`max_bars`/`entry_bar_exit`) plus two optional members:
`features(htf_df) -> DataFrame` (live indicators; stored on `strategy.feat`) and
`feature_window` (trailing HTF bars, default 300; `None` = full history). If
`features` is absent the engine calls `prepare(H, ctx)` each LTF step.

**Guarantees.** Causal/leak-free (developing view at LTF bar `t` only sees bars
`<= t`) and reduces exactly to `run_backtest` when the LTF period equals the HTF
period.
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/test_developing_example.py -v`
Expected: PASS (1 test).

- [ ] **Step 7: Run the FULL suite**

Run: `pytest -q`
Expected: every test green (original 28 + all new).

- [ ] **Step 8: Commit**

```bash
cd /Users/illiachumak/ai-agent/barforge
git add src/barforge/__init__.py examples/developing_htf.py README.md tests/test_developing_example.py
git commit -m "feat(developing): public exports, example, README"
```

---

## Notes for the implementer

- **Do not modify `engine.py`.** The developing engine imports its helpers; the existing engine and its tests stay frozen.
- **`feature_window` semantics:** it bounds how many HTF rows are handed to `features`/`prepare` each step (the developing row plus the last `feature_window-1` closed bars). For infinite-memory indicators (EMA) a window much larger than the span keeps the error below float noise; `None` forces exact full history. Strategy decisions in the reduction proof use a rolling feature whose lookback fits the window, so equality is exact.
- **Two index spaces:** `on_bar`/`manage` receive the index of the developing (last) row of the *view* (for feature lookup); everything recorded on the trade (`signal_bar`/`entry_bar`/`exit_bar`/funding times) uses the LTF bar index. Keep them distinct.
- **Performance:** `_view` concatenates a small frame each LTF bar. Fine for synthetic demos and tests; a real multi-year 15min run is slower but correct. An incremental fast-path and a `trace=True` UI event log are deliberately deferred (see the design doc) and must not change the current signature when added.
- **Out of scope:** the real BTC backtest (real 1d + 15m data, the actual strategy) is a separate follow-up in the autoresearch repo, not in barforge.
```
