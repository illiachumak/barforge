# Developing-HTF backtest engine for barforge

**Date:** 2026-06-16
**Status:** Approved design, pre-implementation

## Problem

barforge can backtest a strategy on a single execution timeframe and read
lookahead-free *closed* higher-timeframe (HTF) context via `align_higher_tf`.
The existing intrabar machinery (`_resolve_1m`) only uses sub-bars to decide the
order of SL/TP hits inside one exec bar.

We want the inverse of classic multi-timeframe: run **HTF strategy logic** while
the HTF bar **develops step-by-step from LTF bars**. The strategy decides on the
1d *structure* but can enter and manage a position *inside the day* at LTF
(e.g. 15m) granularity. Concretely: at each LTF step the strategy sees a
partially-formed daily candle (running open / high-so-far / low-so-far /
last-close) and treats it exactly as if it were a closed bar — just "stopped"
where the LTF currently is.

This must be general (HTF/LTF, not bound to 1d/15m) and structured so a UI
backtest service (animating the daily bar growing in LTF steps) can sit on top
later.

## Core invariant (reduction)

When the LTF period equals the HTF period, each HTF bar contains exactly one LTF
bar, the developing bar equals the closed bar, and the new engine must behave
**identically to the existing `run_backtest`**. The developing engine is a strict
superset of the current engine, not a separate code path. This is an explicit
test.

## Causality model (Variant A)

At LTF step `t` inside HTF period `H`:

- **developing bar** = aggregate of LTF bars `[htf_open .. t]` *inclusive*:
  running open (first LTF open), high-so-far (max), low-so-far (min),
  last-close (LTF `t` close), plus metadata: number of sub-bars so far and
  fraction of the HTF period elapsed.
- **closed HTF history** = the real closed HTF bars before `H`, derived by an
  exact left-closed resample of the LTF frame (same convention as
  `resample.py`).
- The decision is made at the **end of LTF `t`**; the resulting order fills at
  the **open of LTF `t+1`**. This is the existing `signal i → fill i+1`
  convention already proven leak-free by `test_separation.py` /
  `test_causality.py`.

Everything the strategy sees at step `t` is closed information (closed LTF bars
up to `t`, closed HTF history, and the developing aggregate of those closed LTF
bars). No future leak.

## Strategy API

Reuse the existing `Strategy` contract (`prepare`, `on_bar(i)`, `manage(i, pos)`,
`risk_pct`, `max_bars`, `entry_bar_exit`). Add **one optional method**:

```python
def features(self, htf_df: pd.DataFrame) -> pd.DataFrame:
    """Causal, vectorized indicators over the HTF view (12/21 EMA, etc.).
    The engine uses the LAST row as the current (developing) values."""
```

Optional attribute:

```python
feature_window: int | None = 300   # trailing HTF bars passed to features(); None = full history
```

Per LTF step the engine:

1. updates the developing last row of the HTF view `H`,
2. computes `feat = strategy.features(H_window)` (trailing window slice), stores
   `self.feat`, sets `self.df = H`,
3. calls `on_bar(len(H) - 1)` — the strategy reads index `-1` (the developing
   bar) exactly as it would a closed bar,
4. routes the returned `Order` onto the LTF timeline.

If `features` is not defined, the engine falls back to calling `prepare(H)` each
step (correct but slower).

`manage(i, pos)` is called each in-position LTF step with the same developing-view
semantics; the engine ratchets the stop monotonically as it does today.

## Execution layer (reuse `engine.py`)

Fills run on the **LTF frame** using the existing per-bar helpers
(`_fill_market`, `_fill_limit_entry`, `_fill_stop_entry`, `_hit_sl`, `_hit_tp`).
One position at a time. SL/TP are tested each LTF bar; when both hit inside a
single LTF bar, resolve conservatively to SL (an even-finer sub-frame resolver,
analogous to today's `_resolve_1m`, may be added later but is out of scope now).
R, fees, funding and `summarize` are unchanged.

## Indicator recomputation (pure-function over view)

`features(H)` runs over `H = [closed HTF bars + developing row]` and the engine
takes the last row. Optimization: the strategy declares `feature_window` (e.g.
300 HTF bars) and the engine slices `H` to the last K rows before calling. For
EMA-like infinite-memory indicators a sufficiently large K makes the error
smaller than float noise; `feature_window=None` forces full history (exact,
slower).

## Deliverables (this step)

New files / changes — the existing engine and all 28 tests are untouched:

- `src/barforge/indicators.py` — `ema(series, span)`, `sma(series, n)` (thin,
  pandas-based, no ta-lib).
- `src/barforge/developing.py` — `run_developing_htf_backtest(df_ltf, htf_rule,
  strategy, ctx=None, funding=None) -> (trades, stats)`, reusing the fill helpers
  from `engine.py`.
- `examples/developing_htf.py` — demo on **synthetic** data: a 12/21 EMA "touch"
  HTF strategy driven by LTF steps, to exercise the API.
- README section.

Designed so an optional `trace=True` per-LTF-step event log (developing OHLC,
fraction formed, last-row features, pending/position state, fills/exits) can be
added later as the UI service seam, without changing the current signature.

**Out of scope now:** the real BTC backtest (real 1d + 15m data, the actual
strategy) is a separate later step in the autoresearch repo, not in barforge.

## Tests (new)

- **reduction:** LTF == HTF produces identical trades to `run_backtest`.
- **leak-free:** future-shuffling LTF bars after `t` does not change decisions up
  to `t`; a deliberately-cheating peek-detector dev strategy MUST fail the
  invariant (mirrors `test_causality.py`).
- **developing aggregation:** at HTF close the developing bar equals the real
  resample bar.
- **live-EMA:** the EMA value on the developing row matches a manual computation.
- **scripted e2e:** a deterministic intraday entry/exit scenario.

## Open items resolved

- Function name: `run_developing_htf_backtest`.
- Trace/UI event log: deferred (engine designed to accept it later).
- Real BTC data + strategy: deferred to a follow-up step.
