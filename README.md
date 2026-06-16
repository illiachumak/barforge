# barforge

A customizable backtest engine with a order lifecycle
(market / limit / stop), fully custom strategies, and **lookahead-free
multi-timeframe** support. Built as a more customizable alternative to
`backtesting.py`, and shipped with an adversarial test suite that *proves* the
engine does not leak the future.

## Install

```bash
pip install -e ".[dev]"
pytest          # 28 passed
```

## Quickstart

```python
from barforge import run_backtest, summarize, make_ohlc, Strategy, Side

class EveryNBars(Strategy):
    max_bars = 10
    def prepare(self, df, ctx):
        self.c = df["Close"].to_numpy()
    def on_bar(self, i):
        if i % 20 == 0:
            c = self.c[i]
            return {"side": Side.LONG, "type": "market", "price": None,
                    "sl": c * 0.99, "tp": c * 1.02, "ttl_bars": 1}
        return None

df = make_ohlc(n=500, seed=7)
trades, stats = run_backtest(df, EveryNBars())
print(summarize(trades))
```

See `examples/` for an SMA crossover (≈ break-even after costs) and a
multi-timeframe strategy.

## Data contract

`run_backtest(df, strategy, ctx=None, funding=None, df_1m=None)` expects an
OHLCV `pandas.DataFrame` with a **tz-aware UTC `DatetimeIndex`** and columns
`Open, High, Low, Close` (float) plus optional `Volume`. Bars are stamped by
their OPEN time and cover `[open, open + tf)`. Use `make_ohlc` for synthetic
data, `load_csv` to load your own, and `resample` to derive higher timeframes.

## Strategy contract

Subclass `Strategy` (or duck-type `prepare`/`on_bar`/`manage`):

- `prepare(df, ctx)` — compute features over the full frame. **Must be causal**:
  what you read for bar `i` may depend only on data up to `i`.
- `on_bar(i) -> order | None` — called at the END of bar `i` when flat. Return
  `{"side", "type", "price", "sl", "tp", "ttl_bars"}` or `None`.
- `manage(i, pos) -> new_sl | None` — tighten the stop; the engine ratchets it
  monotonically.
- Attributes: `risk_pct` (R unit), `max_bars` (time stop), `entry_bar_exit`.

## Multi-timeframe

```python
htf = resample(exec_df, "1h")
ctx = {"htf": align_higher_tf(exec_df, htf)}   # lookahead-free alignment
run_backtest(exec_df, strat, ctx=ctx)          # strat reads ctx["htf"]
```
`align_higher_tf` guarantees the row at exec bar `t` only sees HTF bars that
have already CLOSED by `t` — no future leak.

## Modeled biases (honest by design)

- **Entry-bar exit.** Without a 1m frame, `entry_bar_exit="skip"` (default) does
  not test SL/TP on the fill bar (optimistic). Pass `df_1m=` to resolve same-bar
  exits exactly, or set `entry_bar_exit="pessimistic"`.
- **Sub-bar conservative SL.** When a single 1m bar (or a bar with no 1m data)
  hits both SL and TP, the engine assumes SL — the data-limited floor.

## Correctness

`tests/` proves the engine is lookahead-free with adversarial property tests
(future-shuffle invariance, causal-prefix, perturbation locality, naive-engine
parity, brute-force MTF alignment) plus a peek-detector that confirms the harness
catches a deliberately cheating strategy. See the tests for the guarantees.

## License

MIT.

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
`features` is absent the engine calls `prepare(H, ctx)` each LTF step. `on_bar`
and `manage` receive the developing-row index, not the LTF bar index;
`max_bars` counts LTF bars.

**Guarantees.** Causal/leak-free (developing view at LTF bar `t` only sees bars
`<= t`) and reduces exactly to `run_backtest` when the LTF period equals the HTF
period.
