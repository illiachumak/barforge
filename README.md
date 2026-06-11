# barforge

A customizable low-timeframe backtest engine with a realistic order lifecycle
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
