"""barforge — a customizable low-timeframe backtest framework.

Realistic order lifecycle (market/limit/stop), fully custom strategies, and
lookahead-free multi-timeframe support.
"""
from .types import Side, Order, Trade
from .strategy import Strategy, StrategyLike
from .engine import run_backtest
from .mtf import align_higher_tf
from .resample import resample
from .metrics import summarize
from .data import make_ohlc, make_1m_5m, load_csv
from .developing import run_developing_htf_backtest, developing_bars
from .indicators import ema, sma

__version__ = "0.1.0"

__all__ = [
    "run_backtest", "run_developing_htf_backtest", "developing_bars",
    "ema", "sma",
    "Strategy", "StrategyLike", "Side", "Order", "Trade",
    "align_higher_tf", "resample", "summarize",
    "make_ohlc", "make_1m_5m", "load_csv", "__version__",
]
