"""Core value types for barforge."""
from __future__ import annotations

from enum import Enum
from typing import Optional, TypedDict


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


class Order(TypedDict, total=False):
    """What a strategy's on_bar returns (None = no order)."""
    side: Side
    type: str                 # "market" | "limit" | "stop"
    price: Optional[float]    # trigger for limit/stop; ignored for market
    sl: float
    tp: Optional[float]
    ttl_bars: int             # cancel unfilled limit/stop after N bars


class Trade(TypedDict, total=False):
    """A closed trade returned by run_backtest."""
    side: Side
    entry: float
    sl: float
    tp: Optional[float]
    init_sl: float
    order_type: str
    entry_bar: int
    entry_time: object
    signal_bar: int
    fill_bar: int
    fill_lag_bars: int
    exit_bar: int
    exit_time: object
    exit_price: float
    exit_reason: str
    gross_R: float
    fee_R: float
    funding_R: float
    R: float
