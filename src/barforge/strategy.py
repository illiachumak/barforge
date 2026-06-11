"""Strategy base class + a structural protocol for barforge.

The engine duck-types strategies (it calls prepare/on_bar/manage and reads the
risk_pct/max_bars/entry_bar_exit attributes via getattr), so inheriting from
Strategy is optional — but it documents the contract and supplies sane defaults.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Protocol, runtime_checkable

import pandas as pd

from .types import Order


class Strategy(ABC):
    """Base class for backtest strategies. Subclass and implement on_bar.

    Class attributes configure the engine:
      risk_pct      fraction of equity risked per trade (the R unit). Default 0.01.
      max_bars      optional time stop: market-exit after N bars in a position.
      entry_bar_exit "skip" (default, optimistic) | "pessimistic". Used only when
                    no 1m frame is supplied to resolve same-bar entry/exit order.
    """
    risk_pct: float = 0.01
    max_bars: Optional[int] = None
    entry_bar_exit: str = "skip"

    def prepare(self, df: pd.DataFrame, ctx: dict) -> None:
        """Compute features over the full frame before the walk. MUST be causal:
        anything read for bar i may depend only on data up to bar i. ``ctx`` holds
        aligned higher-TF frames (see ``align_higher_tf``)."""

    @abstractmethod
    def on_bar(self, i: int) -> Optional[Order]:
        """Called at the END of bar i when FLAT. Return an order dict or None."""
        raise NotImplementedError

    def manage(self, i: int, pos: dict) -> Optional[float]:
        """Called at the END of each in-position bar. Return a tightened stop
        price or None. The engine enforces monotonic tightening."""
        return None


@runtime_checkable
class StrategyLike(Protocol):
    """Structural type for duck-typed strategies (no inheritance required)."""

    def prepare(self, df: pd.DataFrame, ctx: dict) -> None: ...

    def on_bar(self, i: int): ...
