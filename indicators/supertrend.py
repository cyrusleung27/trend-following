"""Supertrend indicator with ATR-based adaptive bands."""

from typing import Dict, List, Optional, Tuple

import numba
import numpy as np
import pandas as pd
import talib

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


@numba.njit(cache=True)
def _supertrend_ratchet(basic_upper, basic_lower, close_vals, period, n):
    """Numba-accelerated Supertrend ratchet loop.

    Computes final upper/lower bands and direction using the recursive
    ratchet logic. ~50-100x faster than the equivalent Python loop.
    """
    final_upper = np.empty(n)
    final_lower = np.empty(n)
    direction = np.empty(n)

    # Fill pre-warmup with NaN
    for i in range(period - 1):
        final_upper[i] = np.nan
        final_lower[i] = np.nan
        direction[i] = np.nan

    # First valid index after ATR warm-up
    start = period - 1
    final_upper[start] = basic_upper[start]
    final_lower[start] = basic_lower[start]
    direction[start] = -1.0

    for i in range(period, n):
        # Upper band ratchet: only move down, reset if price broke above
        if basic_upper[i] < final_upper[i - 1] or close_vals[i - 1] > final_upper[i - 1]:
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = final_upper[i - 1]

        # Lower band ratchet: only move up, reset if price broke below
        if basic_lower[i] > final_lower[i - 1] or close_vals[i - 1] < final_lower[i - 1]:
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = final_lower[i - 1]

        # Direction
        if close_vals[i] > final_upper[i]:
            direction[i] = 1.0
        elif close_vals[i] < final_lower[i]:
            direction[i] = -1.0
        else:
            direction[i] = direction[i - 1]

    return final_upper, final_lower, direction


class SupertrendIndicator(BaseIndicator):
    """Supertrend trend-following indicator.

    Uses ATR-based upper/lower bands with recursive ratchet logic to
    determine trend direction. Entry on bearish-to-bullish transition,
    exit on bullish-to-bearish transition.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="supertrend", params=params)

    def _compute_supertrend(
        self,
        close: pd.Series,
        high: pd.Series,
        low: pd.Series,
        period: int,
        multiplier: float,
    ) -> Tuple[pd.Series, pd.Series]:
        """Compute Supertrend line and direction.

        Args:
            close: Closing prices.
            high: High prices.
            low: Low prices.
            period: ATR lookback period.
            multiplier: ATR multiplier for band width.

        Returns:
            Tuple of (supertrend_line, direction) as pd.Series.
            direction: 1 = bullish, -1 = bearish.
        """
        n = len(close)
        hl2 = (high + low) / 2

        atr = pd.Series(
            talib.ATR(
                high.values.astype(np.float64),
                low.values.astype(np.float64),
                close.values.astype(np.float64),
                timeperiod=period,
            ),
            index=close.index,
        )
        atr = atr.fillna(0.0)

        basic_upper = (hl2 + multiplier * atr).values.astype(np.float64)
        basic_lower = (hl2 - multiplier * atr).values.astype(np.float64)
        close_vals = close.values.astype(np.float64)

        final_upper, final_lower, direction = _supertrend_ratchet(
            basic_upper, basic_lower, close_vals, period, n
        )

        # Build supertrend line: bullish uses lower band, bearish uses upper band
        supertrend_vals = np.where(direction == 1.0, final_lower, final_upper)
        supertrend_line = pd.Series(supertrend_vals, index=close.index, name="supertrend")

        if self.params.get("use_median", False):
            supertrend_line = supertrend_line.rolling(window=5, center=False).median()

        direction_series = pd.Series(direction, index=close.index, name="direction")
        return supertrend_line, direction_series

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        period = self.params.get("period", 5)
        multiplier = self.params.get("multiplier", 3.4)
        high = kwargs.get("high", close)
        low = kwargs.get("low", close)

        supertrend_line, direction = self._compute_supertrend(
            close, high, low, period, multiplier
        )

        # Entries: direction transitions from -1 to 1
        entries = ((direction == 1) & (direction.shift(1) == -1)).fillna(False).astype(bool)
        # Exits: direction transitions from 1 to -1
        exits = ((direction == -1) & (direction.shift(1) == 1)).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "period": {"min": 5, "max": 25, "type": "integer"},
            "multiplier": {"min": 1.5, "max": 5.0, "step": 0.5, "type": "float"},
            "use_median": {"type": "boolean", "values": [True, False]},
        }
        constraints = None

        if param_config:
            for pname, spec in param_config.get("parameters", {}).items():
                if pname in param_ranges:
                    param_ranges[pname].update(spec)
                else:
                    param_ranges[pname] = spec
            yaml_constraints = param_config.get("constraints")
            if yaml_constraints is not None:
                constraints = yaml_constraints

        return build_parameter_grid(param_ranges, constraints)

    def validate_params(self, params: Dict) -> bool:
        period = params.get("period")
        multiplier = params.get("multiplier")
        if period is None or multiplier is None:
            return False
        return period > 0 and multiplier > 0
