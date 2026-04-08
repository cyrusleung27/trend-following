"""Kaufman Adaptive Moving Average (KAMA) indicator."""

from typing import Dict, List, Optional, Tuple

import numba
import pandas as pd
import numpy as np
import vectorbt as vbt

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


@numba.njit(cache=True)
def _kama_loop(values, n, er_period, fast_sc, slow_sc, kama_init):
    """Numba-accelerated KAMA computation with O(1) sliding-window volatility.

    Replaces the per-iteration np.sum(np.abs(np.diff(...))) (3 temp arrays)
    with a scalar sliding window sum. ~100-200x faster than the Python loop.
    """
    kama = np.empty(n)
    for i in range(er_period - 1):
        kama[i] = np.nan
    kama[er_period - 1] = kama_init

    # Pre-compute abs diffs for sliding window
    abs_diffs = np.empty(n)
    abs_diffs[0] = 0.0
    for i in range(1, n):
        abs_diffs[i] = abs(values[i] - values[i - 1])

    # Initial volatility sum: sum of abs_diffs[1..er_period]
    # Guard: only compute when the main loop will execute (n > er_period)
    volatility = 0.0
    if er_period < n:
        for j in range(1, er_period + 1):
            volatility += abs_diffs[j]

    # Recursive KAMA with sliding volatility
    for i in range(er_period, n):
        if i > er_period:
            volatility += abs_diffs[i] - abs_diffs[i - er_period]
        change = abs(values[i] - values[i - er_period])
        er = 0.0 if volatility == 0.0 else change / volatility
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[i] = kama[i - 1] + sc * (values[i] - kama[i - 1])
    return kama


class KAMAIndicator(BaseIndicator):
    """KAMA dual-crossover strategy.

    Computes fast and slow KAMA lines using the Kaufman Adaptive Moving Average
    algorithm with configurable parameters. Entry when fast KAMA crosses above
    slow KAMA, exit when fast KAMA crosses below slow KAMA.

    - er_period: ER lookback for fast KAMA (shorter = more adaptive)
    - fast_period: shared internal fast smoothing constant
    - slow_period: ER lookback for slow KAMA (longer = smoother baseline)
    - Slow smoothing constant hardcoded to 30 (standard KAMA default).
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="kama", params=params)

    def _compute_kama(self, close: pd.Series, er_period: int,
                      fast_period: int, slow_period: int) -> pd.Series:
        """Compute KAMA using the notebook's 3-parameter formula.

        Args:
            close: Price series.
            er_period: Efficiency Ratio lookback period.
            fast_period: Fast smoothing constant period.
            slow_period: Slow smoothing constant period.

        Returns:
            KAMA series with same index as input.
        """
        values = close.values.astype(np.float64)
        n = len(values)

        fast_sc = 2.0 / (fast_period + 1)
        slow_sc = 2.0 / (slow_period + 1)

        if n < er_period:
            kama = np.full(n, np.nan)
            return pd.Series(kama, index=close.index, name="KAMA")

        # Initialize KAMA with SMA of first er_period bars
        kama_init = np.mean(values[:er_period])

        kama = _kama_loop(values, n, er_period, fast_sc, slow_sc, kama_init)

        result = pd.Series(kama, index=close.index, name="KAMA")

        if self.params.get("use_median", False):
            result = result.rolling(window=5, center=False).median()

        return result

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        er_period = self.params.get("er_period", 10)       # ER lookback for fast KAMA
        fast_period = self.params.get("fast_period", 2)    # shared fast smoothing
        slow_period = self.params.get("slow_period", 30)   # ER lookback for slow KAMA

        SLOW_SC_PERIOD = 30  # slow smoothing constant (same as TA-Lib default)

        fast_kama = self._compute_kama(close, er_period, fast_period, SLOW_SC_PERIOD)
        slow_kama = self._compute_kama(close, slow_period, fast_period, SLOW_SC_PERIOD)

        entries = fast_kama.vbt.crossed_above(slow_kama).fillna(False).astype(bool)
        exits = fast_kama.vbt.crossed_below(slow_kama).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "fast_period": {"min": 2, "max": 10, "type": "integer"},
            "slow_period": {"min": 20, "max": 40, "step": 5},
            "er_period": {"min": 8, "max": 14, "step": 2},
            "use_median": {"type": "boolean", "values": [True, False]},
        }
        constraints = ["fast_period < slow_period"]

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
        fast = params.get("fast_period")
        slow = params.get("slow_period")
        er = params.get("er_period")

        if fast is None or slow is None or er is None:
            return False
        if not (fast < slow):
            return False
        if not (er > 0):
            return False
        return True
