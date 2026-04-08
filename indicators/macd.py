"""MACD (Moving Average Convergence Divergence) indicator."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import talib

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class MACDIndicator(BaseIndicator):
    """MACD crossover strategy.

    Computes MACD line and signal line using TA-Lib. Entry when MACD crosses
    above the signal line, exit when MACD crosses below.

    - fast_period: fast EMA period for MACD line
    - slow_period: slow EMA period for MACD line
    - signal_period: signal line EMA period
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="macd", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        fast_period = self.params.get("fast_period", 12)
        slow_period = self.params.get("slow_period", 26)
        signal_period = self.params.get("signal_period", 9)

        macd_arr, signal_arr, hist_arr = talib.MACD(
            close.values.astype(np.float64),
            fastperiod=fast_period,
            slowperiod=slow_period,
            signalperiod=signal_period,
        )

        macd_series = pd.Series(macd_arr, index=close.index)
        signal_series = pd.Series(signal_arr, index=close.index)

        entries = macd_series.vbt.crossed_above(signal_series).fillna(False).astype(bool)
        exits = macd_series.vbt.crossed_below(signal_series).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "fast_period": {"min": 6, "max": 24, "type": "integer"},
            "slow_period": {"min": 20, "max": 52, "step": 8},
            "signal_period": {"min": 5, "max": 15, "type": "integer"},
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
        signal = params.get("signal_period")

        if fast is None or slow is None or signal is None:
            return False
        if not (fast > 0 and slow > 0 and signal > 0):
            return False
        if not (fast < slow):
            return False
        return True
