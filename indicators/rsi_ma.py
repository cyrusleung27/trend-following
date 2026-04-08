"""RSI with moving average crossover indicator."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import talib

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class RSIMAIndicator(BaseIndicator):
    """RSI-MA crossover strategy.

    Computes RSI via TA-Lib and a simple moving average of the RSI.

    Entry: RSI crosses above its SMA.
    Exit: RSI crosses below its SMA.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="rsi_ma", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        rsi_period = self.params.get("rsi_period", 14)
        ma_period = self.params.get("ma_period", 20)

        rsi_arr = talib.RSI(close.values.astype(np.float64), timeperiod=rsi_period)
        rsi = pd.Series(rsi_arr, index=close.index)
        sma_rsi = rsi.rolling(ma_period).mean()

        entries = rsi.vbt.crossed_above(sma_rsi)
        entries = entries.reindex(close.index).fillna(False).astype(bool)

        exits = rsi.vbt.crossed_below(sma_rsi)
        exits = exits.reindex(close.index).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "rsi_period": {"min": 7, "max": 21, "step": 2, "type": "integer"},
            "ma_period": {"min": 10, "max": 50, "step": 5, "type": "integer"},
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
        rsi_period = params.get("rsi_period")
        ma_period = params.get("ma_period")

        if rsi_period is None or ma_period is None:
            return False
        return rsi_period > 0 and ma_period > 0
