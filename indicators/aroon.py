"""Aroon trend indicator."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import talib

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class AroonIndicator(BaseIndicator):
    """Aroon level-based trend strategy.

    Computes Aroon Up and Aroon Down using TA-Lib. Entry when Aroon Up exceeds
    the up_threshold, exit when Aroon Down exceeds the down_threshold.

    - period: lookback period for Aroon calculation
    - up_threshold: level above which Aroon Up triggers entry
    - down_threshold: level above which Aroon Down triggers exit
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="aroon", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        period = self.params.get("period", 25)
        up_threshold = self.params.get("up_threshold", 70)
        down_threshold = self.params.get("down_threshold", 70)

        high = kwargs.get("high", close)
        low = kwargs.get("low", close)

        aroon_down, aroon_up = talib.AROON(
            high.values.astype(np.float64),
            low.values.astype(np.float64),
            timeperiod=period,
        )

        aroon_up_series = pd.Series(aroon_up, index=close.index)
        aroon_down_series = pd.Series(aroon_down, index=close.index)

        _up_above = aroon_up_series > up_threshold
        entries = (_up_above & ~_up_above.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)
        _down_above = aroon_down_series > down_threshold
        exits = (_down_above & ~_down_above.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "period": {"min": 10, "max": 50, "type": "integer"},
            "up_threshold": {"min": 50, "max": 90, "step": 20},
            "down_threshold": {"min": 50, "max": 90, "step": 20},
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
        up_threshold = params.get("up_threshold")
        down_threshold = params.get("down_threshold")

        if period is None or up_threshold is None or down_threshold is None:
            return False
        if not (period > 0):
            return False
        if not (0 <= up_threshold <= 100):
            return False
        if not (0 <= down_threshold <= 100):
            return False
        return True
