"""Bollinger Bands breakout indicator."""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import vectorbt as vbt

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class BBandsIndicator(BaseIndicator):
    """Bollinger Bands breakout strategy.

    Entry: close crosses above the upper band (SMA + num_std * std).
    Exit: close crosses below the middle band (SMA).

    Uses population std (ddof=0) per Bollinger's original formulation.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="bbands", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        window = self.params.get("window", 20)
        num_std = self.params.get("num_std", 2.0)

        sma = close.rolling(window).mean()
        std = close.rolling(window).std(ddof=0)
        upper = sma + num_std * std
        middle = sma

        entries = close.vbt.crossed_above(upper)
        entries = entries.reindex(close.index).fillna(False).astype(bool)

        exits = close.vbt.crossed_below(middle)
        exits = exits.reindex(close.index).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "window": {"min": 10, "max": 60, "step": 10, "type": "integer"},
            "num_std": {"min": 1.5, "max": 3.0, "step": 0.5, "type": "float"},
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
        window = params.get("window")
        num_std = params.get("num_std")

        if window is None or num_std is None:
            return False
        return window > 0 and num_std > 0
