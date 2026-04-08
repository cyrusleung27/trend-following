"""Arnaud Legoux Moving Average (ALMA) indicator."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class ALMAIndicator(BaseIndicator):
    """ALMA crossover strategy.

    Computes the Arnaud Legoux Moving Average using Gaussian-weighted
    rolling windows (vectorized via numpy stride tricks).

    Entry: close crosses above ALMA.
    Exit: close crosses below ALMA.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="alma", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        window = self.params.get("window", 20)
        sigma = self.params.get("sigma", 6.0)
        offset = 0.85

        close_arr = close.values.astype(np.float64)

        # Precompute Gaussian weights
        m = int(offset * (window - 1))
        s = window / sigma
        i = np.arange(window)
        weights = np.exp(-((i - m) ** 2) / (2 * s * s))
        weights = weights / weights.sum()

        # Vectorized rolling dot product via sliding_window_view
        windows = np.lib.stride_tricks.sliding_window_view(close_arr, window)
        alma_values = windows @ weights

        # Pad leading NaNs to match original index length
        alma_arr = np.full(len(close_arr), np.nan)
        alma_arr[window - 1 :] = alma_values
        alma = pd.Series(alma_arr, index=close.index)

        entries = close.vbt.crossed_above(alma)
        entries = entries.reindex(close.index).fillna(False).astype(bool)

        exits = close.vbt.crossed_below(alma)
        exits = exits.reindex(close.index).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "window": {"min": 10, "max": 100, "step": 10, "type": "integer"},
            "sigma": {"min": 5.0, "max": 7.0, "step": 1.0, "type": "float"},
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
        sigma = params.get("sigma")

        if window is None or sigma is None:
            return False
        return window > 0 and sigma > 0
