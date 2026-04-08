"""Schaff Trend Cycle (STC) indicator."""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import vectorbt as vbt

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class STCIndicator(BaseIndicator):
    """Schaff Trend Cycle strategy.

    Applies double-stochastic smoothing to MACD to produce the STC oscillator.

    Entry: edge-triggered STC crosses above 25.
    Exit: edge-triggered STC crosses below 75.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="stc", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        fast_period = self.params.get("fast_period", 23)
        slow_period = self.params.get("slow_period", 50)
        cycle = self.params.get("cycle", 10)

        # MACD line
        fast_ema = vbt.MA.run(close, fast_period, ewm=True).ma
        slow_ema = vbt.MA.run(close, slow_period, ewm=True).ma
        macd = fast_ema - slow_ema

        # First stochastic of MACD
        macd_min = macd.rolling(cycle).min()
        macd_max = macd.rolling(cycle).max()
        denom1 = (macd_max - macd_min).replace(0, 1e-9)
        stoch_macd = 100 * (macd - macd_min) / denom1

        # Smooth the first stochastic
        smoothed = stoch_macd.ewm(alpha=0.5).mean()

        # Second stochastic
        smooth_min = smoothed.rolling(cycle).min()
        smooth_max = smoothed.rolling(cycle).max()
        denom2 = (smooth_max - smooth_min).replace(0, 1e-9)
        second_stoch = 100 * (smoothed - smooth_min) / denom2

        # STC
        stc = second_stoch.ewm(alpha=0.5).mean()

        # Edge-triggered signals
        _above = stc > 25
        entries = (_above & ~_above.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)

        _below = stc < 75
        exits = (_below & ~_below.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "fast_period": {"min": 10, "max": 30, "step": 5, "type": "integer"},
            "slow_period": {"min": 30, "max": 80, "step": 10, "type": "integer"},
            "cycle": {"min": 5, "max": 20, "step": 5, "type": "integer"},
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
        fast_period = params.get("fast_period")
        slow_period = params.get("slow_period")
        cycle = params.get("cycle")

        if fast_period is None or slow_period is None or cycle is None:
            return False
        if not all(isinstance(v, int) and v > 0 for v in [fast_period, slow_period, cycle]):
            return False
        return fast_period < slow_period
