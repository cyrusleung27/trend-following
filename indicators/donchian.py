"""Donchian channel breakout indicator with ATR-based dynamic stop."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import talib

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class DonchianIndicator(BaseIndicator):
    """Donchian channel breakout with ATR-adjusted dynamic stop.

    Entry: close breaks above the upper Donchian channel (yesterday's high).
    Exit: close breaks below an ATR-adjusted lower channel.

    Matches the Donchian + ATR pattern from TQQQ-3EMA+Donchain+ADX.ipynb.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="donchian", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        period = self.params.get("period", 20)
        atr_period = self.params.get("atr_period", 14)
        atr_multiplier = self.params.get("atr_multiplier", 2.0)

        high = kwargs.get("high", close)
        low = kwargs.get("low", close)

        # Upper channel: highest high over period, shifted by 1 (yesterday's value)
        upper_channel = high.rolling(period).max().shift(1)
        # Lower channel: lowest low over period, shifted by 1
        lower_channel = low.rolling(period).min().shift(1)

        # ATR via talib
        atr = pd.Series(
            talib.ATR(
                high.values.astype(np.float64),
                low.values.astype(np.float64),
                close.values.astype(np.float64),
                timeperiod=atr_period,
            ),
            index=close.index,
        ).shift(1)

        # Dynamic stop: lower channel adjusted by ATR
        dynamic_stop = lower_channel - atr_multiplier * atr

        # Entry: edge-triggered breakout above upper channel (fire on False→True only)
        _above = close > upper_channel
        entries = (_above & ~_above.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)
        # Exit: edge-triggered break below ATR-adjusted lower channel
        _below = close < dynamic_stop
        exits = (_below & ~_below.shift(1).fillna(False).infer_objects(copy=False)).fillna(False).infer_objects(copy=False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "period": {"min": 10, "max": 60, "step": 5},
            "atr_period": {"min": 10, "max": 20, "step": 5},
            "atr_multiplier": {"min": 1.0, "max": 3.0, "step": 0.5, "type": "float"},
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
        atr_period = params.get("atr_period")
        atr_multiplier = params.get("atr_multiplier")

        if period is None or atr_period is None or atr_multiplier is None:
            return False
        return period > 0 and atr_period > 0 and atr_multiplier > 0
