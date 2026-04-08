"""TRIX (triple-smoothed EMA rate of change) indicator."""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import vectorbt as vbt

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class TRIXIndicator(BaseIndicator):
    """TRIX crossover strategy.

    Computes a triple-smoothed EMA, then its rate of change (TRIX line),
    and a signal line (EMA of TRIX).

    Entry: TRIX crosses above signal line.
    Exit: TRIX crosses below signal line.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="trix", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        period = self.params.get("period", 15)
        signal_period = self.params.get("signal_period", 9)

        ema1 = vbt.MA.run(close, period, ewm=True).ma
        ema2 = vbt.MA.run(ema1, period, ewm=True).ma
        ema3 = vbt.MA.run(ema2, period, ewm=True).ma

        # Drop NaNs before pct_change to avoid spurious warnings, then reindex
        ema3_clean = ema3.dropna()
        trix = (ema3_clean.pct_change() * 100).reindex(close.index)

        signal = vbt.MA.run(trix, signal_period, ewm=True).ma

        entries = trix.vbt.crossed_above(signal)
        entries = entries.reindex(close.index).fillna(False).astype(bool)

        exits = trix.vbt.crossed_below(signal)
        exits = exits.reindex(close.index).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "period": {"min": 10, "max": 30, "step": 5, "type": "integer"},
            "signal_period": {"min": 5, "max": 15, "step": 2, "type": "integer"},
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
        signal_period = params.get("signal_period")

        if period is None or signal_period is None:
            return False
        return period > 0 and signal_period > 0
