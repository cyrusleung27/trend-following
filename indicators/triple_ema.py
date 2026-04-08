"""Triple EMA crossover indicator."""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import vectorbt as vbt

from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.utils import build_parameter_grid


class TripleEMAIndicator(BaseIndicator):
    """Triple EMA crossover strategy.

    Entry: any pairwise crossed_above among three EMAs (OR logic).
    Exit: any pairwise crossed_below among three EMAs (OR logic).

    Matches the pattern from SPY-3EMA.ipynb.
    """

    def __init__(self, params: Dict = None):
        super().__init__(name="triple_ema", params=params)

    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        ema1_window = self.params.get("ema1", 10)
        ema2_window = self.params.get("ema2", 50)
        ema3_window = self.params.get("ema3", 100)

        ema1 = vbt.MA.run(close, ema1_window, ewm=True).ma
        ema2 = vbt.MA.run(close, ema2_window, ewm=True).ma
        ema3 = vbt.MA.run(close, ema3_window, ewm=True).ma

        # Entry: any pairwise crossed_above (OR logic)
        entries = (
            ema1.vbt.crossed_above(ema2)
            | ema1.vbt.crossed_above(ema3)
            | ema2.vbt.crossed_above(ema3)
        )
        entries = entries.reindex(close.index).fillna(False).astype(bool)

        # Exit: any pairwise crossed_below (OR logic)
        exits = (
            ema1.vbt.crossed_below(ema2)
            | ema1.vbt.crossed_below(ema3)
            | ema2.vbt.crossed_below(ema3)
        )
        exits = exits.reindex(close.index).fillna(False).astype(bool)

        return entries, exits

    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        param_ranges = {
            "ema1": {"min": 4, "max": 48, "type": "integer"},
            "ema2": {"min": 50, "max": 100, "step": 10, "type": "integer"},
            "ema3": {"min": 100, "max": 260, "step": 20, "type": "integer"},
        }
        constraints = ["ema1 < ema2", "ema1 < ema3"]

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
        ema1 = params.get("ema1")
        ema2 = params.get("ema2")
        ema3 = params.get("ema3")

        if ema1 is None or ema2 is None or ema3 is None:
            return False
        if not all(isinstance(v, int) and v > 0 for v in [ema1, ema2, ema3]):
            return False
        return ema1 < ema2 and ema1 < ema3
