from trading_system.indicators.alma import ALMAIndicator
from trading_system.indicators.aroon import AroonIndicator
from trading_system.indicators.base import BaseIndicator
from trading_system.indicators.bbands import BBandsIndicator
from trading_system.indicators.donchian import DonchianIndicator
from trading_system.indicators.kama import KAMAIndicator
from trading_system.indicators.macd import MACDIndicator
from trading_system.indicators.rsi_ma import RSIMAIndicator
from trading_system.indicators.stc import STCIndicator
from trading_system.indicators.supertrend import SupertrendIndicator
from trading_system.indicators.trix import TRIXIndicator
from trading_system.indicators.triple_ema import TripleEMAIndicator
from trading_system.indicators.utils import (
    EXCLUSIVE_GROUPS,
    build_parameter_grid,
    check_constraint,
    filter_by_constraints,
    filter_valid_combos,
    generate_range_grid,
    is_log_spaced,
    is_valid_indicator_combo,
)

INDICATOR_REGISTRY = {
    "triple_ema": TripleEMAIndicator,
    "kama": KAMAIndicator,
    "donchian": DonchianIndicator,
    "supertrend": SupertrendIndicator,
    "macd": MACDIndicator,
    "aroon": AroonIndicator,
    "bbands": BBandsIndicator,
    "trix": TRIXIndicator,
    "alma": ALMAIndicator,
    "rsi_ma": RSIMAIndicator,
    "stc": STCIndicator,
}

__all__ = [
    "ALMAIndicator",
    "AroonIndicator",
    "BaseIndicator",
    "BBandsIndicator",
    "DonchianIndicator",
    "KAMAIndicator",
    "MACDIndicator",
    "RSIMAIndicator",
    "STCIndicator",
    "SupertrendIndicator",
    "TRIXIndicator",
    "TripleEMAIndicator",
    "INDICATOR_REGISTRY",
    "EXCLUSIVE_GROUPS",
    "generate_range_grid",
    "check_constraint",
    "filter_by_constraints",
    "filter_valid_combos",
    "is_log_spaced",
    "is_valid_indicator_combo",
    "build_parameter_grid",
]
