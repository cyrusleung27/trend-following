"""Base class for all trading indicators."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import pandas as pd


class BaseIndicator(ABC):
    """Abstract base class for trading indicators.

    Subclasses must implement generate_signals(), get_parameter_grid(),
    and validate_params(). generate_signals returns (entries, exits) as
    boolean pd.Series, directly compatible with vbt.Portfolio.from_signals().
    """

    def __init__(self, name: str, params: Optional[Dict] = None):
        self.name = name
        self.params = params or {}
        self._cache: Dict = {}

    @abstractmethod
    def generate_signals(self, close: pd.Series, **kwargs) -> Tuple[pd.Series, pd.Series]:
        """Generate entry and exit signals.

        Args:
            close: Series of closing prices.
            **kwargs: Additional data (e.g., high, low for Donchian/Supertrend).

        Returns:
            Tuple of (entries, exits) as boolean pd.Series.
        """

    @abstractmethod
    def get_parameter_grid(self, param_config: Optional[Dict] = None) -> List[Dict]:
        """Return the full parameter grid for optimization.

        Args:
            param_config: Optional dict from indicators.yaml with 'parameters'
                and 'constraints' keys. Overrides hardcoded defaults when provided.
        """

    @abstractmethod
    def validate_params(self, params: Dict) -> bool:
        """Validate a parameter combination."""

    def set_params(self, params: Dict) -> None:
        """Update parameters and clear cache."""
        self.params = params
        self._cache = {}

    def get_cache(self, key: str):
        """Retrieve a cached value."""
        return self._cache.get(key)

    def set_cache(self, key: str, value) -> None:
        """Store a value in cache."""
        self._cache[key] = value
