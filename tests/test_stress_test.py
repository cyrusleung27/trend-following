"""Tests for pipeline.stress_test module."""

import numpy as np
import pandas as pd

from pipeline.stress_test import run_monte_carlo_single


class TestRunMonteCarloSingle:
    def test_returns_results_list(self):
        """Monte Carlo on synthetic data should return a list of dicts."""
        close = pd.Series(
            np.cumsum(np.random.randn(500)) + 200,
            index=pd.bdate_range("2024-01-01", periods=500),
            name="price",
        )
        high = close * 1.01
        low = close * 0.99

        # Simple no-op entries/exits for testing
        results = run_monte_carlo_single(
            indicator_names=["triple_ema"],
            all_params={"triple_ema": {"params": {"ema1": 10, "ema2": 50, "ema3": 100}}},
            close=close,
            high=high,
            low=low,
            warmup_close=close.iloc[:50],
            warmup_high=high.iloc[:50],
            warmup_low=low.iloc[:50],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            n_simulations=10,
            duration_days=50,
        )
        assert isinstance(results, list)
        if results:
            assert "pnl_pct" in results[0]
            assert "broke_even" in results[0]
