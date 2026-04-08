"""Tests for pipeline/grid_search.py

Tests:
  - backtest_single_indicator returns a DataFrame with metric columns
  - run_grid_search creates output parquet files
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.grid_search import backtest_single_indicator, run_grid_search
from pipeline.metrics import compute_metrics  # noqa: F401 — ensure metrics importable


# ---------------------------------------------------------------------------
# Fixtures: synthetic price data
# ---------------------------------------------------------------------------

CLOSE_INDEX = pd.date_range("2018-01-01", periods=800, freq="D")


def _make_trending_close(n: int = 800, seed: int = 42) -> pd.Series:
    """Random walk with positive drift."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.01, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=CLOSE_INDEX[:n])


def _make_ohlc(close: pd.Series, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate plausible high/low from close."""
    rng = np.random.default_rng(seed)
    noise = np.abs(rng.normal(0.005, 0.003, len(close))) * close.values
    high = pd.Series(close.values + noise, index=close.index)
    low = pd.Series(close.values - noise, index=close.index)
    return high, low


@pytest.fixture(scope="module")
def synthetic_data():
    """Build a consistent synthetic dataset for grid-search tests."""
    n_warmup = 200
    n_train = 600

    full_close = _make_trending_close(n=n_warmup + n_train)
    full_high, full_low = _make_ohlc(full_close)

    warmup_close = full_close.iloc[:n_warmup]
    warmup_high = full_high.iloc[:n_warmup]
    warmup_low = full_low.iloc[:n_warmup]

    train_close = full_close.iloc[n_warmup:]
    train_high = full_high.iloc[n_warmup:]
    train_low = full_low.iloc[n_warmup:]

    return {
        "train_close": train_close,
        "warmup_close": warmup_close,
        "train_high": train_high,
        "train_low": train_low,
        "warmup_high": warmup_high,
        "warmup_low": warmup_low,
        "freq": "1D",
        "year_freq": "252D",
    }


# ---------------------------------------------------------------------------
# A tiny param grid for triple_ema so tests run fast
# ---------------------------------------------------------------------------

TINY_TRIPLE_EMA_GRID = [
    {"ema1": 5, "ema2": 20, "ema3": 50},
    {"ema1": 8, "ema2": 21, "ema3": 55},
    {"ema1": 10, "ema2": 30, "ema3": 60},
]

EXPECTED_METRIC_KEYS = {
    "total_return",
    "annualized_return",
    "total_profit",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "omega_ratio",
    "information_ratio",
    "tail_ratio",
    "deflated_sharpe_ratio",
    "max_drawdown",
    "volatility",
    "ulcer_index",
    "win_rate",
    "total_trades",
    "trades_per_year",
    "avg_trade_duration",
    "expectancy",
    "profit_factor",
    "sqn",
    "payoff_ratio",
    "largest_win",
    "largest_loss",
    "avg_win_amount",
    "avg_loss_amount",
    "winning_streak",
    "losing_streak",
    "win_loss_ratio",
    "avg_win_duration",
    "avg_loss_duration",
    "duration_ratio",
    "max_consec_losses",
    "recovery_factor",
    "gain_to_pain_ratio",
    "serenity_index",
    "skewness",
    "time_in_market_pct",
    "health_score",
}


# ---------------------------------------------------------------------------
# Tests: backtest_single_indicator
# ---------------------------------------------------------------------------


class TestBacktestSingleIndicator:
    """backtest_single_indicator must return a DataFrame with metric columns."""

    def test_returns_dataframe(self, synthetic_data):
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,  # accept all to have rows to inspect
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        assert isinstance(df, pd.DataFrame), f"Expected DataFrame, got {type(df)}"

    def test_contains_metric_columns(self, synthetic_data):
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        assert not df.empty, "DataFrame should not be empty for the given grid"
        missing = EXPECTED_METRIC_KEYS - set(df.columns)
        assert not missing, f"Missing metric columns: {missing}"

    def test_contains_param_columns(self, synthetic_data):
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        assert not df.empty
        for col in ("ema1", "ema2", "ema3"):
            assert col in df.columns, f"Parameter column '{col}' missing from results"

    def test_row_count_matches_passing_combos(self, synthetic_data):
        """Number of rows <= number of param combos (filtered by min_trades_per_year)."""
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        assert len(df) <= len(TINY_TRIPLE_EMA_GRID)

    def test_min_trades_filter_reduces_rows(self, synthetic_data):
        """Setting a very high min_trades_per_year should reduce (or zero) the rows."""
        df_all = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        df_filtered = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=9999,  # effectively no combos should pass
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        assert len(df_filtered) <= len(df_all), (
            "Strict filter should not produce more rows than no filter"
        )

    def test_health_score_in_0_1_or_nan(self, synthetic_data):
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=TINY_TRIPLE_EMA_GRID,
        )
        if df.empty:
            return
        valid_scores = df["health_score"].dropna()
        if len(valid_scores) > 0:
            assert (valid_scores >= 0.0).all(), "health_score < 0 found"
            assert (valid_scores <= 1.0).all(), "health_score > 1 found"

    def test_unknown_indicator_raises(self, synthetic_data):
        with pytest.raises(KeyError, match="Unknown indicator"):
            backtest_single_indicator(
                indicator_name="this_indicator_does_not_exist",
                indicator_config=None,
                train_close=synthetic_data["train_close"],
                warmup_close=synthetic_data["warmup_close"],
                train_high=synthetic_data["train_high"],
                train_low=synthetic_data["train_low"],
                warmup_high=synthetic_data["warmup_high"],
                warmup_low=synthetic_data["warmup_low"],
                freq=synthetic_data["freq"],
                year_freq=synthetic_data["year_freq"],
                init_cash=100_000,
                fees=0.0005,
                slippage=0.0005,
                min_trades_per_year=0,
                param_grid=[{"foo": 1}],
            )

    def test_empty_param_grid_returns_empty_df(self, synthetic_data):
        df = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config=None,
            train_close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            train_high=synthetic_data["train_high"],
            train_low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq=synthetic_data["freq"],
            year_freq=synthetic_data["year_freq"],
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=0,
            param_grid=[],
        )
        assert isinstance(df, pd.DataFrame)
        assert df.empty


# ---------------------------------------------------------------------------
# Tests: run_grid_search
# ---------------------------------------------------------------------------


class TestRunGridSearch:
    """run_grid_search must create parquet output files and return a dict."""

    def _backtest_config(self):
        return {
            "init_cash": 100_000,
            "fees": 0.0005,
            "slippage": 0.0005,
            "min_trades_per_year": 0,
        }

    def _indicator_configs(self):
        """Minimal indicator configs for the test (no parameter overrides)."""
        return {
            "triple_ema": {},
        }

    def test_creates_parquet_file(self, synthetic_data):
        """run_grid_search should save a parquet file for each indicator."""
        with tempfile.TemporaryDirectory() as tmpdir:
            results = run_grid_search(
                backtest_config=self._backtest_config(),
                indicator_configs=self._indicator_configs(),
                data=synthetic_data,
                output_dir=tmpdir,
                force=True,
            )
            parquet_file = Path(tmpdir) / "triple_ema.parquet"
            # Only check for file if the DataFrame was non-empty
            if not results.get("triple_ema", pd.DataFrame()).empty:
                assert parquet_file.exists(), f"Expected parquet at {parquet_file}"

    def test_returns_dict_of_dataframes(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            results = run_grid_search(
                backtest_config=self._backtest_config(),
                indicator_configs=self._indicator_configs(),
                data=synthetic_data,
                output_dir=tmpdir,
                force=True,
            )
            assert isinstance(results, dict)
            assert "triple_ema" in results
            assert isinstance(results["triple_ema"], pd.DataFrame)

    def test_cache_is_used_when_not_forced(self, synthetic_data):
        """When force=False and file exists, re-run should load from cache."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # First run (populates cache)
            results1 = run_grid_search(
                backtest_config=self._backtest_config(),
                indicator_configs=self._indicator_configs(),
                data=synthetic_data,
                output_dir=tmpdir,
                force=True,
            )
            parquet_file = Path(tmpdir) / "triple_ema.parquet"

            if not results1.get("triple_ema", pd.DataFrame()).empty:
                assert parquet_file.exists()

                # Second run (should use cache)
                results2 = run_grid_search(
                    backtest_config=self._backtest_config(),
                    indicator_configs=self._indicator_configs(),
                    data=synthetic_data,
                    output_dir=tmpdir,
                    force=False,
                )
                assert isinstance(results2["triple_ema"], pd.DataFrame)
                assert len(results2["triple_ema"]) == len(results1["triple_ema"])

    def test_output_dir_is_created(self, synthetic_data):
        """run_grid_search must create the output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "output"
            assert not new_dir.exists()
            run_grid_search(
                backtest_config=self._backtest_config(),
                indicator_configs=self._indicator_configs(),
                data=synthetic_data,
                output_dir=str(new_dir),
                force=True,
            )
            assert new_dir.exists(), f"Output dir {new_dir} was not created"

    def test_multiple_indicators(self, synthetic_data):
        """run_grid_search handles multiple indicators and returns all keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ind_configs = {
                "triple_ema": {},
                "donchian": {},
            }
            results = run_grid_search(
                backtest_config=self._backtest_config(),
                indicator_configs=ind_configs,
                data=synthetic_data,
                output_dir=tmpdir,
                force=True,
            )
            assert "triple_ema" in results
            assert "donchian" in results
