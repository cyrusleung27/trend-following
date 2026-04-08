"""Tests for pipeline/sensitivity.py

Tests:
  1. classify_sensitivity — LOW/MEDIUM/HIGH boundaries (20, 40)
  2. run_low_dof_sensitivity — returns expected keys, works with mock grid search DataFrame
  3. run_sensitivity orchestrator — basic smoke test with minimal mock data
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.sensitivity import (
    classify_sensitivity,
    run_low_dof_sensitivity,
    run_sensitivity,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic price data
# ---------------------------------------------------------------------------

CLOSE_INDEX = pd.date_range("2018-01-01", periods=600, freq="D")


def _make_trending_close(n: int = 600, seed: int = 42) -> pd.Series:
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
    """Build a consistent synthetic dataset for sensitivity tests."""
    n_warmup = 100
    n_train = 300
    n_val = 200

    full_close = _make_trending_close(n=n_warmup + n_train + n_val)
    full_high, full_low = _make_ohlc(full_close)

    warmup_close = full_close.iloc[:n_warmup]
    warmup_high = full_high.iloc[:n_warmup]
    warmup_low = full_low.iloc[:n_warmup]

    train_close = full_close.iloc[n_warmup : n_warmup + n_train]
    train_high = full_high.iloc[n_warmup : n_warmup + n_train]
    train_low = full_low.iloc[n_warmup : n_warmup + n_train]

    val_close = full_close.iloc[n_warmup + n_train :]
    val_high = full_high.iloc[n_warmup + n_train :]
    val_low = full_low.iloc[n_warmup + n_train :]

    return {
        "train_close": train_close,
        "val_close": val_close,
        "warmup_close": warmup_close,
        "train_high": train_high,
        "train_low": train_low,
        "val_high": val_high,
        "val_low": val_low,
        "warmup_high": warmup_high,
        "warmup_low": warmup_low,
        "freq": "1D",
        "year_freq": "252D",
    }


def _make_mock_grid_results(param_names: list[str], n_rows: int = 10, seed: int = 0) -> pd.DataFrame:
    """Create a minimal mock grid-search DataFrame for testing.

    Each param column gets integer values; sharpe_ratio is randomly generated.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        row = {p: int(5 + i * 2) for p in param_names}
        row["sharpe_ratio"] = float(rng.uniform(0.5, 2.5))
        row["sortino_ratio"] = float(rng.uniform(0.5, 2.5))
        row["max_drawdown"] = float(rng.uniform(-0.3, -0.05))
        row["win_rate"] = float(rng.uniform(0.4, 0.7))
        row["profit_factor"] = float(rng.uniform(1.0, 2.5))
        row["total_trades"] = int(rng.integers(10, 50))
        row["trades_per_year"] = float(rng.uniform(2, 20))
        row["health_score"] = float(rng.uniform(0.3, 0.8))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests: classify_sensitivity
# ---------------------------------------------------------------------------


class TestClassifySensitivity:
    """classify_sensitivity must return correct labels at boundary values."""

    def test_low_at_zero(self):
        assert classify_sensitivity(0.0) == "LOW"

    def test_low_at_boundary(self):
        assert classify_sensitivity(20.0) == "LOW"

    def test_medium_just_above_low_boundary(self):
        assert classify_sensitivity(20.1) == "MEDIUM"

    def test_medium_at_boundary(self):
        assert classify_sensitivity(40.0) == "MEDIUM"

    def test_high_just_above_medium_boundary(self):
        assert classify_sensitivity(40.1) == "HIGH"

    def test_high_large_delta(self):
        assert classify_sensitivity(100.0) == "HIGH"

    def test_low_typical_value(self):
        assert classify_sensitivity(10.0) == "LOW"

    def test_medium_typical_value(self):
        assert classify_sensitivity(30.0) == "MEDIUM"

    def test_high_typical_value(self):
        assert classify_sensitivity(60.0) == "HIGH"


# ---------------------------------------------------------------------------
# Tests: run_low_dof_sensitivity
# ---------------------------------------------------------------------------


class TestRunLowDofSensitivity:
    """run_low_dof_sensitivity must return expected keys and structure."""

    def _make_grid_with_variations(self) -> pd.DataFrame:
        """Build a grid that has varied values for 'period' param, enabling lookups."""
        rows = []
        base_sharpe = 1.5
        for period in range(10, 40):  # 30 unique periods
            delta = (period - 20) * 0.05  # some variation
            rows.append({
                "period": period,
                "sharpe_ratio": base_sharpe + delta,
                "sortino_ratio": 1.2,
                "max_drawdown": -0.15,
                "win_rate": 0.55,
                "profit_factor": 1.4,
                "total_trades": 20,
                "trades_per_year": 8.0,
                "health_score": 0.6,
            })
        return pd.DataFrame(rows)

    def test_returns_expected_keys(self):
        """run_low_dof_sensitivity must return all required top-level keys."""
        grid = _make_mock_grid_results(["ema1", "ema2"], n_rows=5)
        result = run_low_dof_sensitivity("triple_ema", grid, ["ema1", "ema2"])

        assert "best_params" in result
        assert "base_sharpe" in result
        assert "sensitivity_per_param" in result
        assert "has_high_sensitivity_warning" in result

    def test_best_params_is_dict(self):
        grid = _make_mock_grid_results(["ema1", "ema2"], n_rows=5)
        result = run_low_dof_sensitivity("triple_ema", grid, ["ema1", "ema2"])
        assert isinstance(result["best_params"], dict)

    def test_base_sharpe_is_finite(self):
        grid = _make_mock_grid_results(["ema1", "ema2"], n_rows=5)
        result = run_low_dof_sensitivity("triple_ema", grid, ["ema1", "ema2"])
        assert math.isfinite(result["base_sharpe"]), "base_sharpe should be a finite float"

    def test_base_sharpe_is_maximum_in_grid(self):
        grid = _make_mock_grid_results(["ema1"], n_rows=8)
        result = run_low_dof_sensitivity("dummy", grid, ["ema1"])
        # Best sharpe should equal the max in the grid
        assert abs(result["base_sharpe"] - grid["sharpe_ratio"].max()) < 1e-9

    def test_sensitivity_per_param_has_param_keys(self):
        grid = _make_mock_grid_results(["period"], n_rows=6)
        result = run_low_dof_sensitivity("test", grid, ["period"])
        assert "period" in result["sensitivity_per_param"]

    def test_sensitivity_entry_has_expected_sub_keys(self):
        grid = self._make_grid_with_variations()
        result = run_low_dof_sensitivity("test", grid, ["period"])
        assert "period" in result["sensitivity_per_param"]
        entry = result["sensitivity_per_param"]["period"]
        assert "classification" in entry
        assert "max_delta_pct" in entry
        assert "variations" in entry

    def test_classification_is_valid_label(self):
        grid = self._make_grid_with_variations()
        result = run_low_dof_sensitivity("test", grid, ["period"])
        for p, entry in result["sensitivity_per_param"].items():
            assert entry["classification"] in {"LOW", "MEDIUM", "HIGH"}, (
                f"Unknown classification '{entry['classification']}' for param '{p}'"
            )

    def test_has_high_sensitivity_warning_is_bool(self):
        grid = _make_mock_grid_results(["period"], n_rows=6)
        result = run_low_dof_sensitivity("test", grid, ["period"])
        assert isinstance(result["has_high_sensitivity_warning"], bool)

    def test_empty_grid_returns_safe_defaults(self):
        result = run_low_dof_sensitivity("test", pd.DataFrame(), ["period"])
        assert result["best_params"] == {}
        assert result["sensitivity_per_param"] == {}
        assert result["has_high_sensitivity_warning"] is False

    def test_max_delta_is_non_negative(self):
        grid = self._make_grid_with_variations()
        result = run_low_dof_sensitivity("test", grid, ["period"])
        for p, entry in result["sensitivity_per_param"].items():
            assert entry["max_delta_pct"] >= 0, f"max_delta_pct < 0 for param '{p}'"

    def test_high_sensitivity_warning_set_when_high_param(self):
        """Build a grid where period has >40% Sharpe delta → warning should be True."""
        rows = []
        base_sharpe = 1.0
        # Sharpe varies from very negative to very positive → HIGH sensitivity
        for period in range(5, 40):
            delta_factor = (period - 20) * 0.1  # ±1.5 out of 1.0 base → >100% delta
            rows.append({
                "period": period,
                "sharpe_ratio": max(base_sharpe + delta_factor, 0.01),
                "sortino_ratio": 1.0,
                "max_drawdown": -0.1,
                "win_rate": 0.5,
                "profit_factor": 1.2,
                "total_trades": 15,
                "trades_per_year": 5.0,
                "health_score": 0.5,
            })
        grid = pd.DataFrame(rows)
        result = run_low_dof_sensitivity("test", grid, ["period"])
        # With such a wide spread the warning should fire
        assert result["has_high_sensitivity_warning"] is True


# ---------------------------------------------------------------------------
# Tests: run_sensitivity orchestrator (smoke test)
# ---------------------------------------------------------------------------


class TestRunSensitivity:
    """Smoke test for the run_sensitivity orchestrator with minimal mock data."""

    def _backtest_config(self):
        return {
            "init_cash": 100_000,
            "fees": 0.0005,
            "slippage": 0.0005,
        }

    def _make_small_grid(self, param_names: list[str], n_rows: int = 5) -> pd.DataFrame:
        """Make a tiny grid DataFrame."""
        return _make_mock_grid_results(param_names, n_rows=n_rows, seed=1)

    def test_returns_dict(self, synthetic_data):
        """run_sensitivity must return a dict."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        assert isinstance(result, dict)

    def test_indicator_key_in_output(self, synthetic_data):
        """run_sensitivity output must contain indicator keys for processed indicators."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        assert "triple_ema" in result

    def test_output_has_expected_keys_low_dof(self, synthetic_data):
        """Low-DoF result must contain required keys."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        res = result.get("triple_ema", {})
        for key in ("indicator", "params", "degrees_of_freedom", "is_sharpe", "selection_method"):
            assert key in res, f"Key '{key}' missing from low-DoF result"

    def test_json_cache_is_created(self, synthetic_data):
        """run_sensitivity must write a JSON cache file for each indicator."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            cache_file = Path(tmpdir) / "triple_ema_best.json"
            assert cache_file.exists(), f"Expected JSON cache at {cache_file}"

    def test_json_cache_is_valid_json(self, synthetic_data):
        """The written JSON cache must be parseable."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            cache_file = Path(tmpdir) / "triple_ema_best.json"
            with open(cache_file, "r") as fh:
                parsed = json.load(fh)
            assert isinstance(parsed, dict)

    def test_cache_is_loaded_on_second_run(self, synthetic_data):
        """When force=False and cache exists, the cached result must be returned."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            # First run
            result1 = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            # Second run (should use cache)
            result2 = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=False,
            )
        # Both runs should return the same indicator result
        assert result1.get("triple_ema", {}).get("is_sharpe") == result2.get("triple_ema", {}).get("is_sharpe")

    def test_empty_grid_skipped(self, synthetic_data):
        """Indicators with empty grid results must be skipped (not in output)."""
        grid_results = {
            "triple_ema": pd.DataFrame(),  # Empty grid
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        assert "triple_ema" not in result, "Empty grid indicator should not appear in output"

    def test_output_dir_is_created(self, synthetic_data):
        """run_sensitivity must create the output directory if it does not exist."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "sensitivity"
            assert not new_dir.exists()
            run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=str(new_dir),
                force=True,
            )
            assert new_dir.exists(), f"Output directory {new_dir} was not created"

    def test_degrees_of_freedom_in_output(self, synthetic_data):
        """The result dict must reflect the correct degrees_of_freedom label."""
        grid_results = {
            "triple_ema": self._make_small_grid(["ema1", "ema2", "ema3"], n_rows=3),
        }
        indicator_configs = {
            "triple_ema": {"degrees_of_freedom": "low"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_sensitivity(
                grid_search_results=grid_results,
                indicator_configs=indicator_configs,
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        assert result["triple_ema"]["degrees_of_freedom"] == "low"
