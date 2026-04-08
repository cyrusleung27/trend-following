"""Tests for pipeline/ensemble.py

Tests:
  1. combine_signals — OR logic with 2 and 3 series
  2. generate_ensemble_combos — correct count of singles/pairs/triples,
     donchian+supertrend excluded
  3. _backtest_combo — returns dict with metrics (synthetic data + triple_ema)
"""

from __future__ import annotations

import json
import math
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.ensemble import (
    _backtest_combo,
    combine_signals,
    generate_ensemble_combos,
    run_ensemble,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic price data
# ---------------------------------------------------------------------------

def _make_trending_close(n: int = 600, seed: int = 42) -> pd.Series:
    """Random walk with positive drift."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.01, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    index = pd.date_range("2018-01-01", periods=n, freq="D")
    return pd.Series(prices, index=index)


def _make_ohlc(close: pd.Series, seed: int = 42) -> tuple[pd.Series, pd.Series]:
    """Generate plausible high/low from close."""
    rng = np.random.default_rng(seed)
    noise = np.abs(rng.normal(0.005, 0.003, len(close))) * close.values
    high = pd.Series(close.values + noise, index=close.index)
    low = pd.Series(close.values - noise, index=close.index)
    return high, low


@pytest.fixture(scope="module")
def synthetic_data():
    """Build a consistent synthetic dataset for ensemble tests."""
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


# ---------------------------------------------------------------------------
# Tests: combine_signals
# ---------------------------------------------------------------------------


class TestCombineSignals:
    """combine_signals must return OR of all input series."""

    def _make_bool_series(self, values: list[bool], start: str = "2020-01-01") -> pd.Series:
        idx = pd.date_range(start, periods=len(values), freq="D")
        return pd.Series(values, index=idx, dtype=bool)

    def test_single_series_passthrough(self):
        s = self._make_bool_series([True, False, True])
        result = combine_signals([s])
        pd.testing.assert_series_equal(result, s)

    def test_two_series_or_logic(self):
        s1 = self._make_bool_series([True, False, False, True])
        s2 = self._make_bool_series([False, True, False, True])
        result = combine_signals([s1, s2])
        expected = self._make_bool_series([True, True, False, True])
        pd.testing.assert_series_equal(result.astype(bool), expected)

    def test_two_series_all_false(self):
        s1 = self._make_bool_series([False, False, False])
        s2 = self._make_bool_series([False, False, False])
        result = combine_signals([s1, s2])
        assert not result.any(), "OR of all-False series should be all False"

    def test_two_series_one_all_true(self):
        s1 = self._make_bool_series([True, True, True])
        s2 = self._make_bool_series([False, False, False])
        result = combine_signals([s1, s2])
        assert result.all(), "OR with one all-True series should be all True"

    def test_three_series_or_logic(self):
        s1 = self._make_bool_series([True, False, False, False])
        s2 = self._make_bool_series([False, True, False, False])
        s3 = self._make_bool_series([False, False, True, False])
        result = combine_signals([s1, s2, s3])
        expected = self._make_bool_series([True, True, True, False])
        pd.testing.assert_series_equal(result.astype(bool), expected)

    def test_three_series_overlap(self):
        """When all three series are True at the same position, result is True."""
        s1 = self._make_bool_series([True, True, False])
        s2 = self._make_bool_series([False, True, True])
        s3 = self._make_bool_series([True, True, False])
        result = combine_signals([s1, s2, s3])
        assert result.iloc[1] is True or bool(result.iloc[1])

    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            combine_signals([])

    def test_result_is_series(self):
        s1 = self._make_bool_series([True, False])
        s2 = self._make_bool_series([False, True])
        result = combine_signals([s1, s2])
        assert isinstance(result, pd.Series)

    def test_result_preserves_index(self):
        s1 = self._make_bool_series([True, False, True])
        s2 = self._make_bool_series([False, True, False])
        result = combine_signals([s1, s2])
        pd.testing.assert_index_equal(result.index, s1.index)


# ---------------------------------------------------------------------------
# Tests: generate_ensemble_combos
# ---------------------------------------------------------------------------


class TestGenerateEnsembleCombos:
    """generate_ensemble_combos must produce correct counts and exclude invalid pairs."""

    def _indicator_names_without_exclusive(self) -> list[str]:
        """A small set of indicator names that avoids donchian+supertrend."""
        return ["triple_ema", "kama", "macd"]

    def _indicator_names_with_exclusive(self) -> list[str]:
        """Include both donchian and supertrend to test exclusion."""
        return ["triple_ema", "donchian", "supertrend"]

    def test_singles_count(self):
        names = self._indicator_names_without_exclusive()
        combos = generate_ensemble_combos(names)
        singles = [c for c in combos if len(c) == 1]
        assert len(singles) == len(names), "Each indicator should appear as a single"

    def test_pairs_count_no_exclusion(self):
        names = self._indicator_names_without_exclusive()
        combos = generate_ensemble_combos(names)
        pairs = [c for c in combos if len(c) == 2]
        # No exclusions → C(3,2) = 3 pairs
        assert len(pairs) == 3

    def test_triples_count_no_exclusion(self):
        names = self._indicator_names_without_exclusive()
        combos = generate_ensemble_combos(names)
        triples = [c for c in combos if len(c) == 3]
        # C(3,3) = 1 triple
        assert len(triples) == 1

    def test_total_count_no_exclusion(self):
        names = self._indicator_names_without_exclusive()
        combos = generate_ensemble_combos(names)
        # 3 singles + 3 pairs + 1 triple = 7
        assert len(combos) == 7

    def test_donchian_supertrend_pair_excluded(self):
        names = self._indicator_names_with_exclusive()
        combos = generate_ensemble_combos(names)
        for combo in combos:
            assert not (
                "donchian" in combo and "supertrend" in combo
            ), f"Combo {combo} contains both donchian and supertrend"

    def test_donchian_supertrend_triple_excluded(self):
        names = ["triple_ema", "donchian", "supertrend"]
        combos = generate_ensemble_combos(names)
        triples = [c for c in combos if len(c) == 3]
        assert len(triples) == 0, "No triples should exist when all contain donchian+supertrend"

    def test_pairs_count_with_exclusion(self):
        names = self._indicator_names_with_exclusive()
        combos = generate_ensemble_combos(names)
        pairs = [c for c in combos if len(c) == 2]
        # C(3,2) = 3, but donchian+supertrend excluded → 2 pairs
        assert len(pairs) == 2

    def test_singles_count_with_exclusion(self):
        names = self._indicator_names_with_exclusive()
        combos = generate_ensemble_combos(names)
        singles = [c for c in combos if len(c) == 1]
        # Singles are never excluded
        assert len(singles) == 3

    def test_all_combos_are_tuples(self):
        names = self._indicator_names_without_exclusive()
        combos = generate_ensemble_combos(names)
        for combo in combos:
            assert isinstance(combo, tuple), f"Expected tuple, got {type(combo)}"

    def test_single_indicator(self):
        combos = generate_ensemble_combos(["triple_ema"])
        assert len(combos) == 1
        assert combos[0] == ("triple_ema",)

    def test_empty_list(self):
        combos = generate_ensemble_combos([])
        assert combos == []

    def test_larger_set_correct_singles(self):
        names = ["triple_ema", "kama", "donchian", "supertrend", "macd"]
        combos = generate_ensemble_combos(names)
        singles = [c for c in combos if len(c) == 1]
        assert len(singles) == 5

    def test_larger_set_donchian_supertrend_excluded(self):
        names = ["triple_ema", "kama", "donchian", "supertrend", "macd"]
        combos = generate_ensemble_combos(names)
        for combo in combos:
            assert not (
                "donchian" in combo and "supertrend" in combo
            ), f"Combo {combo} contains both donchian and supertrend"


# ---------------------------------------------------------------------------
# Tests: _backtest_combo
# ---------------------------------------------------------------------------


class TestBacktestCombo:
    """_backtest_combo must return a dict with expected metric keys."""

    def _backtest_config(self) -> dict:
        return {
            "init_cash": 100_000,
            "fees": 0.0005,
            "slippage": 0.0005,
        }

    def _best_params_triple_ema(self) -> dict:
        return {
            "triple_ema": {
                "indicator": "triple_ema",
                "params": {"ema1": 10, "ema2": 60, "ema3": 140},
                "degrees_of_freedom": "low",
                "is_sharpe": 1.0,
            }
        }

    def test_returns_dict(self, synthetic_data):
        result = _backtest_combo(
            combo=("triple_ema",),
            best_params=self._best_params_triple_ema(),
            close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            high=synthetic_data["train_high"],
            low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
        )
        assert isinstance(result, dict)

    def test_returns_sharpe_ratio_key(self, synthetic_data):
        result = _backtest_combo(
            combo=("triple_ema",),
            best_params=self._best_params_triple_ema(),
            close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            high=synthetic_data["train_high"],
            low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
        )
        assert "sharpe_ratio" in result

    def test_returns_expected_metric_keys(self, synthetic_data):
        result = _backtest_combo(
            combo=("triple_ema",),
            best_params=self._best_params_triple_ema(),
            close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            high=synthetic_data["train_high"],
            low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
        )
        expected_keys = {
            "sharpe_ratio", "sortino_ratio", "calmar_ratio",
            "max_drawdown", "total_return", "win_rate", "total_trades",
        }
        for key in expected_keys:
            assert key in result, f"Expected key '{key}' in result dict"

    def test_sharpe_ratio_is_numeric(self, synthetic_data):
        result = _backtest_combo(
            combo=("triple_ema",),
            best_params=self._best_params_triple_ema(),
            close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            high=synthetic_data["train_high"],
            low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
        )
        assert isinstance(result["sharpe_ratio"], (float, int))

    def test_unknown_indicator_returns_nan_dict(self, synthetic_data):
        """An unknown indicator should return a dict with NaN/fallback values."""
        result = _backtest_combo(
            combo=("nonexistent_indicator_xyz",),
            best_params={},
            close=synthetic_data["train_close"],
            warmup_close=synthetic_data["warmup_close"],
            high=synthetic_data["train_high"],
            low=synthetic_data["train_low"],
            warmup_high=synthetic_data["warmup_high"],
            warmup_low=synthetic_data["warmup_low"],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
        )
        assert isinstance(result, dict)
        # Should return NaN for sharpe on failure
        assert math.isnan(result["sharpe_ratio"])


# ---------------------------------------------------------------------------
# Tests: run_ensemble orchestrator
# ---------------------------------------------------------------------------


class TestRunEnsemble:
    """Smoke tests for the run_ensemble orchestrator."""

    def _backtest_config(self) -> dict:
        return {
            "init_cash": 100_000,
            "fees": 0.0005,
            "slippage": 0.0005,
        }

    def _best_params(self) -> dict:
        return {
            "triple_ema": {
                "indicator": "triple_ema",
                "params": {"ema1": 10, "ema2": 60, "ema3": 140},
                "degrees_of_freedom": "low",
                "is_sharpe": 1.0,
            }
        }

    def test_returns_tuple_of_df_and_list(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        assert isinstance(result, tuple)
        assert len(result) == 2
        df, top10 = result
        assert isinstance(df, pd.DataFrame)
        assert isinstance(top10, list)

    def test_dataframe_has_expected_columns(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            df, _ = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        for col in ("combo_name", "combo_size", "indicator_names", "params", "degradation_pct"):
            assert col in df.columns, f"Expected column '{col}' in results DataFrame"

    def test_results_parquet_is_saved(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            assert (Path(tmpdir) / "results.parquet").exists()

    def test_top10_json_is_saved(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            assert (Path(tmpdir) / "top10.json").exists()

    def test_top10_json_is_valid(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            with open(Path(tmpdir) / "top10.json", "r") as fh:
                parsed = json.load(fh)
        assert isinstance(parsed, list)

    def test_top10_entries_have_expected_keys(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, top10 = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        for entry in top10:
            for key in ("combo_name", "combo_size", "indicator_names", "params", "is_sharpe", "oos_sharpe", "degradation_pct"):
                assert key in entry, f"Expected key '{key}' in top10 entry"

    def test_cache_loaded_on_second_run(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            df1, top10_1 = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
            df2, top10_2 = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=False,
            )
        assert len(df1) == len(df2)
        assert len(top10_1) == len(top10_2)

    def test_output_dir_is_created(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "ensemble"
            assert not new_dir.exists()
            run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=str(new_dir),
                force=True,
            )
            assert new_dir.exists()

    def test_sorted_by_is_sharpe_descending(self, synthetic_data):
        with tempfile.TemporaryDirectory() as tmpdir:
            df, _ = run_ensemble(
                best_params=self._best_params(),
                data=synthetic_data,
                backtest_config=self._backtest_config(),
                output_dir=tmpdir,
                force=True,
            )
        if "is_sharpe_ratio" in df.columns and len(df) > 1:
            sharpe_vals = df["is_sharpe_ratio"].dropna().values
            assert all(
                sharpe_vals[i] >= sharpe_vals[i + 1]
                for i in range(len(sharpe_vals) - 1)
            ), "Results should be sorted by IS Sharpe descending"
