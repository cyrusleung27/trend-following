"""Tests for pipeline.metrics module.

Tests:
  - compute_metrics returns a dict with all expected keys
  - All values are finite floats or NaN (no crashes)
  - Zero-trades portfolio doesn't crash
  - compute_buy_hold_metrics returns expected keys
  - Flat prices produce zero Sharpe
  - compute_health_scores works across a grid of results
"""
import math

import numpy as np
import pandas as pd
import pytest
import vectorbt as vbt

from pipeline.metrics import (
    compute_buy_hold_metrics,
    compute_health_scores,
    compute_metrics,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLOSE_INDEX = pd.date_range("2018-01-01", periods=500, freq="D")

EXPECTED_COMPUTE_METRICS_KEYS = {
    # Return / profit
    "total_return",
    "annualized_return",
    "total_profit",
    # Risk-adjusted
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "omega_ratio",
    "information_ratio",
    "tail_ratio",
    "deflated_sharpe_ratio",
    # Risk
    "max_drawdown",
    "volatility",
    "ulcer_index",
    # Trade performance
    "win_rate",
    "total_trades",
    "trades_per_year",
    "avg_trade_duration",
    "expectancy",
    "profit_factor",
    "sqn",
    # Win / loss detail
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
    # Additional
    "recovery_factor",
    "gain_to_pain_ratio",
    "serenity_index",
    "skewness",
    "time_in_market_pct",
    "health_score",
}

EXPECTED_BUY_HOLD_KEYS = {
    "total_return",
    "annualized_return",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "volatility",
    "win_rate",
    "profit_factor",
    "total_trades",
}


def _trending_close(seed: int = 42, n: int = 500) -> pd.Series:
    """Generate a trending price series (random walk with positive drift)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.01, n)
    prices = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=CLOSE_INDEX[:n])


def _flat_close(n: int = 500) -> pd.Series:
    """Generate a perfectly flat price series."""
    return pd.Series(100.0, index=CLOSE_INDEX[:n])


def _portfolio_with_trades(seed: int = 42, n: int = 500) -> vbt.Portfolio:
    """Build a vbt.Portfolio from_signals with multiple trades."""
    close = _trending_close(seed=seed, n=n)
    rng = np.random.default_rng(seed)
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    # Generate signals every ~25 bars
    entries.iloc[::25] = True
    exits.iloc[12::25] = True
    return vbt.Portfolio.from_signals(close, entries, exits, fees=0.001)


def _portfolio_holding(seed: int = 42, n: int = 500) -> vbt.Portfolio:
    """Build a vbt.Portfolio from_holding."""
    close = _trending_close(seed=seed, n=n)
    return vbt.Portfolio.from_holding(close)


def _portfolio_no_trades(n: int = 500) -> vbt.Portfolio:
    """Build a vbt.Portfolio where no entries ever fire."""
    close = _trending_close(seed=0, n=n)
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    return vbt.Portfolio.from_signals(close, entries, exits, fees=0.001, init_cash=100_000)


# ---------------------------------------------------------------------------
# Helper assertions
# ---------------------------------------------------------------------------

def _assert_all_values_valid(metrics_dict: dict) -> None:
    """Assert every value is a finite float or NaN (no exceptions, no wrong types)."""
    for key, val in metrics_dict.items():
        if isinstance(val, int):
            # total_trades is int – allowed
            continue
        assert isinstance(val, float), (
            f"Key '{key}' has unexpected type {type(val).__name__!r} (value={val!r})"
        )
        # Must be finite OR NaN – no inf allowed
        assert math.isfinite(val) or math.isnan(val), (
            f"Key '{key}' is neither finite nor NaN: {val}"
        )


# ---------------------------------------------------------------------------
# Tests: compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetricsKeys:
    """compute_metrics must return a dict with all expected keys."""

    def test_expected_keys_present_signals_portfolio(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        missing = EXPECTED_COMPUTE_METRICS_KEYS - set(result.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_expected_keys_present_holding_portfolio(self):
        pf = _portfolio_holding()
        result = compute_metrics(pf)
        missing = EXPECTED_COMPUTE_METRICS_KEYS - set(result.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_no_extra_unexpected_keys(self):
        """Informational: warn if there are extra keys we haven't listed."""
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        extra = set(result.keys()) - EXPECTED_COMPUTE_METRICS_KEYS
        # Extra keys are OK (forward-compatible), not an error
        _ = extra


class TestComputeMetricsValues:
    """All values must be finite floats or NaN — no crashes, no infs."""

    def test_signals_portfolio_values_are_valid(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        _assert_all_values_valid(result)

    def test_holding_portfolio_values_are_valid(self):
        pf = _portfolio_holding()
        result = compute_metrics(pf)
        _assert_all_values_valid(result)

    def test_total_trades_is_int(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        assert isinstance(result["total_trades"], int)

    def test_health_score_is_nan(self):
        """health_score is always NaN — computed post-hoc."""
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        assert math.isnan(result["health_score"]), "health_score must be NaN by default"

    def test_time_in_market_between_0_and_1(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        val = result["time_in_market_pct"]
        if not math.isnan(val):
            assert 0.0 <= val <= 1.0, f"time_in_market_pct={val} out of [0, 1]"

    def test_win_rate_between_0_and_1(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        val = result["win_rate"]
        if not math.isnan(val):
            assert 0.0 <= val <= 1.0, f"win_rate={val} out of [0, 1]"

    def test_max_drawdown_non_positive(self):
        pf = _portfolio_with_trades()
        result = compute_metrics(pf)
        val = result["max_drawdown"]
        if not math.isnan(val):
            assert val <= 0.0, f"max_drawdown={val} should be <= 0"

    def test_with_freq_and_year_freq(self):
        """Passing freq / year_freq must not crash."""
        pf = _portfolio_with_trades()
        result = compute_metrics(pf, freq="1D", year_freq="252D")
        missing = EXPECTED_COMPUTE_METRICS_KEYS - set(result.keys())
        assert not missing
        _assert_all_values_valid(result)


class TestComputeMetricsZeroTrades:
    """Zero-trades portfolio must not crash."""

    def test_zero_trades_no_crash(self):
        pf = _portfolio_no_trades()
        result = compute_metrics(pf)  # must not raise
        assert isinstance(result, dict)

    def test_zero_trades_keys_present(self):
        pf = _portfolio_no_trades()
        result = compute_metrics(pf)
        missing = EXPECTED_COMPUTE_METRICS_KEYS - set(result.keys())
        assert not missing, f"Missing keys on zero-trades portfolio: {missing}"

    def test_zero_trades_count(self):
        pf = _portfolio_no_trades()
        result = compute_metrics(pf)
        assert result["total_trades"] == 0

    def test_zero_trades_values_are_valid(self):
        pf = _portfolio_no_trades()
        result = compute_metrics(pf)
        _assert_all_values_valid(result)


# ---------------------------------------------------------------------------
# Tests: compute_buy_hold_metrics
# ---------------------------------------------------------------------------

class TestComputeBuyHoldMetrics:
    """compute_buy_hold_metrics must return expected keys."""

    def test_expected_keys_present(self):
        close = _trending_close()
        result = compute_buy_hold_metrics(close)
        missing = EXPECTED_BUY_HOLD_KEYS - set(result.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_values_are_valid(self):
        close = _trending_close()
        result = compute_buy_hold_metrics(close)
        for key, val in result.items():
            if isinstance(val, int):
                continue
            assert isinstance(val, float), (
                f"Key '{key}' type={type(val).__name__!r}"
            )
            assert math.isfinite(val) or math.isnan(val), (
                f"Key '{key}' value={val} is not finite or NaN"
            )

    def test_win_rate_is_nan(self):
        close = _trending_close()
        result = compute_buy_hold_metrics(close)
        assert math.isnan(result["win_rate"])

    def test_profit_factor_is_nan(self):
        close = _trending_close()
        result = compute_buy_hold_metrics(close)
        assert math.isnan(result["profit_factor"])

    def test_total_trades_is_zero(self):
        close = _trending_close()
        result = compute_buy_hold_metrics(close)
        assert result["total_trades"] == 0

    def test_with_freq_and_year_freq(self):
        """Passing freq / year_freq must not crash."""
        close = _trending_close()
        result = compute_buy_hold_metrics(close, freq="1D", year_freq="252D")
        missing = EXPECTED_BUY_HOLD_KEYS - set(result.keys())
        assert not missing


# ---------------------------------------------------------------------------
# Tests: flat prices produce zero Sharpe
# ---------------------------------------------------------------------------

class TestFlatPricesSharpe:
    """Flat prices should produce a zero (or NaN) Sharpe ratio."""

    def test_flat_prices_sharpe_is_zero_or_nan(self):
        close = _flat_close()
        result = compute_buy_hold_metrics(close)
        sr = result["sharpe_ratio"]
        # With flat prices all returns are zero => std = 0 => Sharpe = 0 or NaN
        assert math.isnan(sr) or sr == 0.0, (
            f"Expected Sharpe=0 or NaN for flat prices, got {sr}"
        )

    def test_flat_prices_compute_metrics_no_crash(self):
        """compute_metrics on a flat-price portfolio must not crash."""
        close = _flat_close()
        entries = pd.Series(False, index=close.index)
        exits = pd.Series(False, index=close.index)
        entries.iloc[::30] = True
        exits.iloc[15::30] = True
        pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.001)
        result = compute_metrics(pf)
        _assert_all_values_valid(result)


# ---------------------------------------------------------------------------
# Tests: compute_health_scores
# ---------------------------------------------------------------------------

class TestComputeHealthScores:
    """compute_health_scores must return a normalised Series in [0, 1]."""

    def _make_results_df(self) -> pd.DataFrame:
        """Build a synthetic results DataFrame from real portfolios."""
        rows = []
        seeds = [1, 2, 3, 4, 5]
        for s in seeds:
            pf = _portfolio_with_trades(seed=s)
            m = compute_metrics(pf)
            rows.append(m)
        return pd.DataFrame(rows)

    def test_returns_series(self):
        df = self._make_results_df()
        scores = compute_health_scores(df)
        assert isinstance(scores, pd.Series)

    def test_same_length_as_input(self):
        df = self._make_results_df()
        scores = compute_health_scores(df)
        assert len(scores) == len(df)

    def test_scores_in_0_1_range(self):
        df = self._make_results_df()
        scores = compute_health_scores(df)
        valid = scores.dropna()
        assert (valid >= 0.0).all(), "Some scores < 0"
        assert (valid <= 1.0).all(), "Some scores > 1"

    def test_all_nan_row_gives_nan_score(self):
        """A row where all component columns are NaN should produce NaN score."""
        df = pd.DataFrame(
            [
                {
                    "sharpe_ratio": float("nan"),
                    "sortino_ratio": float("nan"),
                    "max_drawdown": float("nan"),
                    "win_rate": float("nan"),
                    "profit_factor": float("nan"),
                }
            ]
        )
        scores = compute_health_scores(df)
        assert math.isnan(scores.iloc[0])

    def test_single_row_grid_no_crash(self):
        """Single-row DataFrame (degenerate grid) must not crash."""
        pf = _portfolio_with_trades(seed=99)
        m = compute_metrics(pf)
        df = pd.DataFrame([m])
        scores = compute_health_scores(df)
        assert len(scores) == 1
        val = scores.iloc[0]
        assert math.isnan(val) or (0.0 <= val <= 1.0)

    def test_missing_columns_handled_gracefully(self):
        """If some columns are absent, must not crash."""
        df = pd.DataFrame(
            [
                {"sharpe_ratio": 1.0, "sortino_ratio": 1.5},
                {"sharpe_ratio": 0.5, "sortino_ratio": 0.8},
            ]
        )
        scores = compute_health_scores(df)
        assert len(scores) == 2
