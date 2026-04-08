"""Tests for pipeline/data_loader.py"""

from __future__ import annotations

import pandas as pd
import pytest

from pipeline.data_loader import (
    download_regime_data,
    load_config,
    load_indicator_config,
    prepare_data,
)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------


def test_load_config_has_required_keys():
    """load_config returns a dict with ticker, train_ratio, regimes, monte_carlo."""
    cfg = load_config("config/backtest.yaml")
    assert isinstance(cfg, dict)
    assert "ticker" in cfg, "config missing 'ticker'"
    assert "train_ratio" in cfg, "config missing 'train_ratio'"
    assert "regimes" in cfg, "config missing 'regimes'"
    assert "monte_carlo" in cfg, "config missing 'monte_carlo'"


def test_load_config_ticker_is_string():
    cfg = load_config("config/backtest.yaml")
    assert isinstance(cfg["ticker"], str)
    assert len(cfg["ticker"]) > 0


def test_load_config_train_ratio_in_range():
    cfg = load_config("config/backtest.yaml")
    ratio = cfg["train_ratio"]
    assert 0.0 < ratio < 1.0, f"train_ratio={ratio} out of (0, 1)"


def test_load_config_regimes_is_dict():
    cfg = load_config("config/backtest.yaml")
    assert isinstance(cfg["regimes"], dict)
    assert len(cfg["regimes"]) > 0


def test_load_config_monte_carlo_has_keys():
    cfg = load_config("config/backtest.yaml")
    mc = cfg["monte_carlo"]
    assert "n_simulations" in mc
    assert "duration_days" in mc


# ---------------------------------------------------------------------------
# load_indicator_config
# ---------------------------------------------------------------------------


def test_load_indicator_config_returns_11_indicators():
    """indicators.yaml has exactly 11 indicators."""
    ind = load_indicator_config("config/indicators.yaml")
    assert isinstance(ind, dict)
    assert len(ind) == 11, f"Expected 11 indicators, got {len(ind)}: {list(ind.keys())}"


def test_load_indicator_config_all_have_degrees_of_freedom():
    """Every indicator has a degrees_of_freedom field."""
    ind = load_indicator_config("config/indicators.yaml")
    for name, cfg in ind.items():
        assert "degrees_of_freedom" in cfg, (
            f"Indicator '{name}' missing 'degrees_of_freedom'"
        )


def test_load_indicator_config_all_have_parameters():
    """Every indicator has a non-empty parameters dict."""
    ind = load_indicator_config("config/indicators.yaml")
    for name, cfg in ind.items():
        assert "parameters" in cfg, f"Indicator '{name}' missing 'parameters'"
        assert isinstance(cfg["parameters"], dict)
        assert len(cfg["parameters"]) > 0, f"Indicator '{name}' has empty parameters"


def test_load_indicator_config_expected_names():
    """Expected indicator names are present."""
    ind = load_indicator_config("config/indicators.yaml")
    expected = {
        "triple_ema", "kama", "donchian", "supertrend", "macd",
        "aroon", "bbands", "trix", "alma", "rsi_ma", "stc",
    }
    assert expected == set(ind.keys()), (
        f"Indicator mismatch.\nExpected: {sorted(expected)}\nGot: {sorted(ind.keys())}"
    )


# ---------------------------------------------------------------------------
# prepare_data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spy_data():
    """Download SPY data once for all prepare_data tests."""
    cfg = {
        "ticker": "SPY",
        "start_date": "2023-01-01",
        "train_ratio": 0.6,
    }
    return prepare_data(cfg, warmup_bars=300)


REQUIRED_KEYS = {
    "full_close", "full_high", "full_low",
    "train_close", "val_close",
    "train_high", "train_low",
    "val_high", "val_low",
    "warmup_close", "warmup_high", "warmup_low",
    "freq", "year_freq", "trading_days_per_year", "split_idx",
}


def test_prepare_data_has_all_keys(spy_data):
    assert REQUIRED_KEYS.issubset(set(spy_data.keys())), (
        f"Missing keys: {REQUIRED_KEYS - set(spy_data.keys())}"
    )


def test_prepare_data_series_are_pandas_series(spy_data):
    for key in ["full_close", "train_close", "val_close", "warmup_close"]:
        assert isinstance(spy_data[key], pd.Series), f"{key} is not a pd.Series"


def test_prepare_data_train_val_split_ratio(spy_data):
    """Train/val split is approximately correct (within 1 bar)."""
    n = len(spy_data["full_close"])
    expected_split = int(n * 0.6)
    actual_split = spy_data["split_idx"]
    assert abs(actual_split - expected_split) <= 1, (
        f"split_idx={actual_split} far from expected {expected_split}"
    )


def test_prepare_data_train_val_sizes(spy_data):
    """train + val == full."""
    n_full = len(spy_data["full_close"])
    n_train = len(spy_data["train_close"])
    n_val = len(spy_data["val_close"])
    assert n_train + n_val == n_full, (
        f"train({n_train}) + val({n_val}) != full({n_full})"
    )


def test_prepare_data_full_starts_at_or_after_start_date(spy_data):
    """full_close must start at or after start_date (warmup data is excluded)."""
    start_date = pd.Timestamp("2023-01-01")
    first_bar = spy_data["full_close"].index[0]
    assert first_bar >= start_date, (
        f"full_close starts at {first_bar}, before start_date {start_date}"
    )


def test_prepare_data_warmup_before_start_date(spy_data):
    """Warmup data must be entirely before start_date."""
    start_date = pd.Timestamp("2023-01-01")
    if len(spy_data["warmup_close"]) > 0:
        last_warmup = spy_data["warmup_close"].index[-1]
        assert last_warmup < start_date, (
            f"warmup_close last bar {last_warmup} is not before start_date {start_date}"
        )


def test_prepare_data_no_nans_in_full_close(spy_data):
    """full_close should contain no NaN values."""
    assert not spy_data["full_close"].isna().any(), "full_close contains NaN values"


def test_prepare_data_has_high_and_low(spy_data):
    """High and low data are present and non-empty (needed for ATR indicators)."""
    for key in ["full_high", "full_low", "train_high", "train_low", "val_high", "val_low"]:
        s = spy_data[key]
        assert isinstance(s, pd.Series), f"{key} is not a pd.Series"
        assert len(s) > 0, f"{key} is empty"
        assert not s.isna().all(), f"{key} is all NaN"


def test_prepare_data_high_gte_low(spy_data):
    """High must always be >= Low."""
    h = spy_data["full_high"]
    l = spy_data["full_low"]
    assert (h >= l).all(), "full_high < full_low on some bars"


def test_prepare_data_freq_and_year_freq(spy_data):
    """freq is '1D' and year_freq is '252D' for SPY (stock market)."""
    assert spy_data["freq"] == "1D"
    assert spy_data["year_freq"] in ("252D", "365D")
    # SPY is a stock — expect 252
    assert spy_data["year_freq"] == "252D", (
        f"SPY should have year_freq='252D', got '{spy_data['year_freq']}'"
    )
    assert spy_data["trading_days_per_year"] == 252


def test_prepare_data_warmup_sufficient_size(spy_data):
    """Warmup should have meaningful number of bars (at least 100)."""
    assert len(spy_data["warmup_close"]) >= 100, (
        f"Only {len(spy_data['warmup_close'])} warmup bars; expected >= 100"
    )


def test_prepare_data_split_idx_is_int(spy_data):
    assert isinstance(spy_data["split_idx"], int)


# ---------------------------------------------------------------------------
# download_regime_data
# ---------------------------------------------------------------------------


def test_download_regime_data_returns_dict_for_valid_ticker():
    result = download_regime_data("SPY", "2022-01-01", "2022-12-31")
    assert result is not None
    assert isinstance(result, dict)
    for key in ("close", "high", "low", "freq", "year_freq", "trading_days_per_year"):
        assert key in result, f"Missing key '{key}' in regime data"


def test_download_regime_data_resolves_today():
    """'today' end date resolves without error."""
    result = download_regime_data("SPY", "2024-01-01", "today")
    assert result is not None
    assert len(result["close"]) > 0


def test_download_regime_data_returns_none_for_bad_ticker():
    """Invalid ticker with no data returns None."""
    result = download_regime_data("XXXXINVALIDTICKER99999", "2022-01-01", "2022-12-31")
    assert result is None


def test_download_regime_data_series_no_nans():
    result = download_regime_data("SPY", "2022-01-01", "2022-12-31")
    assert result is not None
    assert not result["close"].isna().any(), "regime close has NaN values"
    assert not result["high"].isna().any(), "regime high has NaN values"
    assert not result["low"].isna().any(), "regime low has NaN values"
