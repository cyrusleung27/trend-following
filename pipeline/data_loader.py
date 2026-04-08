"""Data loader module for the trend-following backtest pipeline.

Provides:
  - load_config: load backtest.yaml
  - load_indicator_config: load indicators.yaml
  - prepare_data: download + warmup + train/val split
  - download_regime_data: download data for a specific regime window
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
import yaml


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------


def load_config(path: str = "config/backtest.yaml") -> dict:
    """Load the main backtest YAML config.

    Parameters
    ----------
    path:
        Path to the YAML file.  Relative paths are resolved from the current
        working directory.

    Returns
    -------
    dict
        Parsed YAML content.
    """
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def load_indicator_config(path: str = "config/indicators.yaml") -> dict:
    """Load the indicator YAML config.

    Parameters
    ----------
    path:
        Path to the YAML file.

    Returns
    -------
    dict
        Mapping of ``indicator_name -> config`` where each config contains
        at minimum ``degrees_of_freedom``, ``parameters``, and optionally
        ``constraints``.
    """
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh)
    # The YAML has a top-level "indicators" key
    return raw.get("indicators", raw)


# ---------------------------------------------------------------------------
# Helper: flatten MultiIndex columns from yfinance
# ---------------------------------------------------------------------------


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a MultiIndex column DataFrame to single-level columns.

    yfinance v0.2+ returns MultiIndex columns like (Price, Ticker).
    This collapses them to just the Price level (e.g. 'Close').
    """
    if isinstance(df.columns, pd.MultiIndex):
        # Take the first level (Price) and drop ticker level
        df.columns = df.columns.get_level_values(0)
    return df


# ---------------------------------------------------------------------------
# Main data preparation
# ---------------------------------------------------------------------------


def prepare_data(config: dict, warmup_bars: int = 300) -> dict:
    """Download ticker data and prepare warmup + train/val split.

    Parameters
    ----------
    config:
        Backtest config dict (from ``load_config``).
    warmup_bars:
        Number of warmup bars required before start_date.  A 1.8x multiplier
        is applied to account for weekends and holidays.

    Returns
    -------
    dict with keys:
        full_close, full_high, full_low  — all real data (>= start_date)
        train_close, train_high, train_low
        val_close, val_high, val_low
        warmup_close, warmup_high, warmup_low  — bars before start_date
        freq            — '1D'
        year_freq       — '252D' (stocks) or '365D' (crypto)
        trading_days_per_year — int
        split_idx       — integer index of train/val boundary in full_* series
    """
    ticker: str = config["ticker"]
    start_date = pd.Timestamp(config["start_date"])
    train_ratio: float = float(config.get("train_ratio", 0.6))

    today = pd.Timestamp.today().normalize()

    # Calculate warmup start with buffer for weekends/holidays
    warmup_days = int(warmup_bars * 1.8)
    warmup_start = start_date - pd.Timedelta(days=warmup_days)

    # Download data
    raw = yf.download(ticker, start=warmup_start, end=today, progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data returned by yfinance for ticker '{ticker}'")

    raw = _flatten_columns(raw)

    # Extract OHLC as float Series
    close: pd.Series = raw["Close"].astype(float).dropna()
    high: pd.Series = raw["High"].astype(float).dropna()
    low: pd.Series = raw["Low"].astype(float).dropna()

    # Align all three to the common valid index
    common_idx = close.index.intersection(high.index).intersection(low.index)
    close = close.loc[common_idx]
    high = high.loc[common_idx]
    low = low.loc[common_idx]

    # Split into warmup (before start_date) and real (>= start_date)
    warmup_mask = close.index < start_date
    real_mask = close.index >= start_date

    warmup_close = close.loc[warmup_mask]
    warmup_high = high.loc[warmup_mask]
    warmup_low = low.loc[warmup_mask]

    full_close = close.loc[real_mask]
    full_high = high.loc[real_mask]
    full_low = low.loc[real_mask]

    # Auto-detect market calendar
    bars_per_year = len(full_close) / max((full_close.index[-1] - full_close.index[0]).days / 365.25, 1e-9)
    if bars_per_year > 330:
        trading_days_per_year = 365
        year_freq = "365D"
    else:
        trading_days_per_year = 252
        year_freq = "252D"

    freq = "1D"

    # Train/val split
    n = len(full_close)
    split_idx = int(n * train_ratio)

    train_close = full_close.iloc[:split_idx]
    val_close = full_close.iloc[split_idx:]
    train_high = full_high.iloc[:split_idx]
    val_high = full_high.iloc[split_idx:]
    train_low = full_low.iloc[:split_idx]
    val_low = full_low.iloc[split_idx:]

    return {
        "full_close": full_close,
        "full_high": full_high,
        "full_low": full_low,
        "train_close": train_close,
        "val_close": val_close,
        "train_high": train_high,
        "train_low": train_low,
        "val_high": val_high,
        "val_low": val_low,
        "warmup_close": warmup_close,
        "warmup_high": warmup_high,
        "warmup_low": warmup_low,
        "freq": freq,
        "year_freq": year_freq,
        "trading_days_per_year": trading_days_per_year,
        "split_idx": split_idx,
    }


# ---------------------------------------------------------------------------
# Regime data download
# ---------------------------------------------------------------------------


def download_regime_data(
    ticker: str,
    start: str,
    end: str,
) -> Optional[dict]:
    """Download OHLC data for a specific regime window.

    Parameters
    ----------
    ticker:
        Ticker symbol.
    start:
        Start date string (e.g. '2018-01-01').
    end:
        End date string; use 'today' to resolve to the current date.

    Returns
    -------
    dict with keys: close, high, low, freq, year_freq, trading_days_per_year
    or None if no data is available.
    """
    # Resolve "today"
    if str(end).strip().lower() == "today":
        end_ts = pd.Timestamp.today().normalize()
    else:
        end_ts = pd.Timestamp(end)

    start_ts = pd.Timestamp(start)

    raw = yf.download(ticker, start=start_ts, end=end_ts, progress=False, auto_adjust=True)
    if raw.empty:
        return None

    raw = _flatten_columns(raw)

    close: pd.Series = raw["Close"].astype(float).dropna()
    high: pd.Series = raw["High"].astype(float).dropna()
    low: pd.Series = raw["Low"].astype(float).dropna()

    common_idx = close.index.intersection(high.index).intersection(low.index)
    close = close.loc[common_idx]
    high = high.loc[common_idx]
    low = low.loc[common_idx]

    if close.empty:
        return None

    # Auto-detect market calendar
    bars_per_year = len(close) / max((close.index[-1] - close.index[0]).days / 365.25, 1e-9)
    if bars_per_year > 330:
        trading_days_per_year = 365
        year_freq = "365D"
    else:
        trading_days_per_year = 252
        year_freq = "252D"

    return {
        "close": close,
        "high": high,
        "low": low,
        "freq": "1D",
        "year_freq": year_freq,
        "trading_days_per_year": trading_days_per_year,
    }
