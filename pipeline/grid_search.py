"""Grid search module for the trend-following backtest pipeline.

Stage 1: For each indicator, search all parameter combinations on training
data and collect performance metrics.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import vectorbt as vbt

from pipeline.metrics import compute_health_scores, compute_metrics

pd.set_option('future.no_silent_downcasting', True)

# ---------------------------------------------------------------------------
# Lazy import of indicator registry (handles trading_system path alias)
# ---------------------------------------------------------------------------

def _get_registry():
    """Return INDICATOR_REGISTRY, importing it lazily so that the
    `trading_system.*` alias created at the package level is already active
    before indicators/__init__.py is parsed.
    """
    from indicators import INDICATOR_REGISTRY  # noqa: PLC0415
    return INDICATOR_REGISTRY


# ---------------------------------------------------------------------------
# Core grid-search for a single indicator
# ---------------------------------------------------------------------------

def backtest_single_indicator(
    indicator_name: str,
    indicator_config: Optional[dict],
    train_close: pd.Series,
    warmup_close: pd.Series,
    train_high: pd.Series,
    train_low: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
    min_trades_per_year: float,
    param_grid: Optional[List[dict]] = None,
) -> pd.DataFrame:
    """Grid-search one indicator over all parameter combinations on training data.

    Parameters
    ----------
    indicator_name:
        Key in INDICATOR_REGISTRY (e.g. ``'triple_ema'``).
    indicator_config:
        Dict from indicators.yaml for this indicator (may be ``None``).
    train_close / warmup_close:
        Close price Series for the training window and warmup window.
    train_high / train_low:
        High and Low Series for the training window.
    warmup_high / warmup_low:
        High and Low Series for the warmup window.
    freq:
        Data frequency string (e.g. ``'1D'``).
    year_freq:
        Annual frequency string (e.g. ``'252D'``).
    init_cash:
        Initial portfolio cash.
    fees:
        Per-trade fee fraction.
    slippage:
        Per-trade slippage fraction.
    min_trades_per_year:
        Minimum average trades per year; combinations below this threshold are
        excluded from results.
    param_grid:
        Optional pre-built parameter grid (list of dicts).  When omitted the
        grid is generated via ``indicator.get_parameter_grid(indicator_config)``.

    Returns
    -------
    pd.DataFrame
        One row per parameter combination that passed the ``min_trades_per_year``
        filter.  Columns are the union of parameter keys and metric keys.
        An extra ``health_score`` column is computed via
        :func:`~pipeline.metrics.compute_health_scores`.
    """
    registry = _get_registry()
    if indicator_name not in registry:
        raise KeyError(f"Unknown indicator '{indicator_name}'. Available: {list(registry.keys())}")

    indicator_cls = registry[indicator_name]
    indicator = indicator_cls()

    # Build parameter grid if not supplied
    if param_grid is None:
        param_grid = indicator.get_parameter_grid(indicator_config)

    if not param_grid:
        return pd.DataFrame()

    # Concatenate warmup + train for indicator computation
    warmup_train_close = pd.concat([warmup_close, train_close])
    warmup_train_high = pd.concat([warmup_high, train_high])
    warmup_train_low = pd.concat([warmup_low, train_low])

    n_warmup = len(warmup_close)
    batch_size = 1000
    results: List[dict] = []

    for batch_start in range(0, len(param_grid), batch_size):
        batch = param_grid[batch_start : batch_start + batch_size]

        for params in batch:
            try:
                # Set params and generate signals on warmup+train window
                indicator.set_params(params)
                entries_full, exits_full = indicator.generate_signals(
                    warmup_train_close,
                    high=warmup_train_high,
                    low=warmup_train_low,
                )

                # Slice to train range only
                entries = entries_full.iloc[n_warmup:]
                exits = exits_full.iloc[n_warmup:]

                # Re-index to match train_close exactly
                entries = entries.copy()
                exits = exits.copy()
                entries.index = train_close.index
                exits.index = train_close.index

                # Shift by 1 bar to avoid lookahead bias
                entries = entries.shift(1).fillna(False).astype(bool)
                exits = exits.shift(1).fillna(False).astype(bool)

                # Run backtest
                pf = vbt.Portfolio.from_signals(
                    train_close,
                    entries,
                    exits,
                    init_cash=init_cash,
                    fees=fees,
                    slippage=slippage,
                    freq=freq,
                )

                metrics = compute_metrics(pf, freq=freq, year_freq=year_freq)

                # Filter by minimum trade frequency
                if metrics.get("trades_per_year", 0) < min_trades_per_year:
                    continue

                row = {**params, **metrics}
                results.append(row)

            except Exception:
                # Skip combinations that fail (e.g. insufficient data for long warmups)
                continue

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Compute health scores across the grid
    df["health_score"] = compute_health_scores(df)

    return df


# ---------------------------------------------------------------------------
# Run grid search for all indicators
# ---------------------------------------------------------------------------

def run_grid_search(
    backtest_config: dict,
    indicator_configs: dict,
    data: dict,
    output_dir: str = "output/grid_search",
    force: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Run grid search for all indicators in indicator_configs.

    Parameters
    ----------
    backtest_config:
        Main backtest config dict (from ``load_config``).  Must contain
        ``init_cash``, ``fees``, ``slippage``, and ``min_trades_per_year``.
    indicator_configs:
        Mapping of indicator name -> config dict (from ``load_indicator_config``).
    data:
        Prepared data dict (from ``prepare_data``).  Must contain
        ``train_close``, ``warmup_close``, ``train_high``, ``train_low``,
        ``warmup_high``, ``warmup_low``, ``freq``, ``year_freq``.
    output_dir:
        Directory for caching parquet files.
    force:
        When ``True``, re-run and overwrite cached files.

    Returns
    -------
    dict
        Mapping of indicator_name -> results DataFrame.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    init_cash = float(backtest_config.get("init_cash", 100_000))
    fees = float(backtest_config.get("fees", 0.0005))
    slippage = float(backtest_config.get("slippage", 0.0005))
    min_trades_per_year = float(backtest_config.get("min_trades_per_year", 2))

    train_close: pd.Series = data["train_close"]
    warmup_close: pd.Series = data["warmup_close"]
    train_high: pd.Series = data["train_high"]
    train_low: pd.Series = data["train_low"]
    warmup_high: pd.Series = data["warmup_high"]
    warmup_low: pd.Series = data["warmup_low"]
    freq: str = data["freq"]
    year_freq: str = data["year_freq"]

    all_results: Dict[str, pd.DataFrame] = {}

    for indicator_name, ind_config in indicator_configs.items():
        cache_file = out_path / f"{indicator_name}.parquet"

        # Use cached result if available and not forced
        if cache_file.exists() and not force:
            all_results[indicator_name] = pd.read_parquet(cache_file)
            continue

        df = backtest_single_indicator(
            indicator_name=indicator_name,
            indicator_config=ind_config,
            train_close=train_close,
            warmup_close=warmup_close,
            train_high=train_high,
            train_low=train_low,
            warmup_high=warmup_high,
            warmup_low=warmup_low,
            freq=freq,
            year_freq=year_freq,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
            min_trades_per_year=min_trades_per_year,
        )

        if not df.empty:
            df.to_parquet(cache_file, index=False)

        all_results[indicator_name] = df

    return all_results
