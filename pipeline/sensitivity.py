"""Sensitivity analysis module for the trend-following backtest pipeline.

Stage 2: Takes grid search results from Stage 1 and finds the best robust
parameter set per indicator, branching on degrees_of_freedom tag.

Low-DoF indicators (e.g. TEMA, MACD):
  - Pick best by IS Sharpe
  - Vary each param ±variation_range holding others fixed
  - Classify sensitivity per parameter as LOW/MEDIUM/HIGH
  - OOS validate top-5 IS Sharpe combos, pick best OOS Sharpe

High-DoF indicators (e.g. KAMA, ALMA):
  - Run OOS backtest on every combo in the val set
  - Build pairwise param distance matrix (scipy cdist, normalised to [0,1])
  - For each combo, find k nearest neighbours and compute std of OOS Sharpe
  - Filter: IS Sharpe > threshold; select combo with minimum OOS neighbour std
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import vectorbt as vbt
from scipy.spatial.distance import cdist

from pipeline.metrics import compute_metrics


# ---------------------------------------------------------------------------
# Lazy indicator registry import (mirrors grid_search.py pattern)
# ---------------------------------------------------------------------------

def _get_registry():
    from indicators import INDICATOR_REGISTRY  # noqa: PLC0415
    return INDICATOR_REGISTRY


# ---------------------------------------------------------------------------
# JSON serialisation helpers
# ---------------------------------------------------------------------------

def _to_python(obj):
    """Recursively convert numpy/pandas scalar types to native Python types."""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None  # JSON cannot represent NaN/Inf
    return obj


# ---------------------------------------------------------------------------
# Sensitivity classification
# ---------------------------------------------------------------------------

def classify_sensitivity(max_delta_pct: float) -> str:
    """Classify parameter sensitivity based on maximum Sharpe delta (%).

    Parameters
    ----------
    max_delta_pct:
        Maximum absolute percentage change in IS Sharpe when the parameter
        is varied.

    Returns
    -------
    str
        ``'LOW'``, ``'MEDIUM'``, or ``'HIGH'``.
    """
    if max_delta_pct <= 20.0:
        return "LOW"
    elif max_delta_pct <= 40.0:
        return "MEDIUM"
    else:
        return "HIGH"


# ---------------------------------------------------------------------------
# OOS backtest helper (shared by low-DoF top-5 and high-DoF stability)
# ---------------------------------------------------------------------------

def _run_oos_backtest(
    indicator_name: str,
    params: dict,
    val_close: pd.Series,
    warmup_close: pd.Series,
    val_high: pd.Series,
    val_low: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
) -> float:
    """Run a single backtest on the validation set and return OOS Sharpe ratio.

    Concatenates warmup + val for indicator computation, slices to val range,
    shifts by 1 bar, then runs vbt.Portfolio.from_signals on val_close.

    Returns float('nan') on failure.
    """
    try:
        registry = _get_registry()
        indicator_cls = registry[indicator_name]
        indicator = indicator_cls()
        indicator.set_params(params)

        warmup_val_close = pd.concat([warmup_close, val_close])
        warmup_val_high = pd.concat([warmup_high, val_high])
        warmup_val_low = pd.concat([warmup_low, val_low])
        n_warmup = len(warmup_close)

        entries_full, exits_full = indicator.generate_signals(
            warmup_val_close,
            high=warmup_val_high,
            low=warmup_val_low,
        )

        entries = entries_full.iloc[n_warmup:].copy()
        exits = exits_full.iloc[n_warmup:].copy()
        entries.index = val_close.index
        exits.index = val_close.index

        entries = entries.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
        exits = exits.shift(1).infer_objects(copy=False).fillna(False).astype(bool)

        ratio_kwargs: dict = {}
        if freq:
            ratio_kwargs["freq"] = freq
        if year_freq:
            ratio_kwargs["year_freq"] = year_freq

        pf = vbt.Portfolio.from_signals(
            val_close,
            entries,
            exits,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
            freq=freq,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sharpe = float(pf.sharpe_ratio(**ratio_kwargs))

        if not np.isfinite(sharpe):
            return float("nan")
        return sharpe

    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# Low-DoF sensitivity analysis
# ---------------------------------------------------------------------------

def run_low_dof_sensitivity(
    indicator_name: str,
    grid_results: pd.DataFrame,
    param_names: List[str],
    variation_range: int = 15,
) -> dict:
    """Analyse parameter sensitivity for a low-DoF indicator.

    Steps:
    1. Pick the best parameter combo by IS Sharpe from *grid_results*.
    2. For each parameter, vary ±*variation_range* (integer steps of 1) holding
       all other parameters at their best values.
    3. Look up Sharpe values from *grid_results* for each variation (skip
       combos that do not exist in the grid).
    4. Compute ``is_sharpe_delta = (sharpe - base_sharpe) / |base_sharpe| * 100``.
    5. Classify each parameter using :func:`classify_sensitivity`.

    Parameters
    ----------
    indicator_name:
        Indicator key (used only for labelling).
    grid_results:
        DataFrame returned by ``backtest_single_indicator`` (one row per combo).
    param_names:
        List of parameter column names to analyse.
    variation_range:
        Integer range to vary each parameter up and down.

    Returns
    -------
    dict with keys:
        ``best_params``, ``base_sharpe``, ``sensitivity_per_param``
        (dict of param_name → ``{classification, max_delta_pct, variations}``),
        ``has_high_sensitivity_warning``.
    """
    if grid_results.empty:
        return {
            "best_params": {},
            "base_sharpe": float("nan"),
            "sensitivity_per_param": {},
            "has_high_sensitivity_warning": False,
        }

    # Best row by IS Sharpe
    best_idx = grid_results["sharpe_ratio"].idxmax()
    best_row = grid_results.loc[best_idx]
    base_sharpe = float(best_row["sharpe_ratio"])
    best_params = {p: best_row[p] for p in param_names if p in best_row}

    # Build a lookup dict: frozenset of (param, value) tuples → sharpe
    # We'll use a multi-index lookup approach instead
    # Convert param columns to a consistent tuple key for fast lookup
    lookup_cols = [p for p in param_names if p in grid_results.columns]
    # Create a mapping from tuple of param values → sharpe_ratio
    param_to_sharpe: dict = {}
    for _, row in grid_results.iterrows():
        key = tuple(row[c] for c in lookup_cols)
        param_to_sharpe[key] = float(row["sharpe_ratio"])

    sensitivity_per_param: dict = {}

    for param in param_names:
        if param not in best_params:
            continue

        base_val = best_params[param]
        variations = []

        # Determine step based on param type
        if isinstance(base_val, (float, np.floating)):
            # For float params, vary by integer steps of 1 around the base
            step = 1.0
        else:
            step = 1

        # Vary from base_val - variation_range to base_val + variation_range
        for delta in range(-variation_range, variation_range + 1):
            if delta == 0:
                continue
            varied_val = base_val + delta * step

            # Build the lookup key with this variation
            trial_params = dict(best_params)
            trial_params[param] = varied_val
            key = tuple(trial_params[c] for c in lookup_cols)

            if key in param_to_sharpe:
                varied_sharpe = param_to_sharpe[key]
                if base_sharpe != 0 and np.isfinite(varied_sharpe):
                    delta_pct = (varied_sharpe - base_sharpe) / abs(base_sharpe) * 100.0
                else:
                    delta_pct = float("nan")
                variations.append({
                    "param_value": float(varied_val) if isinstance(varied_val, (float, np.floating)) else int(varied_val),
                    "sharpe": varied_sharpe,
                    "delta_pct": delta_pct,
                })

        # Compute max abs delta
        valid_deltas = [v["delta_pct"] for v in variations if v["delta_pct"] is not None and np.isfinite(v["delta_pct"])]
        if valid_deltas:
            max_delta = float(max(abs(d) for d in valid_deltas))
        else:
            max_delta = 0.0

        sensitivity_per_param[param] = {
            "classification": classify_sensitivity(max_delta),
            "max_delta_pct": max_delta,
            "variations": variations,
        }

    has_high_sensitivity_warning = any(
        v["classification"] == "HIGH"
        for v in sensitivity_per_param.values()
    )

    return {
        "best_params": _to_python(best_params),
        "base_sharpe": base_sharpe,
        "sensitivity_per_param": sensitivity_per_param,
        "has_high_sensitivity_warning": has_high_sensitivity_warning,
    }


# ---------------------------------------------------------------------------
# High-DoF stability analysis
# ---------------------------------------------------------------------------

def run_high_dof_stability(
    indicator_name: str,
    grid_results: pd.DataFrame,
    param_names: List[str],
    val_close: pd.Series,
    warmup_close: pd.Series,
    val_high: pd.Series,
    val_low: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
    n_neighbors: int = 10,
    is_sharpe_threshold: float = 1.0,
) -> dict:
    """Select the most stable parameter combo for a high-DoF indicator.

    Steps:
    1. Compute OOS Sharpe for every combo in *grid_results* on the val set.
    2. Normalise param vectors to [0,1], compute pairwise distance matrix (cdist).
    3. For each combo, find *n_neighbors* nearest neighbours (by param distance)
       and compute std of their OOS Sharpe.
    4. Filter to combos with IS Sharpe > *is_sharpe_threshold*.
    5. Select the combo with minimum OOS neighbour std.

    Parameters
    ----------
    indicator_name:
        Key in INDICATOR_REGISTRY.
    grid_results:
        DataFrame from grid search (rows = param combos, includes sharpe_ratio).
    param_names:
        List of parameter column names.
    val_close, warmup_close, val_high, val_low, warmup_high, warmup_low:
        Price data for the validation and warmup periods.
    freq, year_freq:
        Frequency strings.
    init_cash, fees, slippage:
        Portfolio settings.
    n_neighbors:
        Number of nearest neighbours for stability scoring.
    is_sharpe_threshold:
        Minimum IS Sharpe for a combo to be eligible.

    Returns
    -------
    dict with keys: ``best_params``, ``is_sharpe``, ``oos_sharpe``,
    ``oos_neighbor_std``, ``selection_method``.
    Returns ``None`` if no eligible combos are found.
    """
    if grid_results.empty:
        return None

    valid_params = [p for p in param_names if p in grid_results.columns]
    if not valid_params:
        return None

    df = grid_results.copy().reset_index(drop=True)

    # Step 1: Compute OOS Sharpe for every combo
    oos_sharpes = []
    for _, row in df.iterrows():
        params = {p: row[p] for p in valid_params}
        oos_s = _run_oos_backtest(
            indicator_name=indicator_name,
            params=params,
            val_close=val_close,
            warmup_close=warmup_close,
            val_high=val_high,
            val_low=val_low,
            warmup_high=warmup_high,
            warmup_low=warmup_low,
            freq=freq,
            year_freq=year_freq,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
        )
        oos_sharpes.append(oos_s)

    df["oos_sharpe"] = oos_sharpes

    # Step 2: Normalise param vectors to [0,1]
    # Handle boolean and numeric columns separately
    param_matrix = pd.DataFrame(index=df.index)
    for p in valid_params:
        col = df[p]
        if col.dtype == bool or set(col.unique()).issubset({True, False, 0, 1}):
            param_matrix[p] = col.astype(float)
        else:
            col_num = pd.to_numeric(col, errors="coerce")
            mn = col_num.min()
            mx = col_num.max()
            if mx == mn:
                param_matrix[p] = 0.5
            else:
                param_matrix[p] = (col_num - mn) / (mx - mn)

    X = param_matrix.values.astype(float)

    # Step 3: Pairwise distance matrix
    dist_matrix = cdist(X, X, metric="euclidean")

    # For each combo, find k nearest neighbours (excluding self)
    n = len(df)
    effective_k = min(n_neighbors, n - 1)

    neighbor_stds = []
    for i in range(n):
        dists = dist_matrix[i].copy()
        dists[i] = np.inf  # exclude self
        nn_idx = np.argsort(dists)[:effective_k]
        nn_oos = df["oos_sharpe"].iloc[nn_idx].values
        # Compute std of OOS Sharpe among neighbours (ignoring NaN)
        valid_nn = nn_oos[np.isfinite(nn_oos)]
        if len(valid_nn) >= 2:
            neighbor_stds.append(float(np.std(valid_nn, ddof=1)))
        elif len(valid_nn) == 1:
            neighbor_stds.append(0.0)
        else:
            neighbor_stds.append(float("nan"))

    df["oos_neighbor_std"] = neighbor_stds

    # Step 4: Filter by IS Sharpe threshold
    eligible = df[df["sharpe_ratio"] > is_sharpe_threshold].copy()
    if eligible.empty:
        # Fall back to all rows if no combo passes the threshold
        eligible = df.copy()

    # Step 5: Select combo with minimum OOS neighbour std
    eligible_valid = eligible[eligible["oos_neighbor_std"].notna() & eligible["oos_sharpe"].notna()]
    if eligible_valid.empty:
        # Fall back to best IS Sharpe
        best_idx = eligible["sharpe_ratio"].idxmax()
    else:
        best_idx = eligible_valid["oos_neighbor_std"].idxmin()

    best_row = df.loc[best_idx]
    best_params = {p: best_row[p] for p in valid_params}
    is_sharpe = float(best_row["sharpe_ratio"])
    oos_sharpe = float(best_row["oos_sharpe"]) if np.isfinite(best_row["oos_sharpe"]) else None
    oos_neighbor_std = float(best_row["oos_neighbor_std"]) if np.isfinite(best_row["oos_neighbor_std"]) else None

    return {
        "best_params": _to_python(best_params),
        "is_sharpe": is_sharpe,
        "oos_sharpe": oos_sharpe,
        "oos_neighbor_std": oos_neighbor_std,
        "selection_method": "min_oos_neighbor_std",
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_sensitivity(
    grid_search_results: Dict[str, pd.DataFrame],
    indicator_configs: dict,
    data: dict,
    backtest_config: dict,
    output_dir: str = "output/sensitivity",
    force: bool = False,
) -> Dict[str, dict]:
    """Run sensitivity analysis for all indicators in grid_search_results.

    For each indicator:
    - Low DoF: run_low_dof_sensitivity + OOS validate top-5 IS combos.
    - High DoF: run_high_dof_stability.
    Results are cached as ``{indicator}_best.json``.

    Parameters
    ----------
    grid_search_results:
        Dict of indicator_name → DataFrame from Stage 1 grid search.
    indicator_configs:
        Dict of indicator_name → YAML config (contains ``degrees_of_freedom``).
    data:
        Prepared data dict (from ``prepare_data``).  Must contain
        ``val_close``, ``warmup_close``, ``val_high``, ``val_low``,
        ``warmup_high``, ``warmup_low``, ``freq``, ``year_freq``.
    backtest_config:
        Main backtest config dict.  Must contain ``init_cash``, ``fees``,
        ``slippage``.
    output_dir:
        Directory for caching JSON files.
    force:
        When ``True``, re-run and overwrite cached files.

    Returns
    -------
    dict
        Mapping of indicator_name → best result dict.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    init_cash = float(backtest_config.get("init_cash", 100_000))
    fees = float(backtest_config.get("fees", 0.0005))
    slippage = float(backtest_config.get("slippage", 0.0005))

    val_close: pd.Series = data["val_close"]
    warmup_close: pd.Series = data["warmup_close"]
    val_high: pd.Series = data["val_high"]
    val_low: pd.Series = data["val_low"]
    warmup_high: pd.Series = data["warmup_high"]
    warmup_low: pd.Series = data["warmup_low"]
    freq: str = data["freq"]
    year_freq: str = data["year_freq"]

    all_results: Dict[str, dict] = {}

    for indicator_name, grid_df in grid_search_results.items():
        cache_file = out_path / f"{indicator_name}_best.json"

        # Load from cache if available and not forced
        if cache_file.exists() and not force:
            with open(cache_file, "r") as fh:
                all_results[indicator_name] = json.load(fh)
            continue

        if grid_df is None or grid_df.empty:
            continue

        ind_config = indicator_configs.get(indicator_name, {}) or {}
        dof = ind_config.get("degrees_of_freedom", "low")

        # Determine param names from grid DataFrame columns
        # Metric columns to exclude (all non-parameter columns)
        metric_cols = {
            "total_return", "annualized_return", "total_profit",
            "sharpe_ratio", "sortino_ratio", "calmar_ratio", "omega_ratio",
            "information_ratio", "tail_ratio", "deflated_sharpe_ratio",
            "max_drawdown", "volatility", "ulcer_index", "win_rate",
            "total_trades", "trades_per_year", "avg_trade_duration",
            "expectancy", "profit_factor", "sqn", "payoff_ratio",
            "largest_win", "largest_loss", "avg_win_amount", "avg_loss_amount",
            "winning_streak", "losing_streak", "win_loss_ratio",
            "avg_win_duration", "avg_loss_duration", "duration_ratio",
            "max_consec_losses", "recovery_factor", "gain_to_pain_ratio",
            "serenity_index", "skewness", "time_in_market_pct", "health_score",
        }
        param_names = [c for c in grid_df.columns if c not in metric_cols]

        result: Optional[dict] = None

        if dof == "low":
            # Low-DoF: sensitivity analysis
            sens_result = run_low_dof_sensitivity(
                indicator_name=indicator_name,
                grid_results=grid_df,
                param_names=param_names,
            )
            best_params_is = sens_result["best_params"]
            base_sharpe = sens_result["base_sharpe"]

            # OOS validate top-5 by IS Sharpe
            top5 = grid_df.nlargest(5, "sharpe_ratio")
            best_oos_sharpe = float("nan")
            best_oos_params = best_params_is

            for _, row in top5.iterrows():
                candidate_params = {p: row[p] for p in param_names if p in row}
                oos_s = _run_oos_backtest(
                    indicator_name=indicator_name,
                    params=candidate_params,
                    val_close=val_close,
                    warmup_close=warmup_close,
                    val_high=val_high,
                    val_low=val_low,
                    warmup_high=warmup_high,
                    warmup_low=warmup_low,
                    freq=freq,
                    year_freq=year_freq,
                    init_cash=init_cash,
                    fees=fees,
                    slippage=slippage,
                )
                if np.isfinite(oos_s) and (not np.isfinite(best_oos_sharpe) or oos_s > best_oos_sharpe):
                    best_oos_sharpe = oos_s
                    best_oos_params = _to_python(candidate_params)

            result = {
                "indicator": indicator_name,
                "params": best_oos_params,
                "degrees_of_freedom": "low",
                "is_sharpe": base_sharpe,
                "oos_sharpe": best_oos_sharpe if np.isfinite(best_oos_sharpe) else None,
                "selection_method": "best_oos_sharpe_top5",
                "sensitivity": {
                    p: {
                        "classification": v["classification"],
                        "max_delta_pct": v["max_delta_pct"],
                    }
                    for p, v in sens_result["sensitivity_per_param"].items()
                },
                "has_high_sensitivity_warning": sens_result["has_high_sensitivity_warning"],
            }

        else:
            # High-DoF: stability-based selection
            stab_result = run_high_dof_stability(
                indicator_name=indicator_name,
                grid_results=grid_df,
                param_names=param_names,
                val_close=val_close,
                warmup_close=warmup_close,
                val_high=val_high,
                val_low=val_low,
                warmup_high=warmup_high,
                warmup_low=warmup_low,
                freq=freq,
                year_freq=year_freq,
                init_cash=init_cash,
                fees=fees,
                slippage=slippage,
            )
            if stab_result is None:
                continue

            result = {
                "indicator": indicator_name,
                "params": stab_result["best_params"],
                "degrees_of_freedom": "high",
                "is_sharpe": stab_result["is_sharpe"],
                "oos_sharpe": stab_result["oos_sharpe"],
                "oos_neighbor_std": stab_result["oos_neighbor_std"],
                "selection_method": stab_result["selection_method"],
            }

        if result is not None:
            result = _to_python(result)
            # Save to JSON
            with open(cache_file, "w") as fh:
                json.dump(result, fh, indent=2)
            all_results[indicator_name] = result

    return all_results
