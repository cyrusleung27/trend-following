"""Ensemble module for the trend-following backtest pipeline.

Stage 3: Takes best params from sensitivity analysis (Stage 2) and combines
indicators using OR logic to form ensemble signal combinations.

Generates all valid singles, pairs, and triples of indicators, backtests each
combination on train (IS) and val (OOS), then selects the top 10 by IS Sharpe.
"""

from __future__ import annotations

import json
import warnings
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from pipeline.metrics import compute_metrics


# ---------------------------------------------------------------------------
# Lazy indicator registry import
# ---------------------------------------------------------------------------

def _get_registry():
    from indicators import INDICATOR_REGISTRY  # noqa: PLC0415
    return INDICATOR_REGISTRY


def _get_valid_combo_check():
    from indicators.utils import is_valid_indicator_combo  # noqa: PLC0415
    return is_valid_indicator_combo


# ---------------------------------------------------------------------------
# JSON serialisation helper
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
# Core signal combination
# ---------------------------------------------------------------------------

def combine_signals(signal_list: List[pd.Series]) -> pd.Series:
    """Combine multiple boolean signal series with OR logic.

    Parameters
    ----------
    signal_list:
        List of boolean pd.Series with the same index.

    Returns
    -------
    pd.Series
        Boolean series that is True wherever any input series is True.

    Raises
    ------
    ValueError
        If signal_list is empty.
    """
    if not signal_list:
        raise ValueError("signal_list must not be empty")
    result = signal_list[0]
    for s in signal_list[1:]:
        result = result | s
    return result


# ---------------------------------------------------------------------------
# Combo generation
# ---------------------------------------------------------------------------

def generate_ensemble_combos(indicator_names: List[str]) -> List[Tuple[str, ...]]:
    """Generate all valid singles, pairs, and triples from indicator names.

    - Singles: each indicator alone.
    - Pairs: all combinations of 2 that pass ``is_valid_indicator_combo()``.
    - Triples: all combinations of 3 that pass ``is_valid_indicator_combo()``.

    The donchian+supertrend pair is excluded via ``is_valid_indicator_combo``.

    Parameters
    ----------
    indicator_names:
        List of indicator name strings.

    Returns
    -------
    List[Tuple[str, ...]]
        Each element is a tuple of indicator name strings forming one combo.
    """
    is_valid = _get_valid_combo_check()
    combos: List[Tuple[str, ...]] = []

    # Singles
    for name in indicator_names:
        combos.append((name,))

    # Pairs
    for combo in combinations(indicator_names, 2):
        if is_valid(combo):
            combos.append(combo)

    # Triples
    for combo in combinations(indicator_names, 3):
        if is_valid(combo):
            combos.append(combo)

    return combos


# ---------------------------------------------------------------------------
# Single combo backtest
# ---------------------------------------------------------------------------

def _backtest_combo(
    combo: Tuple[str, ...],
    best_params: Dict[str, dict],
    close: pd.Series,
    warmup_close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
) -> dict:
    """Backtest a single indicator combination and return metrics.

    For each indicator in the combo:
    - Instantiate with best params from ``best_params``.
    - Generate signals on warmup+close concatenated, then slice to close range.

    Combines entries and exits with OR logic, shifts by 1 bar (lookahead fix),
    then runs vbt.Portfolio.from_signals.

    Parameters
    ----------
    combo:
        Tuple of indicator name strings.
    best_params:
        Dict mapping indicator name → best params dict (from sensitivity stage).
    close:
        Close price Series for the period to evaluate.
    warmup_close:
        Warmup close Series (prepended for indicator computation).
    high, low:
        High/Low Series matching close.
    warmup_high, warmup_low:
        High/Low Series matching warmup_close.
    freq, year_freq:
        Frequency strings passed to compute_metrics.
    init_cash, fees, slippage:
        Portfolio settings.

    Returns
    -------
    dict
        Result from ``compute_metrics`` (with all metrics).
        Returns dict of NaN values on failure.
    """
    try:
        registry = _get_registry()
        n_warmup = len(warmup_close)

        warmup_full_close = pd.concat([warmup_close, close])
        warmup_full_high = pd.concat([warmup_high, high])
        warmup_full_low = pd.concat([warmup_low, low])

        entry_signals: List[pd.Series] = []
        exit_signals: List[pd.Series] = []

        for indicator_name in combo:
            indicator_cls = registry[indicator_name]
            indicator = indicator_cls()

            # Get params for this indicator (default to empty if missing)
            ind_best = best_params.get(indicator_name, {})
            params = ind_best.get("params", {}) if isinstance(ind_best, dict) else {}
            indicator.set_params(params)

            entries_full, exits_full = indicator.generate_signals(
                warmup_full_close,
                high=warmup_full_high,
                low=warmup_full_low,
            )

            # Slice to close range
            entries = entries_full.iloc[n_warmup:].copy()
            exits = exits_full.iloc[n_warmup:].copy()
            entries.index = close.index
            exits.index = close.index

            entry_signals.append(entries)
            exit_signals.append(exits)

        # OR-combine entries and exits
        combined_entries = combine_signals(entry_signals)
        combined_exits = combine_signals(exit_signals)

        # Shift by 1 bar (lookahead bias fix)
        combined_entries = (
            combined_entries.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
        )
        combined_exits = (
            combined_exits.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
        )

        pf = vbt.Portfolio.from_signals(
            close,
            combined_entries,
            combined_exits,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
            freq=freq,
        )

        return compute_metrics(pf, freq=freq, year_freq=year_freq)

    except Exception:
        return {k: float("nan") for k in [
            "total_return", "annualized_return", "total_profit",
            "sharpe_ratio", "sortino_ratio", "calmar_ratio",
            "max_drawdown", "win_rate", "total_trades",
        ]}


# ---------------------------------------------------------------------------
# Ensemble orchestrator
# ---------------------------------------------------------------------------

def run_ensemble(
    best_params: Dict[str, dict],
    data: dict,
    backtest_config: dict,
    output_dir: str = "output/ensemble",
    force: bool = False,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Run ensemble combination search over all valid indicator combos.

    1. Extract indicator names from ``best_params``.
    2. Generate all valid singles, pairs, and triples.
    3. For each combo: backtest on train (IS) and val (OOS), compute metrics.
    4. Build DataFrame with columns:
       combo_name, combo_size, indicator_names, params (JSON string),
       is_* metrics (prefixed), oos_* metrics (prefixed), degradation_pct.
    5. Sort by is_sharpe_ratio descending.
    6. Top 10 by IS Sharpe → save to ``{output_dir}/top10.json``.
    7. Save full results to ``{output_dir}/results.parquet``.

    Parameters
    ----------
    best_params:
        Dict of indicator_name → sensitivity result dict, each containing a
        ``"params"`` key with the best parameter dict.
    data:
        Prepared data dict (from ``prepare_data``). Must contain
        ``train_close``, ``val_close``, ``warmup_close``,
        ``train_high``, ``train_low``, ``val_high``, ``val_low``,
        ``warmup_high``, ``warmup_low``, ``freq``, ``year_freq``.
    backtest_config:
        Main backtest config dict. Must contain ``init_cash``, ``fees``,
        ``slippage``.
    output_dir:
        Directory for output files.
    force:
        When ``True``, re-run and overwrite cached files.

    Returns
    -------
    Tuple[pd.DataFrame, List[dict]]
        - Full results DataFrame.
        - Top-10 list of dicts (by IS Sharpe).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results_file = out_path / "results.parquet"
    top10_file = out_path / "top10.json"

    # Load from cache if available and not forced
    if results_file.exists() and top10_file.exists() and not force:
        results_df = pd.read_parquet(results_file)
        with open(top10_file, "r") as fh:
            top10 = json.load(fh)
        return results_df, top10

    # Extract config
    init_cash = float(backtest_config.get("init_cash", 100_000))
    fees = float(backtest_config.get("fees", 0.0005))
    slippage = float(backtest_config.get("slippage", 0.0005))

    train_close: pd.Series = data["train_close"]
    val_close: pd.Series = data["val_close"]
    warmup_close: pd.Series = data["warmup_close"]
    train_high: pd.Series = data["train_high"]
    train_low: pd.Series = data["train_low"]
    val_high: pd.Series = data["val_high"]
    val_low: pd.Series = data["val_low"]
    warmup_high: pd.Series = data["warmup_high"]
    warmup_low: pd.Series = data["warmup_low"]
    freq: str = data["freq"]
    year_freq: str = data["year_freq"]

    # Generate combos from indicators present in best_params
    indicator_names = list(best_params.keys())
    combos = generate_ensemble_combos(indicator_names)

    rows: List[dict] = []

    for combo in combos:
        combo_name = "+".join(combo)
        combo_size = len(combo)

        # Collect per-indicator params for this combo
        combo_params = {
            ind: (best_params[ind].get("params", {}) if isinstance(best_params.get(ind), dict) else {})
            for ind in combo
        }

        # IS backtest (train)
        is_metrics = _backtest_combo(
            combo=combo,
            best_params=best_params,
            close=train_close,
            warmup_close=warmup_close,
            high=train_high,
            low=train_low,
            warmup_high=warmup_high,
            warmup_low=warmup_low,
            freq=freq,
            year_freq=year_freq,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
        )

        # OOS backtest (val)
        oos_metrics = _backtest_combo(
            combo=combo,
            best_params=best_params,
            close=val_close,
            warmup_close=warmup_close,
            high=val_high,
            low=val_low,
            warmup_high=warmup_high,
            warmup_low=warmup_low,
            freq=freq,
            year_freq=year_freq,
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
        )

        is_sharpe = is_metrics.get("sharpe_ratio", float("nan"))
        oos_sharpe = oos_metrics.get("sharpe_ratio", float("nan"))

        # Compute degradation_pct = (oos_sharpe - is_sharpe) / |is_sharpe| * 100
        if (
            is_sharpe is not None
            and oos_sharpe is not None
            and np.isfinite(is_sharpe)
            and np.isfinite(oos_sharpe)
            and abs(is_sharpe) > 1e-12
        ):
            degradation_pct = (oos_sharpe - is_sharpe) / abs(is_sharpe) * 100.0
        else:
            degradation_pct = float("nan")

        row: dict = {
            "combo_name": combo_name,
            "combo_size": combo_size,
            "indicator_names": json.dumps(list(combo)),
            "params": json.dumps(_to_python(combo_params)),
            "degradation_pct": degradation_pct,
        }

        # Prefix IS metrics
        for k, v in is_metrics.items():
            row[f"is_{k}"] = v

        # Prefix OOS metrics
        for k, v in oos_metrics.items():
            row[f"oos_{k}"] = v

        rows.append(row)

    if not rows:
        results_df = pd.DataFrame()
        top10: List[dict] = []
        results_df.to_parquet(results_file, index=False) if not results_df.empty else None
        with open(top10_file, "w") as fh:
            json.dump(top10, fh, indent=2)
        return results_df, top10

    results_df = pd.DataFrame(rows)

    # Sort by IS Sharpe descending
    if "is_sharpe_ratio" in results_df.columns:
        results_df = results_df.sort_values("is_sharpe_ratio", ascending=False).reset_index(drop=True)

    # Build top-10 list
    top10_df = results_df.head(10)
    top10 = []
    for _, row in top10_df.iterrows():
        is_sharpe_val = row.get("is_sharpe_ratio", float("nan"))
        oos_sharpe_val = row.get("oos_sharpe_ratio", float("nan"))

        # Parse indicator_names back from JSON string
        try:
            ind_names_list = json.loads(row["indicator_names"])
        except (json.JSONDecodeError, KeyError):
            ind_names_list = []

        # Parse params back from JSON string
        try:
            params_dict = json.loads(row["params"])
        except (json.JSONDecodeError, KeyError):
            params_dict = {}

        entry = {
            "combo_name": row["combo_name"],
            "combo_size": int(row["combo_size"]),
            "indicator_names": ind_names_list,
            "params": params_dict,
            "is_sharpe": float(is_sharpe_val) if pd.notna(is_sharpe_val) else None,
            "oos_sharpe": float(oos_sharpe_val) if pd.notna(oos_sharpe_val) else None,
            "degradation_pct": float(row["degradation_pct"]) if pd.notna(row["degradation_pct"]) else None,
        }
        top10.append(entry)

    # Save outputs
    results_df.to_parquet(results_file, index=False)
    with open(top10_file, "w") as fh:
        json.dump(_to_python(top10), fh, indent=2)

    return results_df, top10
