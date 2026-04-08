"""Stage 4: Stress testing across market regimes and Monte Carlo simulation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from pipeline.data_loader import download_regime_data
from pipeline.ensemble import combine_signals
from pipeline.metrics import compute_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy indicator registry import
# ---------------------------------------------------------------------------


def _get_registry():
    from indicators import INDICATOR_REGISTRY  # noqa: PLC0415
    return INDICATOR_REGISTRY


# ---------------------------------------------------------------------------
# Core backtesting helpers
# ---------------------------------------------------------------------------


def _backtest_strategy_on_data(
    indicator_names: List[str],
    all_params: Dict[str, dict],
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    warmup_close: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
) -> dict:
    """Backtest a strategy (possibly multi-indicator) on given data."""
    registry = _get_registry()
    warmup_len = len(warmup_close)
    wc = pd.concat([warmup_close, close])
    wh = pd.concat([warmup_high, high])
    wl = pd.concat([warmup_low, low])

    all_entries = []
    all_exits = []

    for ind_name in indicator_names:
        params = all_params[ind_name]["params"]
        ind = registry[ind_name](params=params)
        entries, exits = ind.generate_signals(wc, high=wh, low=wl)
        entries = entries.iloc[warmup_len:].copy()
        exits = exits.iloc[warmup_len:].copy()
        entries.index = close.index
        exits.index = close.index
        all_entries.append(entries)
        all_exits.append(exits)

    combined_entries = combine_signals(all_entries)
    combined_exits = combine_signals(all_exits)
    combined_entries = combined_entries.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
    combined_exits = combined_exits.shift(1).infer_objects(copy=False).fillna(False).astype(bool)

    pf = vbt.Portfolio.from_signals(
        close, combined_entries, combined_exits,
        init_cash=init_cash, fees=fees, slippage=slippage, freq=freq,
    )
    return compute_metrics(pf, freq, year_freq)


# ---------------------------------------------------------------------------
# Monte Carlo simulation
# ---------------------------------------------------------------------------


def run_monte_carlo_single(
    indicator_names: List[str],
    all_params: Dict[str, dict],
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    warmup_close: pd.Series,
    warmup_high: pd.Series,
    warmup_low: pd.Series,
    freq: str,
    year_freq: str,
    init_cash: float,
    fees: float,
    slippage: float,
    n_simulations: int = 1000,
    duration_days: int = 252,
) -> List[dict]:
    """Run Monte Carlo simulation for one strategy.

    Random start points within the data, each running for duration_days forward.
    """
    max_start = len(close) - duration_days
    if max_start < 60:
        logger.warning("Insufficient data for Monte Carlo simulation")
        return []

    results = []
    for sim in range(n_simulations):
        start_idx = np.random.randint(0, max_start)
        end_idx = start_idx + duration_days
        slice_close = close.iloc[start_idx:end_idx]
        slice_high = high.iloc[start_idx:end_idx]
        slice_low = low.iloc[start_idx:end_idx]

        if len(slice_close) < 60:
            continue

        try:
            metrics = _backtest_strategy_on_data(
                indicator_names, all_params,
                slice_close, slice_high, slice_low,
                warmup_close, warmup_high, warmup_low,
                freq, year_freq, init_cash, fees, slippage,
            )
            total_return = metrics.get("total_return", 0.0)
            pnl_pct = total_return * 100 if total_return else 0.0
            results.append({
                "sim": sim + 1,
                "start_date": str(slice_close.index[0].date()),
                "pnl_pct": pnl_pct,
                "broke_even": total_return >= 0 if total_return is not None else False,
                "sharpe": metrics.get("sharpe_ratio", np.nan),
            })
        except Exception:
            continue

    return results


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_stress_test(
    top10: List[dict],
    all_best_params: Dict[str, dict],
    backtest_config: dict,
    data: dict,
    output_dir: str = "output/stress_test",
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run stress tests across regimes and Monte Carlo.

    Returns:
        Tuple of (regime_results DataFrame, monte_carlo DataFrame).
    """
    out = Path(output_dir)
    regime_path = out / "regime_results.parquet"
    mc_path = out / "monte_carlo.parquet"

    if regime_path.exists() and mc_path.exists() and not force:
        logger.info("Stress test: loading cached results")
        return pd.read_parquet(regime_path), pd.read_parquet(mc_path)

    out.mkdir(parents=True, exist_ok=True)
    ticker = backtest_config["ticker"]
    regimes = backtest_config.get("regimes", {})
    mc_config = backtest_config.get("monte_carlo", {})

    # Regime testing
    regime_rows = []
    for strategy in top10:
        ind_names = strategy["indicator_names"]
        combo_name = strategy["combo_name"]

        for regime_name, regime_dates in regimes.items():
            logger.info(f"  Stress testing {combo_name} on {regime_name}")
            regime_data = download_regime_data(
                ticker, regime_dates["start"], regime_dates["end"]
            )
            if regime_data is None:
                logger.warning(f"    No data for {regime_name} — skipping")
                continue

            try:
                metrics = _backtest_strategy_on_data(
                    ind_names, all_best_params,
                    regime_data["close"], regime_data["high"], regime_data["low"],
                    data["warmup_close"], data["warmup_high"], data["warmup_low"],
                    regime_data["freq"], regime_data["year_freq"],
                    backtest_config["init_cash"], backtest_config["fees"],
                    backtest_config["slippage"],
                )
                row = {
                    "combo_name": combo_name,
                    "regime": regime_name,
                    **{f"regime_{k}": v for k, v in metrics.items()},
                }
                regime_rows.append(row)
            except Exception as e:
                logger.debug(f"    {combo_name} on {regime_name} failed: {e}")

    regime_df = pd.DataFrame(regime_rows) if regime_rows else pd.DataFrame()
    if not regime_df.empty:
        regime_df.to_parquet(regime_path)

    # Monte Carlo on most recent regime (or full OOS data)
    mc_regime = None
    for rname in reversed(list(regimes.keys())):
        rd = download_regime_data(ticker, regimes[rname]["start"], regimes[rname]["end"])
        if rd is not None and len(rd["close"]) >= mc_config.get("duration_days", 252) + 60:
            mc_regime = rd
            mc_regime_name = rname
            break

    mc_results = []
    if mc_regime is not None and top10:
        best_strategy = top10[0]  # #1 by IS Sharpe
        logger.info(f"Monte Carlo: {best_strategy['combo_name']} on {mc_regime_name}")
        mc_results = run_monte_carlo_single(
            best_strategy["indicator_names"],
            all_best_params,
            mc_regime["close"], mc_regime["high"], mc_regime["low"],
            data["warmup_close"], data["warmup_high"], data["warmup_low"],
            mc_regime["freq"], mc_regime["year_freq"],
            backtest_config["init_cash"], backtest_config["fees"],
            backtest_config["slippage"],
            n_simulations=mc_config.get("n_simulations", 1000),
            duration_days=mc_config.get("duration_days", 252),
        )

    mc_df = pd.DataFrame(mc_results) if mc_results else pd.DataFrame()
    if not mc_df.empty:
        mc_df.to_parquet(mc_path)

    return regime_df, mc_df
