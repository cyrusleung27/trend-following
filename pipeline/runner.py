"""Pipeline orchestrator — runs all stages sequentially."""

from __future__ import annotations

import argparse
import logging
import sys

from pipeline.data_loader import load_config, load_indicator_config, prepare_data
from pipeline.grid_search import run_grid_search
from pipeline.sensitivity import run_sensitivity
from pipeline.ensemble import run_ensemble
from pipeline.stress_test import run_stress_test
from pipeline.report import generate_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(config_path: str = "config/backtest.yaml", force: bool = False):
    """Run the full backtest pipeline."""

    # Load configs
    logger.info("Loading configuration...")
    backtest_config = load_config(config_path)
    indicator_configs = load_indicator_config("config/indicators.yaml")

    # Prepare data
    logger.info(f"Downloading {backtest_config['ticker']} data...")
    data = prepare_data(backtest_config, warmup_bars=300)
    logger.info(
        f"Data ready: train={data['train_close'].index[0].date()} to "
        f"{data['train_close'].index[-1].date()} | "
        f"val={data['val_close'].index[0].date()} to "
        f"{data['val_close'].index[-1].date()}"
    )

    # Stage 1: Grid Search
    logger.info("=" * 60)
    logger.info("STAGE 1: Grid Search")
    logger.info("=" * 60)
    grid_search_results = run_grid_search(
        backtest_config, indicator_configs, data, force=force,
    )
    total_combos = sum(len(df) for df in grid_search_results.values())
    logger.info(f"Grid search complete: {total_combos} total valid combos across {len(grid_search_results)} indicators")

    # Stage 2: Sensitivity Analysis
    logger.info("=" * 60)
    logger.info("STAGE 2: Sensitivity Analysis")
    logger.info("=" * 60)
    sensitivity_results = run_sensitivity(
        grid_search_results, indicator_configs, data, backtest_config, force=force,
    )
    logger.info(f"Sensitivity complete: {len(sensitivity_results)} indicators analyzed")

    # Stage 3: Ensemble
    logger.info("=" * 60)
    logger.info("STAGE 3: Ensemble")
    logger.info("=" * 60)
    ensemble_df, top10 = run_ensemble(
        sensitivity_results, data, backtest_config, force=force,
    )
    if top10:
        logger.info(f"Best strategy: {top10[0]['combo_name']} (IS Sharpe: {top10[0]['is_sharpe']:.3f})")

    # Stage 4: Stress Test
    logger.info("=" * 60)
    logger.info("STAGE 4: Stress Test")
    logger.info("=" * 60)
    regime_df, mc_df = run_stress_test(
        top10, sensitivity_results, backtest_config, data, force=force,
    )
    logger.info(f"Stress test complete: {len(regime_df)} regime results, {len(mc_df)} MC simulations")

    # Stage 5: Report
    logger.info("=" * 60)
    logger.info("STAGE 5: HTML Report")
    logger.info("=" * 60)
    output_path = generate_report(
        backtest_config=backtest_config,
        indicator_configs=indicator_configs,
        data=data,
        grid_search_results=grid_search_results,
        sensitivity_results=sensitivity_results,
        ensemble_df=ensemble_df,
        top10=top10,
        regime_df=regime_df,
        mc_df=mc_df,
        all_best_params=sensitivity_results,
    )
    logger.info(f"Report saved to {output_path}")
    logger.info("Pipeline complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the trend-following backtest pipeline.")
    parser.add_argument("--config", default="config/backtest.yaml", help="Path to backtest config")
    parser.add_argument("--force", action="store_true", help="Force rerun all stages (ignore cache)")
    args = parser.parse_args()
    main(config_path=args.config, force=args.force)
