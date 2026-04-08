# Trend-Following Backtest Engine — Design Spec

## Overview

A modular pipeline that automates the full trend-following strategy research workflow: grid search each indicator individually, perform sensitivity/stability analysis, ensemble indicators in pairs and triples, stress test winners across market regimes, and produce a self-contained HTML report.

**Target:** single configurable ticker (e.g., TQQQ).

## Decisions

| Question | Answer |
|----------|--------|
| Ticker scope | Single configurable ticker |
| Ensemble signal logic | OR (enter when ANY indicator fires) |
| DoF classification | YAML tag per indicator (`degrees_of_freedom: low\|high`) |
| Regime definitions | User-configurable in YAML |
| Output format | Self-contained HTML report |
| Backtest settings | Configurable via `config/backtest.yaml` |
| Top 10 selection | By IS Sharpe (not OOS) |

## Project Structure

```
trend-following/
├── config/
│   ├── indicators.yaml          # existing — add degrees_of_freedom tag
│   └── backtest.yaml            # NEW — ticker, cash, fees, split, regimes
├── indicators/                  # existing — unchanged
│   ├── base.py
│   ├── triple_ema.py, kama.py, ... (11 indicators)
│   ├── utils.py
│   └── __init__.py
├── pipeline/                    # NEW
│   ├── __init__.py
│   ├── runner.py                # orchestrator: loads config, runs stages in order
│   ├── data_loader.py           # download + prepare price data (yfinance)
│   ├── grid_search.py           # Stage 1: per-indicator grid search
│   ├── sensitivity.py           # Stage 2: sensitivity + stability scoring
│   ├── ensemble.py              # Stage 3: combine indicators in pairs/triples
│   ├── stress_test.py           # Stage 4: regime + Monte Carlo testing
│   ├── metrics.py               # shared metrics computation (full suite)
│   └── report.py                # Stage 5: HTML report generation
├── output/                      # created at runtime
│   ├── grid_search/             # Parquet per indicator
│   ├── sensitivity/             # Parquet + best params JSON
│   ├── ensemble/                # Parquet for combo results
│   ├── stress_test/             # Parquet for regime results
│   └── report.html              # final output
```

## Config Files

### `config/backtest.yaml`

```yaml
ticker: TQQQ
start_date: "2018-01-01"
train_ratio: 0.60
init_cash: 100000
fees: 0.0005
slippage: 0.0005
min_trades_per_year: 2

regimes:
  dotcom_bubble:
    start: "1997-01-01"
    end: "2003-12-31"
  housing_crisis:
    start: "2005-01-01"
    end: "2009-12-31"
  post_2018:
    start: "2018-01-01"
    end: "2023-12-31"
  oos_recent:
    start: "2024-01-01"
    end: "today"

monte_carlo:
  n_simulations: 1000
  duration_days: 252
```

### `indicators.yaml` changes

Add `degrees_of_freedom: low|high` to each indicator. Example:

```yaml
indicators:
  triple_ema:
    degrees_of_freedom: low
    parameters: ...  # unchanged

  kama:
    degrees_of_freedom: high
    parameters: ...  # unchanged
```

Classification:
- **Low DoF:** triple_ema, macd, donchian, bbands, trix, rsi_ma, stc
- **High DoF:** kama, alma, aroon, supertrend

## Stage 1: Grid Search (`grid_search.py`)

For each indicator in `indicators.yaml`:

1. Load data via `data_loader.py` — download ticker, split into train/val using `train_ratio`.
2. **Warmup period:** download data starting `warmup_bars` before `start_date` (where `warmup_bars` = max parameter value in the indicator's grid, e.g., 300 for TEMA's ema3). Compute indicators on the full series including warmup, then slice signals to start at `start_date` so no NaN values leak into train/val.
3. Generate parameter grid — call `indicator.get_parameter_grid(yaml_config)` (already implemented).
4. Backtest every combo on train set:
   - `indicator.set_params(params)` then `indicator.generate_signals(warmup_plus_train_close)` — signals computed on warmup+train, then sliced to train range only
   - Shift signals by 1 bar (lookahead fix)
   - `vbt.Portfolio.from_signals()` with config fees/slippage/cash
   - Compute full metrics via `metrics.py`
5. Filter — drop combos with trades/year < `min_trades_per_year`.
6. Save — `output/grid_search/{indicator_name}.parquet`.

**Batching:** for large grids (5000+ combos), process in batches of ~1000. Pre-compute shared intermediate values where possible (e.g., all unique EMA periods at once via `vbt.MA.run` with multiple windows).

## Stage 2: Sensitivity Analysis (`sensitivity.py`)

Branches based on `degrees_of_freedom` tag.

### Low DoF path (TEMA, MACD, etc.):

1. Load grid search results from parquet.
2. Pick best by IS Sharpe.
3. Sensitivity curves — vary each parameter +/-15 around best (hold others fixed), evaluate IS and OOS. For each parameter value: (is_sharpe, oos_sharpe, is_return, oos_return, is_maxdd, oos_maxdd). Compute `is_sharpe_delta` = (is_sharpe - base_is_sharpe) / |base_is_sharpe| * 100 for each variation.
4. **Sensitivity classification per parameter** (from TEMA notebook):
   - Compute `max_delta` = max absolute IS Sharpe delta % across the +/-15 range for that parameter.
   - **LOW sensitivity:** `max_delta <= 20%` — parameter is robust, small changes don't meaningfully affect Sharpe.
   - **MEDIUM sensitivity:** `20% < max_delta <= 40%` — parameter matters but isn't fragile.
   - **HIGH sensitivity:** `max_delta > 40%` — parameter is fragile, strategy is curve-fitted around this value.
   - Color coding in bar charts: green (delta > 0, < 10%), light green (0-10%), orange (0 to -10%), red (< -10%).
5. **Sensitivity filter:** if ANY parameter is classified HIGH, flag a warning. The winner selection still proceeds but the report marks this indicator as potentially overfit.
6. OOS validation of top 5 by IS Sharpe — run each on val set, compute full metrics, IS vs OOS comparison.
7. Select winner — best OOS Sharpe among top 5.
8. Save — `output/sensitivity/{indicator}.parquet` + `output/sensitivity/{indicator}_best.json` (includes per-parameter sensitivity classification and max_delta).

### High DoF path (KAMA, ALMA, etc.):

1. Load grid search results.
2. Compute OOS metrics for every param combo on val set.
3. Neighbor stability scoring:
   - Normalize param vectors to [0,1].
   - Pairwise distance matrix (`scipy.spatial.distance.cdist`).
   - For each combo: 10 nearest neighbors, std of OOS Sharpe across neighbors.
4. Filter — IS Sharpe > 1.0.
5. Select winner — minimum OOS neighbor std (most stable).
6. Save — same format, plus neighbor analysis data.

### Output contract (`{indicator}_best.json`):

```json
{
  "indicator": "kama",
  "params": {"fast_period": 3, "slow_period": 30, "er_period": 10, "use_median": false},
  "degrees_of_freedom": "high",
  "is_sharpe": 1.05,
  "oos_sharpe": 0.92,
  "oos_neighbor_std": 0.056,
  "selection_method": "min_oos_neighbor_std"
}
```

## Stage 3: Ensemble (`ensemble.py`)

1. Load all `output/sensitivity/{indicator}_best.json` — winning params per indicator.
2. Generate valid combos using existing `filter_valid_combos()`:
   - All valid pairs (~53 after exclusions)
   - All valid triples (~155 after exclusions)
3. For each combo, on both train and val sets:
   - Instantiate each indicator with its best params.
   - `generate_signals()` for each.
   - Combine with OR logic: `entries = entries_A | entries_B [| entries_C]`, same for exits.
   - Shift by 1 bar, `vbt.Portfolio.from_signals()`, compute full metrics.
4. Include solo indicators — each indicator alone with best params, for equal-footing comparison.
5. Rank all strategies (singles + pairs + triples) by IS Sharpe.
6. Top 10 by IS Sharpe advance to Stage 4.
7. Save — `output/ensemble/results.parquet` + `output/ensemble/top10.json`.

Expected scale: ~11 singles + ~53 pairs + ~155 triples = ~219 strategies, each needing 2 backtests (train + val).

## Stage 4: Stress Test (`stress_test.py`)

1. Load `output/ensemble/top10.json`.
2. For each regime in `backtest.yaml`:
   - Download data for that date range (skip if ticker has no data).
   - Auto-detect calendar: bars/year > 330 = crypto (365), else stock (252).
   - For each of the 10 strategies: generate signals, backtest, compute full metrics.
3. Monte Carlo simulation (on most recent regime):
   - `n_simulations` random start points.
   - Each runs strategy for `duration_days` forward.
   - Track: final value, PnL %, break-even probability.
4. **No re-ranking.** The top strategy remains the #1 by IS Sharpe from Stage 3. Stress test results are purely diagnostic — they show the user how each strategy performs across regimes but do not change the selection.
5. Save:
   - `output/stress_test/regime_results.parquet`
   - `output/stress_test/monte_carlo.parquet`

## Stage 5: HTML Report (`report.py`)

Self-contained HTML with embedded base64 PNG charts from matplotlib. No external dependencies.

### Report sections:

**1. Executive Summary**
- Ticker, date range, config summary.
- Best overall strategy (by IS Sharpe from ensemble ranking): indicator name(s), params, key metrics.
- Quick comparison: best single vs best pair vs best triple.

**2. Top 10 Strategies Table**

| Strategy / Parameters | IS Sharpe | OOS Sharpe | Degradation (%) |
|-|-|-|-|
| triple_ema(7,93,152) | 1.82 | 1.14 | -37.4% |
| ... | ... | ... | ... |

Sorted by IS Sharpe. Degradation = (OOS Sharpe - IS Sharpe) / |IS Sharpe| * 100.

**3. Top Strategy Deep Dive**

**3a. IS vs OOS vs Buy & Hold table:**

| Metric | IS (date range) | OOS (date range) | B&H (IS) | B&H (OOS) | Strategy Degradation (%) |
|-|-|-|-|-|-|
| Sharpe Ratio | | | | | (computed) |
| Sortino Ratio | | | | | (computed) |
| Calmar Ratio | | | | | (computed) |
| Ann. Return | | | | | |
| Total Return | | | | | |
| Max Drawdown | | | | | |
| Win Rate | | | | | |
| Profit Factor | | | | | |
| Total Trades | | | | | |
| Win/Loss Ratio | | | | | |
| Duration Ratio | | | | | |
| Avg Duration (days) | | | | | |
| Avg Win Duration | | | | | |
| Avg Loss Duration | | | | | |
| Tail Ratio | | | | | |
| Skewness | | | | | |
| Max Consec. Losses | | | | | |
| Recovery Factor | | | | | |
| Time in Market (%) | | | | | |
| Health Score | | | | | |

Strategy Degradation (%) = (OOS - IS) / |IS| * 100. Only computed for Sharpe, Sortino, and Calmar ratios — the three risk-adjusted metrics where IS-to-OOS degradation signals overfitting.

**3b. Top Strategy Charts** (matching TEMA notebook Cells 15-16):

- **Price + Indicator Lines + Signals** — full sample close price with indicator overlays, buy (green ^) / sell (red v) markers.
- **Equity Curves** — Train (blue), Validation (orange), Full Sample (black), vertical red dashed line at train/val split.
- **Rolling Sharpe** — dynamic window, horizontal reference lines at 0, 0.5, 1.0.
- **Drawdowns** — cumulative returns with peak overlay + underwater chart below.

**4. Full Period: Strategy vs Buy & Hold (date range)**

| Metric | Strategy | Buy & Hold | Difference (%) |
|-|-|-|-|
| Sharpe Ratio | | | |
| Sortino Ratio | | | |
| Calmar Ratio | | | |
| Ann. Return | | | |
| Total Return | | | |
| Max Drawdown | | | |
| Win Rate | | | |
| Profit Factor | | | |
| Total Trades | | | |

**5. Per-Indicator Grid Search Results**
- Top 5 per indicator table (IS metrics).
- Sharpe distribution histograms across the grid.

**6. Sensitivity Analysis**
- Low-DoF: IS vs OOS Sharpe heatmaps as each param varies.
- High-DoF: neighbor stability plots (OOS Sharpe, vol, winrate, trades across 10-NN).

**7. Ensemble Rankings**
- Full ranking table: all singles, pairs, triples sorted by IS Sharpe.
- IS vs OOS Sharpe scatter plot.

**8. Stress Test Results**
- Regime comparison heatmap: top 10 x regimes, colored by Sharpe.
- Per-strategy equity curves across regimes.
- Monte Carlo histogram: PnL distribution + break-even probability.
- Rolling Sharpe + underwater chart for best strategy.

**9. Appendix**
- Full config dump (both YAML files).
- Methodology notes (train/val split, lookahead fix, fee assumptions).

## Metrics Suite (`metrics.py`)

Single function: `compute_metrics(portfolio, freq, year_freq) -> dict`

All extracted from the `vbt.Portfolio` object:

**Return metrics:** total_return, annualized_return, total_profit.

**Risk-adjusted:** sharpe_ratio, sortino_ratio, calmar_ratio, omega_ratio, information_ratio, tail_ratio, deflated_sharpe_ratio.

**Risk:** max_drawdown, volatility, ulcer_index.

**Trade performance:** win_rate, total_trades, trades_per_year, avg_trade_duration, expectancy, profit_factor, sqn.

**Win/loss analysis:** payoff_ratio, largest_win, largest_loss, avg_win_amount, avg_loss_amount, winning_streak, losing_streak, win_loss_ratio, avg_win_duration, avg_loss_duration, duration_ratio, max_consec_losses.

**Additional:** recovery_factor, gain_to_pain_ratio, serenity_index, skewness, time_in_market_pct, health_score.

**Health Score** is a composite: `health_score = 0.3 * norm_sharpe + 0.2 * norm_sortino + 0.2 * (1 - norm_maxdd) + 0.15 * norm_winrate + 0.15 * norm_profit_factor`, where each component is min-max normalized to [0, 1] across the grid. Provides a single summary number for quick comparison.

## Dependencies

All already used in the notebooks:
- vectorbt, yfinance, pandas, numpy, scipy, matplotlib
- No new dependencies needed (HTML templating via f-strings)

## Running the Pipeline

```bash
python -m pipeline.runner
# or
python -m pipeline.runner --config config/backtest.yaml
```

Stages run sequentially. Each stage checks for existing output and skips if parquet files are present (rerun with `--force` to override).
