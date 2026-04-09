# Trend-Following Backtest System — User Manual

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Configuring Your Ticker](#2-configuring-your-ticker)
3. [Running the Pipeline](#3-running-the-pipeline)
4. [Finding the Output Report](#4-finding-the-output-report)
5. [Understanding the Report](#5-understanding-the-report)
6. [Codebase Overview](#6-codebase-overview)

---

## 1. Quick Start

```bash
# From the repo root
python -m pipeline.runner
```

That's it. The pipeline downloads data, runs all 5 stages, and saves a self-contained HTML dashboard to `output/report.html`.

---

## 2. Configuring Your Ticker

Edit [config/backtest.yaml](config/backtest.yaml):

```yaml
ticker: TQQQ          # <-- change this to any Yahoo Finance symbol
start_date: "2018-01-01"
train_ratio: 0.60     # 60% in-sample, 40% out-of-sample
init_cash: 100000
fees: 0.0005          # 0.05% per trade
slippage: 0.0005
min_trades_per_year: 2
```

**Supported ticker formats** (anything `yfinance` accepts):

| Asset class | Examples |
|---|---|
| US stocks / ETFs | `SPY`, `AAPL`, `TQQQ` |
| Crypto | `BTC-USD`, `ETH-USD` |
| Forex | `EURUSD=X` |
| Futures | `GC=F` (Gold), `CL=F` (Crude Oil) |

The system auto-detects trading days per year: **252 for stocks/ETFs**, **365 for crypto**.

### Optional: tune stress-test regimes

The `regimes` block in `backtest.yaml` defines historical periods for regime stress-testing. Modify dates or add new regimes as needed:

```yaml
regimes:
  my_custom_period:
    start: "2020-01-01"
    end: "2021-12-31"
```

---

## 3. Running the Pipeline

### Standard run

```bash
python -m pipeline.runner
```

### Custom config path

```bash
python -m pipeline.runner --config path/to/my_config.yaml
```

### Force re-run (ignore cached stage results)

```bash
python -m pipeline.runner --force
```

Use `--force` whenever you change `backtest.yaml` or `indicators.yaml`, or want fresh results after a new trading day.

### What happens during a run

The pipeline executes 5 sequential stages and logs progress to the terminal:

```
Stage 1 — Grid Search       ~minutes (parameter sweep per indicator)
Stage 2 — Sensitivity       ~seconds (robustness filter)
Stage 3 — Ensemble          ~minutes (multi-indicator combo ranking)
Stage 4 — Stress Test       ~seconds (regime + Monte Carlo)
Stage 5 — HTML Report       ~seconds (writes output/report.html)
```

Intermediate results are cached in `output/` so re-runs only redo changed stages (unless `--force` is passed).

---

## 4. Finding the Output Report

After a successful run the final line of the log will read:

```
Report saved to output/report.html
Pipeline complete!
```

Open the file directly in any browser:

```bash
open output/report.html          # macOS
xdg-open output/report.html      # Linux
start output/report.html         # Windows
```

### Intermediate / cached outputs

All stage outputs are also saved for inspection or debugging:

| Path | Contents |
|---|---|
| `output/report.html` | **Main dashboard** — single self-contained HTML file |
| `output/grid_search/<indicator>.parquet` | Per-indicator grid search results (all combos) |
| `output/sensitivity/<indicator>_best.json` | Best robust params per indicator |
| `output/ensemble/results.parquet` | Full ensemble rankings table |
| `output/ensemble/top10.json` | Top 10 strategies with IS/OOS Sharpe |
| `output/stress_test/regime_results.parquet` | Sharpe per regime per strategy |
| `output/stress_test/monte_carlo.parquet` | Monte Carlo simulation outcomes |

---

## 5. Understanding the Report

The HTML report has 9 sections:

| Section | What it shows |
|---|---|
| **1. Executive Summary** | Ticker, date range, train ratio, best strategy at a glance |
| **2. Top 10 Strategies** | Ranked by in-sample Sharpe with OOS Sharpe and degradation % |
| **3. Top Strategy Deep Dive** | 20-metric IS vs OOS vs Buy & Hold comparison table |
| **3 (charts)** | Price+signals, equity curves (train/val/full), rolling Sharpe, drawdown |
| **4. Full Period vs B&H** | Strategy vs Buy & Hold over the entire date range |
| **5. Grid Search Results** | Top-5 combos and Sharpe histogram for each indicator |
| **6. Sensitivity Analysis** | Per-parameter LOW/MEDIUM/HIGH sensitivity classification |
| **7. Ensemble Rankings** | Top 30 multi-indicator combinations |
| **8. Stress Test** | Regime Sharpe comparison + Monte Carlo PnL distribution |
| **9. Appendix** | Full backtest config dump |

**Key numbers to focus on:**

- **OOS Sharpe > 0.5** — strategy generalises out-of-sample
- **Degradation < 30%** — IS performance transfers to OOS
- **Sensitivity = LOW** — parameters are robust, not over-fit
- **Monte Carlo break-even prob > 60%** — positive expectancy under randomised trade ordering

---

## 6. Codebase Overview

```
trend-following/
├── config/
│   ├── backtest.yaml          Main config: ticker, dates, costs, regimes
│   └── indicators.yaml        Parameter search grids for all 11 indicators
│
├── indicators/                Indicator library
│   ├── base.py                BaseIndicator interface (generate_signals)
│   ├── triple_ema.py          Triple EMA crossover
│   ├── kama.py                Kaufman Adaptive MA
│   ├── supertrend.py          SuperTrend ATR-based trend
│   ├── macd.py                MACD signal crossover
│   ├── donchian.py            Donchian channel breakout
│   ├── aroon.py               Aroon oscillator
│   ├── bbands.py              Bollinger Bands breakout
│   ├── trix.py                Triple smoothed EMA momentum
│   ├── alma.py                Arnaud Legoux MA
│   ├── rsi_ma.py              RSI + Moving Average combo
│   ├── stc.py                 Schaff Trend Cycle
│   └── __init__.py            INDICATOR_REGISTRY dict
│
├── pipeline/                  5-stage backtest engine
│   ├── runner.py              Entry point — orchestrates all stages
│   ├── data_loader.py         Stage 0: yfinance download + train/val split
│   ├── grid_search.py         Stage 1: parameter sweep on training data
│   ├── sensitivity.py         Stage 2: robustness filter (Low/High DoF paths)
│   ├── ensemble.py            Stage 3: multi-indicator combination ranking
│   ├── stress_test.py         Stage 4: regime backtests + Monte Carlo
│   ├── report.py              Stage 5: self-contained HTML generation
│   └── metrics.py             Shared metrics: Sharpe, Sortino, Calmar, etc.
│
├── tests/                     pytest unit + integration tests
│   └── test_integration.py    Full pipeline smoke test
│
└── output/                    Generated at runtime (git-ignored)
    ├── report.html            ← Main dashboard
    ├── grid_search/
    ├── sensitivity/
    ├── ensemble/
    └── stress_test/
```

### Pipeline data flow

```
backtest.yaml + indicators.yaml
        │
        ▼
data_loader.py  →  warmup | train (60%) | val (40%) splits
        │
        ▼
grid_search.py  →  per-indicator: all param combos, IS Sharpe ranked
        │
        ▼
sensitivity.py  →  per-indicator: best robust params (Low/High DoF strategy)
        │
        ▼
ensemble.py     →  all 1–3 indicator combinations, IS+OOS ranked, Top 10
        │
        ▼
stress_test.py  →  regime backtests + 1 000 Monte Carlo simulations
        │
        ▼
report.py       →  output/report.html
```

### Adding a new indicator

1. Create `indicators/my_indicator.py` inheriting from `BaseIndicator` and implement `generate_signals(close, high, low) -> (entries, exits)`.
2. Register it in `indicators/__init__.py`: `INDICATOR_REGISTRY["my_indicator"] = MyIndicator`.
3. Add a parameter block to `config/indicators.yaml` with `degrees_of_freedom: low` or `high`.
4. Re-run the pipeline.

### Key design decisions

- **Low-DoF indicators** (TEMA, MACD, etc.) use IS Sharpe selection + ±variation sensitivity sweep.
- **High-DoF indicators** (KAMA, SuperTrend, ALMA, Aroon) use OOS-on-every-combo + k-nearest-neighbour robustness scoring to avoid over-fitting.
- All chart images are base64-embedded in the HTML so the report is fully portable — no external dependencies.
- Stage caching via Parquet/JSON means partial re-runs are fast after the first full run.
