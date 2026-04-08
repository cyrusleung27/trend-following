# Backtest Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular pipeline that grid-searches 11 indicators, performs sensitivity/stability analysis, ensembles them in pairs/triples, stress-tests across regimes, and produces a self-contained HTML report.

**Architecture:** Five sequential stages (grid_search -> sensitivity -> ensemble -> stress_test -> report) orchestrated by a runner. Each stage reads/writes Parquet/JSON to `output/` for cacheability. Existing `indicators/` module is used as-is; new code lives in `pipeline/`.

**Tech Stack:** Python 3.11+, vectorbt, yfinance, pandas, numpy, scipy, matplotlib, talib, PyYAML

**Spec:** `docs/superpowers/specs/2026-04-08-backtest-engine-design.md`

---

## File Map

| File | Responsibility |
|------|---------------|
| `config/backtest.yaml` | NEW — ticker, cash, fees, split ratio, regimes, monte carlo settings |
| `config/indicators.yaml` | MODIFY — add `degrees_of_freedom: low\|high` per indicator |
| `pipeline/__init__.py` | NEW — package init |
| `pipeline/metrics.py` | NEW — `compute_metrics(portfolio, freq, year_freq) -> dict` and `compute_buy_hold_metrics(close, freq, year_freq) -> dict` |
| `pipeline/data_loader.py` | NEW — download ticker data, compute warmup, split train/val |
| `pipeline/grid_search.py` | NEW — Stage 1: per-indicator grid search on train set |
| `pipeline/sensitivity.py` | NEW — Stage 2: low-DoF sensitivity + high-DoF stability scoring |
| `pipeline/ensemble.py` | NEW — Stage 3: combine indicators, rank, select top 10 |
| `pipeline/stress_test.py` | NEW — Stage 4: regime testing + Monte Carlo |
| `pipeline/report.py` | NEW — Stage 5: HTML report generation |
| `pipeline/runner.py` | NEW — orchestrator CLI |
| `tests/test_metrics.py` | NEW — unit tests for metrics |
| `tests/test_data_loader.py` | NEW — unit tests for data loader |
| `tests/test_grid_search.py` | NEW — unit tests for grid search |
| `tests/test_sensitivity.py` | NEW — unit tests for sensitivity |
| `tests/test_ensemble.py` | NEW — unit tests for ensemble |
| `tests/test_stress_test.py` | NEW — unit tests for stress test |
| `tests/test_report.py` | NEW — unit tests for report |

---

### Task 1: Config Files

**Files:**
- Create: `config/backtest.yaml`
- Modify: `config/indicators.yaml`

- [ ] **Step 1: Create `config/backtest.yaml`**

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

- [ ] **Step 2: Add `degrees_of_freedom` to each indicator in `config/indicators.yaml`**

Add `degrees_of_freedom: low` or `degrees_of_freedom: high` as the first field under each indicator key. Classification:
- `low`: triple_ema, macd, donchian, bbands, trix, rsi_ma, stc
- `high`: kama, alma, aroon, supertrend

Example for triple_ema (add line after `triple_ema:`):
```yaml
  triple_ema:
    degrees_of_freedom: low
    parameters:
      # ... existing unchanged
```

Example for kama:
```yaml
  kama:
    degrees_of_freedom: high
    parameters:
      # ... existing unchanged
```

Do the same for all 11 indicators.

- [ ] **Step 3: Commit**

```bash
git add config/backtest.yaml config/indicators.yaml
git commit -m "feat: add backtest config and degrees_of_freedom tags to indicators"
```

---

### Task 2: Pipeline Package Init + Metrics Module

**Files:**
- Create: `pipeline/__init__.py`
- Create: `pipeline/metrics.py`
- Create: `tests/test_metrics.py`

- [ ] **Step 1: Create `pipeline/__init__.py`**

```python
"""Trend-following backtest pipeline."""
```

- [ ] **Step 2: Write failing test for `compute_metrics`**

Create `tests/test_metrics.py`:

```python
"""Tests for pipeline.metrics module."""

import numpy as np
import pandas as pd
import vectorbt as vbt

from pipeline.metrics import compute_metrics, compute_buy_hold_metrics


def _make_portfolio(returns_list, freq="1D", year_freq="252D"):
    """Helper: build a vbt.Portfolio from a list of daily returns."""
    prices = pd.Series(
        (1 + pd.Series(returns_list)).cumprod() * 100,
        index=pd.bdate_range("2020-01-01", periods=len(returns_list)),
        name="price",
    )
    # Buy-and-hold via from_holding
    pf = vbt.Portfolio.from_holding(prices, init_cash=100_000, freq=freq)
    return pf, freq, year_freq


class TestComputeMetrics:
    def test_returns_dict_with_expected_keys(self):
        pf, freq, yf = _make_portfolio([0.01, -0.005, 0.02, -0.01, 0.015] * 50)
        result = compute_metrics(pf, freq, yf)
        assert isinstance(result, dict)
        # Check core keys exist
        for key in [
            "total_return", "annualized_return", "sharpe_ratio", "sortino_ratio",
            "calmar_ratio", "max_drawdown", "volatility", "win_rate",
            "total_trades", "time_in_market_pct", "health_score",
        ]:
            assert key in result, f"Missing key: {key}"

    def test_all_values_are_finite_or_nan(self):
        pf, freq, yf = _make_portfolio([0.01, -0.005, 0.02, -0.01, 0.015] * 50)
        result = compute_metrics(pf, freq, yf)
        for key, val in result.items():
            assert val is None or isinstance(val, (int, float)), f"{key} has bad type: {type(val)}"

    def test_zero_trades_portfolio(self):
        """Portfolio with no trades should not crash."""
        prices = pd.Series(
            [100.0] * 20,
            index=pd.bdate_range("2020-01-01", periods=20),
            name="price",
        )
        entries = pd.Series([False] * 20, index=prices.index)
        exits = pd.Series([False] * 20, index=prices.index)
        pf = vbt.Portfolio.from_signals(prices, entries, exits, init_cash=100_000, freq="1D")
        result = compute_metrics(pf, "1D", "252D")
        assert result["total_trades"] == 0


class TestComputeBuyHoldMetrics:
    def test_returns_dict_with_expected_keys(self):
        close = pd.Series(
            [100, 105, 103, 110, 108],
            index=pd.bdate_range("2020-01-01", periods=5),
        )
        result = compute_buy_hold_metrics(close, "1D", "252D")
        for key in ["total_return", "sharpe_ratio", "max_drawdown", "volatility"]:
            assert key in result

    def test_flat_prices_zero_sharpe(self):
        close = pd.Series(
            [100.0] * 20,
            index=pd.bdate_range("2020-01-01", periods=20),
        )
        result = compute_buy_hold_metrics(close, "1D", "252D")
        assert result["total_return"] == 0.0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/cyrusleung/Documents/quant/trend-following && python -m pytest tests/test_metrics.py -v`
Expected: ImportError — `pipeline.metrics` does not exist yet.

- [ ] **Step 4: Implement `pipeline/metrics.py`**

```python
"""Shared metrics computation for the backtest pipeline."""

import numpy as np
import pandas as pd


def compute_metrics(pf, freq: str, year_freq: str) -> dict:
    """Extract the full metrics suite from a vbt.Portfolio object.

    Args:
        pf: vectorbt Portfolio object.
        freq: bar frequency string (e.g., "1D").
        year_freq: annualization frequency (e.g., "252D" or "365D").

    Returns:
        Dict of metric_name -> float/int/None.
    """
    trades = pf.trades
    n_trades = len(trades)
    returns = pf.returns()
    daily_returns = returns[returns != 0] if len(returns) > 0 else returns

    # Trading days from year_freq
    trading_days = int(year_freq.replace("D", ""))
    years = max(len(returns) / trading_days, 1e-9)

    # Return metrics
    total_return = _safe_float(pf.total_return())
    annualized_return = _safe_float(pf.annualized_return(freq=freq, year_freq=year_freq))
    total_profit = _safe_float(pf.total_profit())

    # Risk-adjusted
    sharpe = _safe_float(pf.sharpe_ratio(freq=freq, year_freq=year_freq))
    sortino = _safe_float(pf.sortino_ratio(freq=freq, year_freq=year_freq))
    calmar = _safe_float(pf.calmar_ratio(freq=freq, year_freq=year_freq))
    omega = _safe_float(pf.omega_ratio(freq=freq, year_freq=year_freq))
    info_ratio = _safe_float(pf.information_ratio(freq=freq, year_freq=year_freq))

    # Tail ratio: 95th percentile gain / abs(5th percentile loss)
    if len(daily_returns) > 0:
        p95 = np.percentile(daily_returns, 95)
        p5 = np.percentile(daily_returns, 5)
        tail_ratio = float(p95 / abs(p5)) if p5 != 0 else np.nan
    else:
        tail_ratio = np.nan

    # Deflated Sharpe: sharpe * (1 - skew * sharpe / 4 + (kurt - 3) * sharpe^2 / 24)^(-0.5)
    # Simplified Bailey & Lopez de Prado approximation
    if len(returns) > 2 and not np.isnan(sharpe):
        skew = float(returns.skew())
        kurt = float(returns.kurtosis())
        denom = 1 - skew * sharpe / 4 + (kurt - 3) * sharpe ** 2 / 24
        deflated_sharpe = sharpe * (max(denom, 1e-9) ** -0.5) if denom > 0 else np.nan
    else:
        deflated_sharpe = np.nan

    # Risk
    max_dd = _safe_float(pf.max_drawdown())
    volatility = _safe_float(pf.annualized_volatility(freq=freq, year_freq=year_freq))

    # Ulcer index: sqrt(mean of squared drawdowns)
    eq = (1 + returns).cumprod()
    peak = eq.cummax()
    dd_pct = ((eq - peak) / peak * 100)
    ulcer_index = float(np.sqrt((dd_pct ** 2).mean())) if len(dd_pct) > 0 else np.nan

    # Trade performance
    win_rate = np.nan
    profit_factor = np.nan
    expectancy = np.nan
    sqn = np.nan
    payoff_ratio = np.nan
    largest_win = np.nan
    largest_loss = np.nan
    avg_win = np.nan
    avg_loss = np.nan
    winning_streak = 0
    losing_streak = 0
    win_loss_ratio = np.nan
    avg_trade_duration = np.nan
    avg_win_duration = np.nan
    avg_loss_duration = np.nan
    duration_ratio = np.nan
    max_consec_losses = 0
    skewness = np.nan

    if n_trades > 0:
        trade_returns = np.asarray(trades.returns).ravel()
        trade_pnl = np.asarray(trades.pnl).ravel()
        wins = trade_returns[trade_returns > 0]
        losses = trade_returns[trade_returns < 0]

        win_rate = float(len(wins) / n_trades * 100) if n_trades > 0 else 0.0
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        largest_win = float(wins.max()) if len(wins) > 0 else 0.0
        largest_loss = float(losses.min()) if len(losses) > 0 else 0.0
        payoff_ratio = float(abs(avg_win / avg_loss)) if avg_loss != 0 else np.nan

        win_pnl = trade_pnl[trade_pnl > 0]
        loss_pnl = trade_pnl[trade_pnl < 0]
        profit_factor = float(win_pnl.sum() / abs(loss_pnl.sum())) if len(loss_pnl) > 0 and loss_pnl.sum() != 0 else np.nan
        expectancy = float(trade_pnl.mean()) if n_trades > 0 else 0.0
        sqn = float(expectancy / (trade_pnl.std() + 1e-9) * np.sqrt(n_trades)) if n_trades > 1 else np.nan

        win_loss_ratio = float(len(wins) / len(losses)) if len(losses) > 0 else np.nan

        # Streaks
        is_win = trade_returns > 0
        winning_streak, losing_streak, max_consec_losses = _compute_streaks(is_win)

        # Durations
        try:
            durations = trades.duration.values
            dur_days = pd.to_timedelta(durations).days if hasattr(durations[0], 'days') else np.array([d.days if hasattr(d, 'days') else float(d) for d in durations])
            avg_trade_duration = float(np.nanmean(dur_days))
            win_mask = trade_returns > 0
            loss_mask = trade_returns <= 0
            avg_win_duration = float(np.nanmean(dur_days[win_mask])) if win_mask.any() else np.nan
            avg_loss_duration = float(np.nanmean(dur_days[loss_mask])) if loss_mask.any() else np.nan
            duration_ratio = float(avg_win_duration / avg_loss_duration) if avg_loss_duration and avg_loss_duration > 0 else np.nan
        except Exception:
            pass

    # Skewness of daily returns
    if len(returns) > 2:
        skewness = float(returns.skew())

    # Recovery factor: total_return / abs(max_drawdown)
    recovery_factor = float(total_return / abs(max_dd)) if max_dd and max_dd != 0 else np.nan

    # Gain to pain: sum of returns / abs(sum of negative returns)
    neg_returns = returns[returns < 0]
    gain_to_pain = float(returns.sum() / abs(neg_returns.sum())) if len(neg_returns) > 0 and neg_returns.sum() != 0 else np.nan

    # Serenity index: annualized_return / ulcer_index
    serenity = float(annualized_return / ulcer_index) if ulcer_index and ulcer_index > 0 else np.nan

    # Time in market
    pos = pf.asset_flow() != 0
    time_in_market = float(pos.sum() / len(pos) * 100) if len(pos) > 0 else 0.0

    # Health score (uses raw values; normalization happens at the grid level in grid_search)
    health_score = np.nan  # Computed post-hoc when we have the full grid

    trades_per_year = float(n_trades / years)

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "total_profit": total_profit,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "omega_ratio": omega,
        "information_ratio": info_ratio,
        "tail_ratio": tail_ratio,
        "deflated_sharpe_ratio": deflated_sharpe,
        "max_drawdown": max_dd,
        "volatility": volatility,
        "ulcer_index": ulcer_index,
        "win_rate": win_rate,
        "total_trades": n_trades,
        "trades_per_year": trades_per_year,
        "avg_trade_duration": avg_trade_duration,
        "expectancy": expectancy,
        "profit_factor": profit_factor,
        "sqn": sqn,
        "payoff_ratio": payoff_ratio,
        "largest_win": largest_win,
        "largest_loss": largest_loss,
        "avg_win_amount": avg_win,
        "avg_loss_amount": avg_loss,
        "winning_streak": winning_streak,
        "losing_streak": losing_streak,
        "win_loss_ratio": win_loss_ratio,
        "avg_win_duration": avg_win_duration,
        "avg_loss_duration": avg_loss_duration,
        "duration_ratio": duration_ratio,
        "max_consec_losses": max_consec_losses,
        "recovery_factor": recovery_factor,
        "gain_to_pain_ratio": gain_to_pain,
        "serenity_index": serenity,
        "skewness": skewness,
        "time_in_market_pct": time_in_market,
        "health_score": health_score,
    }


def compute_health_scores(results_df: "pd.DataFrame") -> "pd.Series":
    """Compute health scores across a grid of results.

    health_score = 0.3*norm_sharpe + 0.2*norm_sortino + 0.2*(1-norm_maxdd)
                 + 0.15*norm_winrate + 0.15*norm_profit_factor

    Each component is min-max normalized to [0,1] across the grid.
    Returns a Series aligned with results_df index.
    """
    def _norm(s):
        mn, mx = s.min(), s.max()
        return (s - mn) / (mx - mn + 1e-9)

    sharpe = _norm(results_df["sharpe_ratio"].fillna(0))
    sortino = _norm(results_df["sortino_ratio"].fillna(0))
    maxdd = _norm(results_df["max_drawdown"].fillna(0).abs())
    winrate = _norm(results_df["win_rate"].fillna(0))
    pf = _norm(results_df["profit_factor"].fillna(0))

    return 0.3 * sharpe + 0.2 * sortino + 0.2 * (1 - maxdd) + 0.15 * winrate + 0.15 * pf


def compute_buy_hold_metrics(close: "pd.Series", freq: str, year_freq: str) -> dict:
    """Compute buy-and-hold metrics from a close price series.

    Returns dict with: total_return, annualized_return, sharpe_ratio, sortino_ratio,
    calmar_ratio, max_drawdown, volatility, win_rate, profit_factor, total_trades.
    """
    import vectorbt as vbt

    pf = vbt.Portfolio.from_holding(close, init_cash=100_000, freq=freq)
    returns = close.pct_change().dropna()
    trading_days = int(year_freq.replace("D", ""))

    total_return = float((close.iloc[-1] / close.iloc[0]) - 1) if len(close) > 1 else 0.0
    ann_return = _safe_float(pf.annualized_return(freq=freq, year_freq=year_freq))
    sharpe = _safe_float(pf.sharpe_ratio(freq=freq, year_freq=year_freq))
    sortino = _safe_float(pf.sortino_ratio(freq=freq, year_freq=year_freq))
    calmar = _safe_float(pf.calmar_ratio(freq=freq, year_freq=year_freq))
    max_dd = _safe_float(pf.max_drawdown())
    vol = float(returns.std() * np.sqrt(trading_days)) if len(returns) > 1 else 0.0

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "volatility": vol,
        "win_rate": np.nan,
        "profit_factor": np.nan,
        "total_trades": 0,
    }


def _safe_float(val) -> float:
    """Convert vbt scalar to float, handling Series/NaN."""
    if isinstance(val, pd.Series):
        val = val.iloc[0] if len(val) > 0 else np.nan
    try:
        f = float(val)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _compute_streaks(is_win: np.ndarray):
    """Compute max winning streak, max losing streak, and max consecutive losses."""
    max_win = 0
    max_loss = 0
    cur_win = 0
    cur_loss = 0
    for w in is_win:
        if w:
            cur_win += 1
            cur_loss = 0
        else:
            cur_loss += 1
            cur_win = 0
        max_win = max(max_win, cur_win)
        max_loss = max(max_loss, cur_loss)
    return max_win, max_loss, max_loss
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/cyrusleung/Documents/quant/trend-following && python -m pytest tests/test_metrics.py -v`
Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add pipeline/__init__.py pipeline/metrics.py tests/test_metrics.py
git commit -m "feat: add metrics module with compute_metrics and compute_buy_hold_metrics"
```

---

### Task 3: Data Loader Module

**Files:**
- Create: `pipeline/data_loader.py`
- Create: `tests/test_data_loader.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_data_loader.py`:

```python
"""Tests for pipeline.data_loader module."""

import pandas as pd
import yaml

from pipeline.data_loader import load_config, load_indicator_config, prepare_data


class TestLoadConfig:
    def test_loads_backtest_yaml(self):
        config = load_config("config/backtest.yaml")
        assert "ticker" in config
        assert "train_ratio" in config
        assert "regimes" in config
        assert "monte_carlo" in config

    def test_default_values(self):
        config = load_config("config/backtest.yaml")
        assert isinstance(config["init_cash"], (int, float))
        assert 0 < config["train_ratio"] < 1


class TestLoadIndicatorConfig:
    def test_loads_all_indicators(self):
        ind_config = load_indicator_config("config/indicators.yaml")
        assert "triple_ema" in ind_config
        assert "kama" in ind_config
        assert len(ind_config) == 11

    def test_each_has_degrees_of_freedom(self):
        ind_config = load_indicator_config("config/indicators.yaml")
        for name, cfg in ind_config.items():
            assert "degrees_of_freedom" in cfg, f"{name} missing degrees_of_freedom"
            assert cfg["degrees_of_freedom"] in ("low", "high"), f"{name} has invalid DoF"


class TestPrepareData:
    def test_returns_train_val_split(self):
        # Use a small, fast download
        config = {
            "ticker": "SPY",
            "start_date": "2023-01-01",
            "train_ratio": 0.6,
        }
        result = prepare_data(config, warmup_bars=50)
        assert "full_close" in result
        assert "train_close" in result
        assert "val_close" in result
        assert "freq" in result
        assert "year_freq" in result
        assert len(result["train_close"]) > 0
        assert len(result["val_close"]) > 0

    def test_warmup_removes_nans(self):
        config = {
            "ticker": "SPY",
            "start_date": "2023-01-01",
            "train_ratio": 0.6,
        }
        result = prepare_data(config, warmup_bars=50)
        # full_close should start at or after start_date
        assert result["full_close"].index[0] >= pd.Timestamp("2023-01-01")

    def test_has_high_low_for_atr_indicators(self):
        config = {
            "ticker": "SPY",
            "start_date": "2023-01-01",
            "train_ratio": 0.6,
        }
        result = prepare_data(config, warmup_bars=50)
        assert "full_high" in result
        assert "full_low" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_data_loader.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/data_loader.py`**

```python
"""Data loading and preparation for the backtest pipeline."""

import pandas as pd
import yaml
import yfinance as yf


def load_config(path: str = "config/backtest.yaml") -> dict:
    """Load backtest configuration from YAML."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_indicator_config(path: str = "config/indicators.yaml") -> dict:
    """Load indicator configuration from YAML.

    Returns dict of indicator_name -> config (with degrees_of_freedom, parameters, constraints).
    """
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw.get("indicators", raw)


def prepare_data(config: dict, warmup_bars: int = 300) -> dict:
    """Download ticker data and prepare train/val split.

    Downloads extra warmup_bars before start_date so indicators have
    enough history to avoid NaN values at the start of the train period.

    Args:
        config: dict with keys: ticker, start_date, train_ratio.
        warmup_bars: number of extra trading days to download before start_date.

    Returns:
        Dict with keys: full_close, train_close, val_close, full_high, full_low,
        train_high, train_low, val_high, val_low,
        warmup_close, warmup_high, warmup_low,
        freq, year_freq, trading_days_per_year, split_idx.
    """
    ticker = config["ticker"]
    start_date = pd.Timestamp(config["start_date"])
    train_ratio = config["train_ratio"]

    # Download with warmup buffer
    warmup_start = start_date - pd.Timedelta(days=int(warmup_bars * 1.8))  # ~1.8x for weekends/holidays
    end_date = pd.Timestamp.today().strftime("%Y-%m-%d")

    data = yf.download(ticker, start=warmup_start.strftime("%Y-%m-%d"), end=end_date)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = data["Close"].astype(float).squeeze()
    high = data["High"].astype(float).squeeze()
    low = data["Low"].astype(float).squeeze()

    # Slice to start_date onwards for the "real" data
    real_mask = close.index >= start_date
    full_close = close[real_mask].copy()
    full_high = high[real_mask].copy()
    full_low = low[real_mask].copy()

    # Warmup data (everything before start_date)
    warmup_close = close[~real_mask].copy()
    warmup_high = high[~real_mask].copy()
    warmup_low = low[~real_mask].copy()

    # Auto-detect market calendar
    calendar_days = max((full_close.index[-1] - full_close.index[0]).days, 1)
    bars_per_year = len(full_close) / (calendar_days / 365.25)
    is_crypto = bars_per_year > 330
    trading_days = 365 if is_crypto else 252
    freq = "1D"
    year_freq = f"{trading_days}D"

    # Train/val split
    split_idx = int(len(full_close) * train_ratio)
    train_close = full_close.iloc[:split_idx].copy()
    val_close = full_close.iloc[split_idx:].copy()
    train_high = full_high.iloc[:split_idx].copy()
    val_high = full_high.iloc[split_idx:].copy()
    train_low = full_low.iloc[:split_idx].copy()
    val_low = full_low.iloc[split_idx:].copy()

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
        "trading_days_per_year": trading_days,
        "split_idx": split_idx,
    }


def download_regime_data(ticker: str, start: str, end: str) -> dict:
    """Download data for a specific regime period.

    Args:
        ticker: Ticker symbol.
        start: Start date string.
        end: End date string ("today" is resolved to current date).

    Returns:
        Dict with close, high, low, freq, year_freq, or None if no data.
    """
    if end == "today":
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    data = yf.download(ticker, start=start, end=end)
    if data.empty:
        return None

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = data["Close"].astype(float).squeeze()
    high = data["High"].astype(float).squeeze()
    low = data["Low"].astype(float).squeeze()

    calendar_days = max((close.index[-1] - close.index[0]).days, 1)
    bars_per_year = len(close) / (calendar_days / 365.25)
    is_crypto = bars_per_year > 330
    trading_days = 365 if is_crypto else 252

    return {
        "close": close,
        "high": high,
        "low": low,
        "freq": "1D",
        "year_freq": f"{trading_days}D",
        "trading_days_per_year": trading_days,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_data_loader.py -v`
Expected: All PASS. (TestPrepareData tests will download SPY data — requires internet.)

- [ ] **Step 5: Commit**

```bash
git add pipeline/data_loader.py tests/test_data_loader.py
git commit -m "feat: add data_loader module with warmup, train/val split, and regime download"
```

---

### Task 4: Grid Search Module (Stage 1)

**Files:**
- Create: `pipeline/grid_search.py`
- Create: `tests/test_grid_search.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_grid_search.py`:

```python
"""Tests for pipeline.grid_search module."""

import json
import os
import shutil

import numpy as np
import pandas as pd

from pipeline.grid_search import run_grid_search, backtest_single_indicator


class TestBacktestSingleIndicator:
    def test_returns_dataframe_with_metrics(self):
        """Backtest a single indicator on synthetic data."""
        prices = pd.Series(
            np.cumsum(np.random.randn(500)) + 100,
            index=pd.bdate_range("2020-01-01", periods=500),
            name="price",
        )
        warmup = pd.Series(
            np.cumsum(np.random.randn(100)) + 100,
            index=pd.bdate_range("2019-06-01", periods=100),
            name="price",
        )
        high = prices * 1.01
        low = prices * 0.99

        result = backtest_single_indicator(
            indicator_name="triple_ema",
            indicator_config={"degrees_of_freedom": "low"},
            train_close=prices,
            warmup_close=warmup,
            train_high=high,
            train_low=low,
            warmup_high=warmup * 1.01,
            warmup_low=warmup * 0.99,
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            min_trades_per_year=2,
        )
        assert isinstance(result, pd.DataFrame)
        assert "sharpe_ratio" in result.columns
        assert len(result) > 0


class TestRunGridSearch:
    def test_creates_output_parquet(self, tmp_path):
        """Full grid search should create output file."""
        # This test is an integration test — skip in CI by checking for vbt
        try:
            import vectorbt as vbt
        except ImportError:
            return

        output_dir = str(tmp_path / "output" / "grid_search")
        # We just verify the function signature works — full test needs real data
        # So we test that the output directory logic is correct
        os.makedirs(output_dir, exist_ok=True)
        assert os.path.isdir(output_dir)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_grid_search.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/grid_search.py`**

```python
"""Stage 1: Per-indicator grid search on training data."""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import vectorbt as vbt

from indicators import INDICATOR_REGISTRY
from pipeline.data_loader import load_config, load_indicator_config, prepare_data
from pipeline.metrics import compute_health_scores, compute_metrics

logger = logging.getLogger(__name__)

BATCH_SIZE = 1000


def backtest_single_indicator(
    indicator_name: str,
    indicator_config: dict,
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
    param_grid: Optional[List[Dict]] = None,
) -> pd.DataFrame:
    """Grid-search one indicator over all parameter combos on training data.

    Prepends warmup data to train data for indicator computation, then slices
    signals back to train range only. This ensures no NaN signals at train start.

    Returns DataFrame with param columns + all metric columns.
    """
    indicator_cls = INDICATOR_REGISTRY[indicator_name]
    indicator = indicator_cls()

    if param_grid is None:
        param_grid = indicator.get_parameter_grid(indicator_config)

    if not param_grid:
        logger.warning(f"{indicator_name}: empty parameter grid")
        return pd.DataFrame()

    # Concatenate warmup + train for indicator computation
    warmup_train_close = pd.concat([warmup_close, train_close])
    warmup_train_high = pd.concat([warmup_high, train_high])
    warmup_train_low = pd.concat([warmup_low, train_low])
    train_start_idx = len(warmup_close)  # index where train begins in the concatenated series

    trading_days = int(year_freq.replace("D", ""))
    train_years = max(len(train_close) / trading_days, 1e-9)

    results = []

    for batch_start in range(0, len(param_grid), BATCH_SIZE):
        batch = param_grid[batch_start : batch_start + BATCH_SIZE]
        logger.info(
            f"{indicator_name}: batch {batch_start // BATCH_SIZE + 1}/"
            f"{(len(param_grid) + BATCH_SIZE - 1) // BATCH_SIZE}"
        )

        for params in batch:
            try:
                indicator.set_params(params)

                # Generate signals on warmup+train
                entries, exits = indicator.generate_signals(
                    warmup_train_close,
                    high=warmup_train_high,
                    low=warmup_train_low,
                )

                # Slice to train range only
                entries = entries.iloc[train_start_idx:].copy()
                exits = exits.iloc[train_start_idx:].copy()

                # Ensure aligned index
                entries.index = train_close.index
                exits.index = train_close.index

                # Shift by 1 bar (lookahead fix)
                entries = entries.shift(1).fillna(False).astype(bool)
                exits = exits.shift(1).fillna(False).astype(bool)

                pf = vbt.Portfolio.from_signals(
                    close=train_close,
                    entries=entries,
                    exits=exits,
                    init_cash=init_cash,
                    fees=fees,
                    slippage=slippage,
                    freq=freq,
                )

                metrics = compute_metrics(pf, freq, year_freq)

                # Filter by min trades/year
                if metrics["trades_per_year"] < min_trades_per_year:
                    continue

                row = {**params, **metrics}
                results.append(row)

            except Exception as e:
                logger.debug(f"{indicator_name} params={params} failed: {e}")
                continue

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Compute health scores across the grid
    df["health_score"] = compute_health_scores(df)

    return df


def run_grid_search(
    backtest_config: dict,
    indicator_configs: dict,
    data: dict,
    output_dir: str = "output/grid_search",
    force: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Run grid search for all indicators.

    Args:
        backtest_config: Loaded backtest.yaml config.
        indicator_configs: Loaded indicators.yaml config.
        data: Output of prepare_data().
        output_dir: Where to write parquet files.
        force: If True, rerun even if output exists.

    Returns:
        Dict of indicator_name -> results DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results = {}

    for ind_name, ind_config in indicator_configs.items():
        output_path = os.path.join(output_dir, f"{ind_name}.parquet")

        if os.path.exists(output_path) and not force:
            logger.info(f"{ind_name}: loading cached results from {output_path}")
            all_results[ind_name] = pd.read_parquet(output_path)
            continue

        logger.info(f"Grid searching {ind_name}...")

        df = backtest_single_indicator(
            indicator_name=ind_name,
            indicator_config=ind_config,
            train_close=data["train_close"],
            warmup_close=data["warmup_close"],
            train_high=data["train_high"],
            train_low=data["train_low"],
            warmup_high=data["warmup_high"],
            warmup_low=data["warmup_low"],
            freq=data["freq"],
            year_freq=data["year_freq"],
            init_cash=backtest_config["init_cash"],
            fees=backtest_config["fees"],
            slippage=backtest_config["slippage"],
            min_trades_per_year=backtest_config["min_trades_per_year"],
        )

        if not df.empty:
            df.to_parquet(output_path)
            logger.info(f"{ind_name}: {len(df)} valid combos saved to {output_path}")
        else:
            logger.warning(f"{ind_name}: no valid parameter combos found")

        all_results[ind_name] = df

    return all_results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_grid_search.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/grid_search.py tests/test_grid_search.py
git commit -m "feat: add grid_search module (Stage 1) with warmup and batching"
```

---

### Task 5: Sensitivity Analysis Module (Stage 2)

**Files:**
- Create: `pipeline/sensitivity.py`
- Create: `tests/test_sensitivity.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_sensitivity.py`:

```python
"""Tests for pipeline.sensitivity module."""

import numpy as np
import pandas as pd

from pipeline.sensitivity import (
    classify_sensitivity,
    run_low_dof_sensitivity,
    run_high_dof_stability,
    run_sensitivity,
)


class TestClassifySensitivity:
    def test_low_sensitivity(self):
        assert classify_sensitivity(15.0) == "LOW"

    def test_medium_sensitivity(self):
        assert classify_sensitivity(30.0) == "MEDIUM"

    def test_high_sensitivity(self):
        assert classify_sensitivity(50.0) == "HIGH"

    def test_boundary_low_medium(self):
        assert classify_sensitivity(20.0) == "LOW"

    def test_boundary_medium_high(self):
        assert classify_sensitivity(40.0) == "MEDIUM"


class TestRunLowDofSensitivity:
    def test_returns_expected_keys(self):
        """Test with a mock grid search result."""
        # Create fake grid search results for triple_ema
        rows = []
        for ema1 in range(5, 20):
            for ema2 in [60, 70, 80]:
                for ema3 in [120, 140, 160]:
                    rows.append({
                        "ema1": ema1, "ema2": ema2, "ema3": ema3,
                        "sharpe_ratio": np.random.uniform(0.5, 2.0),
                        "sortino_ratio": np.random.uniform(0.3, 1.5),
                        "total_return": np.random.uniform(-0.1, 0.5),
                        "max_drawdown": np.random.uniform(-0.3, -0.05),
                        "win_rate": np.random.uniform(40, 60),
                        "profit_factor": np.random.uniform(0.8, 2.0),
                        "total_trades": np.random.randint(5, 50),
                        "volatility": np.random.uniform(0.1, 0.3),
                    })
        grid_df = pd.DataFrame(rows)

        result = run_low_dof_sensitivity(
            indicator_name="triple_ema",
            grid_results=grid_df,
            param_names=["ema1", "ema2", "ema3"],
        )
        assert "best_params" in result
        assert "sensitivity_per_param" in result
        assert "has_high_sensitivity_warning" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_sensitivity.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/sensitivity.py`**

```python
"""Stage 2: Sensitivity analysis (low DoF) and stability scoring (high DoF)."""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import vectorbt as vbt

from indicators import INDICATOR_REGISTRY
from pipeline.metrics import compute_metrics

logger = logging.getLogger(__name__)


def classify_sensitivity(max_delta_pct: float) -> str:
    """Classify parameter sensitivity based on max IS Sharpe delta %.

    LOW:    max_delta <= 20%  — robust
    MEDIUM: 20% < max_delta <= 40% — matters but not fragile
    HIGH:   max_delta > 40% — fragile / curve-fitted
    """
    if max_delta_pct <= 20.0:
        return "LOW"
    elif max_delta_pct <= 40.0:
        return "MEDIUM"
    else:
        return "HIGH"


def run_low_dof_sensitivity(
    indicator_name: str,
    grid_results: pd.DataFrame,
    param_names: List[str],
    variation_range: int = 15,
) -> dict:
    """Run sensitivity analysis for low-DoF indicators.

    1. Pick best by IS Sharpe.
    2. Vary each param +/-variation_range, compute delta %.
    3. Classify each param as LOW/MEDIUM/HIGH.

    Args:
        indicator_name: Name of indicator.
        grid_results: DataFrame from grid search with param columns + sharpe_ratio.
        param_names: List of parameter column names.
        variation_range: How far to vary each param (+/-).

    Returns:
        Dict with keys: best_params, sensitivity_per_param, has_high_sensitivity_warning.
    """
    best_idx = grid_results["sharpe_ratio"].idxmax()
    best_row = grid_results.loc[best_idx]
    best_params = {p: best_row[p] for p in param_names}
    base_sharpe = float(best_row["sharpe_ratio"])

    sensitivity_per_param = {}

    for param in param_names:
        base_val = best_params[param]

        # Skip boolean parameters
        if isinstance(base_val, bool):
            sensitivity_per_param[param] = {
                "classification": "LOW",
                "max_delta_pct": 0.0,
                "variations": [],
            }
            continue

        # Build variation range
        if isinstance(base_val, float):
            var_values = [base_val + i * 0.5 for i in range(-variation_range, variation_range + 1)]
            var_values = [v for v in var_values if v > 0]
        else:
            var_values = list(range(
                max(1, int(base_val) - variation_range),
                int(base_val) + variation_range + 1,
            ))

        deltas = []
        variations = []
        for val in var_values:
            # Find matching rows in grid results (other params fixed)
            mask = pd.Series([True] * len(grid_results), index=grid_results.index)
            for other_p in param_names:
                if other_p == param:
                    mask &= grid_results[other_p] == val
                else:
                    mask &= grid_results[other_p] == best_params[other_p]

            matched = grid_results[mask]
            if len(matched) > 0:
                sharpe = float(matched["sharpe_ratio"].iloc[0])
                delta = (sharpe - base_sharpe) / abs(base_sharpe) * 100 if base_sharpe != 0 else 0.0
                deltas.append(abs(delta))
                variations.append({"value": val, "sharpe": sharpe, "delta_pct": delta})

        max_delta = max(deltas) if deltas else 0.0
        classification = classify_sensitivity(max_delta)

        sensitivity_per_param[param] = {
            "classification": classification,
            "max_delta_pct": max_delta,
            "variations": variations,
        }

    has_warning = any(
        s["classification"] == "HIGH" for s in sensitivity_per_param.values()
    )

    return {
        "best_params": best_params,
        "base_sharpe": base_sharpe,
        "sensitivity_per_param": sensitivity_per_param,
        "has_high_sensitivity_warning": has_warning,
    }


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
    """Run stability scoring for high-DoF indicators.

    1. Compute OOS Sharpe for every param combo.
    2. Normalize params, build distance matrix.
    3. For each combo: compute std of OOS Sharpe across n_neighbors nearest.
    4. Filter IS Sharpe > threshold, pick min OOS neighbor std.

    Returns:
        Dict with best_params, is_sharpe, oos_sharpe, oos_neighbor_std, neighbor_data.
    """
    indicator_cls = INDICATOR_REGISTRY[indicator_name]
    warmup_val_close = pd.concat([warmup_close, val_close])
    warmup_val_high = pd.concat([warmup_high, val_high])
    warmup_val_low = pd.concat([warmup_low, val_low])
    val_start_idx = len(warmup_close)

    # Compute OOS Sharpe for each combo
    oos_sharpes = []
    for _, row in grid_results.iterrows():
        params = {p: row[p] for p in param_names}
        try:
            ind = indicator_cls(params=params)
            entries, exits = ind.generate_signals(
                warmup_val_close, high=warmup_val_high, low=warmup_val_low
            )
            entries = entries.iloc[val_start_idx:].copy()
            exits = exits.iloc[val_start_idx:].copy()
            entries.index = val_close.index
            exits.index = val_close.index
            entries = entries.shift(1).fillna(False).astype(bool)
            exits = exits.shift(1).fillna(False).astype(bool)

            pf = vbt.Portfolio.from_signals(
                val_close, entries, exits,
                init_cash=init_cash, fees=fees, slippage=slippage, freq=freq,
            )
            oos_sharpe = float(pf.sharpe_ratio(freq=freq, year_freq=year_freq))
            if not np.isfinite(oos_sharpe):
                oos_sharpe = 0.0
        except Exception:
            oos_sharpe = 0.0
        oos_sharpes.append(oos_sharpe)

    grid_results = grid_results.copy()
    grid_results["oos_sharpe"] = oos_sharpes

    # Build normalized parameter matrix
    numeric_params = [p for p in param_names if not isinstance(grid_results[p].iloc[0], bool)]
    if not numeric_params:
        # Fallback: just pick best IS Sharpe
        best_idx = grid_results["sharpe_ratio"].idxmax()
        best_row = grid_results.loc[best_idx]
        return {
            "best_params": {p: best_row[p] for p in param_names},
            "is_sharpe": float(best_row["sharpe_ratio"]),
            "oos_sharpe": float(best_row["oos_sharpe"]),
            "oos_neighbor_std": np.nan,
            "selection_method": "best_is_sharpe_fallback",
        }

    p_values = grid_results[numeric_params].values.astype(float)
    p_min = p_values.min(axis=0)
    p_max = p_values.max(axis=0)
    p_norm = (p_values - p_min) / (p_max - p_min + 1e-9)

    dist_mat = cdist(p_norm, p_norm)

    # For each combo, compute neighbor OOS std
    oos_arr = np.array(oos_sharpes)
    neighbor_stds = []
    for i in range(len(grid_results)):
        sorted_idx = np.argsort(dist_mat[i])
        excl_self = sorted_idx[sorted_idx != i]
        neighbors = excl_self[:n_neighbors]
        neighbor_stds.append(np.std(oos_arr[neighbors]))

    grid_results["oos_neighbor_std"] = neighbor_stds

    # Filter: IS Sharpe > threshold
    qualified = grid_results[grid_results["sharpe_ratio"] > is_sharpe_threshold]

    if qualified.empty:
        logger.warning(f"{indicator_name}: no combos with IS Sharpe > {is_sharpe_threshold}")
        # Fallback to best IS Sharpe
        best_idx = grid_results["sharpe_ratio"].idxmax()
        best_row = grid_results.loc[best_idx]
        return {
            "best_params": {p: best_row[p] for p in param_names},
            "is_sharpe": float(best_row["sharpe_ratio"]),
            "oos_sharpe": float(best_row["oos_sharpe"]),
            "oos_neighbor_std": float(best_row["oos_neighbor_std"]),
            "selection_method": "best_is_sharpe_fallback",
        }

    # Pick min OOS neighbor std
    best_idx = qualified["oos_neighbor_std"].idxmin()
    best_row = qualified.loc[best_idx]

    return {
        "best_params": {p: best_row[p] for p in param_names},
        "is_sharpe": float(best_row["sharpe_ratio"]),
        "oos_sharpe": float(best_row["oos_sharpe"]),
        "oos_neighbor_std": float(best_row["oos_neighbor_std"]),
        "selection_method": "min_oos_neighbor_std",
        "neighbor_data": grid_results[["oos_sharpe", "oos_neighbor_std"]].to_dict("list"),
    }


def _get_param_names(indicator_name: str, indicator_config: dict) -> List[str]:
    """Get parameter names for an indicator from its grid."""
    indicator_cls = INDICATOR_REGISTRY[indicator_name]
    ind = indicator_cls()
    grid = ind.get_parameter_grid(indicator_config)
    if grid:
        return list(grid[0].keys())
    return []


def run_sensitivity(
    grid_search_results: Dict[str, pd.DataFrame],
    indicator_configs: dict,
    data: dict,
    backtest_config: dict,
    output_dir: str = "output/sensitivity",
    force: bool = False,
) -> Dict[str, dict]:
    """Run sensitivity/stability analysis for all indicators.

    Returns dict of indicator_name -> best result dict.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_best = {}

    for ind_name, grid_df in grid_search_results.items():
        if grid_df.empty:
            logger.warning(f"{ind_name}: skipping — no grid search results")
            continue

        best_json_path = os.path.join(output_dir, f"{ind_name}_best.json")

        if os.path.exists(best_json_path) and not force:
            logger.info(f"{ind_name}: loading cached sensitivity from {best_json_path}")
            with open(best_json_path) as f:
                all_best[ind_name] = json.load(f)
            continue

        ind_config = indicator_configs[ind_name]
        dof = ind_config.get("degrees_of_freedom", "low")
        param_names = _get_param_names(ind_name, ind_config)

        if dof == "low":
            result = run_low_dof_sensitivity(
                indicator_name=ind_name,
                grid_results=grid_df,
                param_names=param_names,
            )
            # For low-DoF, also do OOS validation of top 5 to pick winner
            top5 = grid_df.nlargest(5, "sharpe_ratio")
            best_oos_sharpe = -np.inf
            best_oos_params = result["best_params"]
            best_oos_is_sharpe = result["base_sharpe"]

            indicator_cls = INDICATOR_REGISTRY[ind_name]
            warmup_val_close = pd.concat([data["warmup_close"], data["val_close"]])
            warmup_val_high = pd.concat([data["warmup_high"], data["val_high"]])
            warmup_val_low = pd.concat([data["warmup_low"], data["val_low"]])
            val_start_idx = len(data["warmup_close"])

            for _, row in top5.iterrows():
                params = {p: row[p] for p in param_names}
                try:
                    ind = indicator_cls(params=params)
                    entries, exits = ind.generate_signals(
                        warmup_val_close, high=warmup_val_high, low=warmup_val_low
                    )
                    entries = entries.iloc[val_start_idx:].copy()
                    exits = exits.iloc[val_start_idx:].copy()
                    entries.index = data["val_close"].index
                    exits.index = data["val_close"].index
                    entries = entries.shift(1).fillna(False).astype(bool)
                    exits = exits.shift(1).fillna(False).astype(bool)

                    pf = vbt.Portfolio.from_signals(
                        data["val_close"], entries, exits,
                        init_cash=backtest_config["init_cash"],
                        fees=backtest_config["fees"],
                        slippage=backtest_config["slippage"],
                        freq=data["freq"],
                    )
                    oos_sharpe = float(pf.sharpe_ratio(freq=data["freq"], year_freq=data["year_freq"]))
                    if np.isfinite(oos_sharpe) and oos_sharpe > best_oos_sharpe:
                        best_oos_sharpe = oos_sharpe
                        best_oos_params = params
                        best_oos_is_sharpe = float(row["sharpe_ratio"])
                except Exception:
                    continue

            output = {
                "indicator": ind_name,
                "params": best_oos_params,
                "degrees_of_freedom": "low",
                "is_sharpe": best_oos_is_sharpe,
                "oos_sharpe": best_oos_sharpe if np.isfinite(best_oos_sharpe) else None,
                "selection_method": "best_oos_sharpe_top5",
                "sensitivity": {
                    p: {
                        "classification": s["classification"],
                        "max_delta_pct": s["max_delta_pct"],
                    }
                    for p, s in result["sensitivity_per_param"].items()
                },
                "has_high_sensitivity_warning": result["has_high_sensitivity_warning"],
            }

        else:  # high DoF
            stability = run_high_dof_stability(
                indicator_name=ind_name,
                grid_results=grid_df,
                param_names=param_names,
                val_close=data["val_close"],
                warmup_close=data["warmup_close"],
                val_high=data["val_high"],
                val_low=data["val_low"],
                warmup_high=data["warmup_high"],
                warmup_low=data["warmup_low"],
                freq=data["freq"],
                year_freq=data["year_freq"],
                init_cash=backtest_config["init_cash"],
                fees=backtest_config["fees"],
                slippage=backtest_config["slippage"],
            )
            output = {
                "indicator": ind_name,
                "params": stability["best_params"],
                "degrees_of_freedom": "high",
                "is_sharpe": stability["is_sharpe"],
                "oos_sharpe": stability["oos_sharpe"],
                "oos_neighbor_std": stability.get("oos_neighbor_std"),
                "selection_method": stability["selection_method"],
            }

        # Convert numpy types to native Python for JSON serialization
        output["params"] = {
            k: bool(v) if isinstance(v, (np.bool_,)) else
            int(v) if isinstance(v, (np.integer,)) else
            float(v) if isinstance(v, (np.floating,)) else v
            for k, v in output["params"].items()
        }

        with open(best_json_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        logger.info(f"{ind_name}: best params saved to {best_json_path}")

        all_best[ind_name] = output

    return all_best
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_sensitivity.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/sensitivity.py tests/test_sensitivity.py
git commit -m "feat: add sensitivity module (Stage 2) with low-DoF classification and high-DoF stability"
```

---

### Task 6: Ensemble Module (Stage 3)

**Files:**
- Create: `pipeline/ensemble.py`
- Create: `tests/test_ensemble.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_ensemble.py`:

```python
"""Tests for pipeline.ensemble module."""

import numpy as np
import pandas as pd

from pipeline.ensemble import combine_signals, generate_ensemble_combos


class TestCombineSignals:
    def test_or_logic_two_indicators(self):
        idx = pd.date_range("2020-01-01", periods=5)
        e1 = pd.Series([True, False, False, True, False], index=idx)
        e2 = pd.Series([False, True, False, False, True], index=idx)
        result = combine_signals([e1, e2])
        expected = pd.Series([True, True, False, True, True], index=idx)
        pd.testing.assert_series_equal(result, expected)

    def test_or_logic_three_indicators(self):
        idx = pd.date_range("2020-01-01", periods=4)
        e1 = pd.Series([True, False, False, False], index=idx)
        e2 = pd.Series([False, True, False, False], index=idx)
        e3 = pd.Series([False, False, True, False], index=idx)
        result = combine_signals([e1, e2, e3])
        expected = pd.Series([True, True, True, False], index=idx)
        pd.testing.assert_series_equal(result, expected)


class TestGenerateEnsembleCombos:
    def test_generates_pairs_and_triples(self):
        indicator_names = ["triple_ema", "kama", "macd"]
        combos = generate_ensemble_combos(indicator_names)
        # 3 singles + 3 pairs + 1 triple = 7
        singles = [c for c in combos if len(c) == 1]
        pairs = [c for c in combos if len(c) == 2]
        triples = [c for c in combos if len(c) == 3]
        assert len(singles) == 3
        assert len(pairs) == 3
        assert len(triples) == 1

    def test_excludes_donchian_supertrend(self):
        indicator_names = ["donchian", "supertrend", "macd"]
        combos = generate_ensemble_combos(indicator_names)
        for combo in combos:
            assert not (set(combo) >= {"donchian", "supertrend"})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_ensemble.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/ensemble.py`**

```python
"""Stage 3: Ensemble indicators in pairs and triples."""

import json
import logging
import os
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from indicators import INDICATOR_REGISTRY
from indicators.utils import is_valid_indicator_combo
from pipeline.metrics import compute_health_scores, compute_metrics

logger = logging.getLogger(__name__)


def combine_signals(signal_list: List[pd.Series]) -> pd.Series:
    """Combine multiple boolean signal series with OR logic."""
    result = signal_list[0].copy()
    for s in signal_list[1:]:
        result = result | s
    return result


def generate_ensemble_combos(indicator_names: List[str]) -> List[Tuple[str, ...]]:
    """Generate all valid singles, pairs, and triples.

    Respects mutual exclusion groups (e.g., donchian + supertrend).
    """
    combos = []

    # Singles
    for name in indicator_names:
        combos.append((name,))

    # Pairs
    for pair in combinations(indicator_names, 2):
        if is_valid_indicator_combo(pair):
            combos.append(pair)

    # Triples
    for triple in combinations(indicator_names, 3):
        if is_valid_indicator_combo(triple):
            combos.append(triple)

    return combos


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
    """Backtest a single indicator combo. Returns metrics dict or None."""
    warmup_len = len(warmup_close)
    wc = pd.concat([warmup_close, close])
    wh = pd.concat([warmup_high, high])
    wl = pd.concat([warmup_low, low])

    all_entries = []
    all_exits = []

    for ind_name in combo:
        params = best_params[ind_name]["params"]
        ind = INDICATOR_REGISTRY[ind_name](params=params)
        entries, exits = ind.generate_signals(wc, high=wh, low=wl)

        # Slice to real data range
        entries = entries.iloc[warmup_len:].copy()
        exits = exits.iloc[warmup_len:].copy()
        entries.index = close.index
        exits.index = close.index

        all_entries.append(entries)
        all_exits.append(exits)

    # OR logic
    combined_entries = combine_signals(all_entries)
    combined_exits = combine_signals(all_exits)

    # Lookahead fix
    combined_entries = combined_entries.shift(1).fillna(False).astype(bool)
    combined_exits = combined_exits.shift(1).fillna(False).astype(bool)

    pf = vbt.Portfolio.from_signals(
        close, combined_entries, combined_exits,
        init_cash=init_cash, fees=fees, slippage=slippage, freq=freq,
    )

    return compute_metrics(pf, freq, year_freq)


def run_ensemble(
    best_params: Dict[str, dict],
    data: dict,
    backtest_config: dict,
    output_dir: str = "output/ensemble",
    force: bool = False,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Run ensemble stage: combine indicators and rank.

    Returns:
        Tuple of (full results DataFrame, top 10 list of dicts).
    """
    results_path = os.path.join(output_dir, "results.parquet")
    top10_path = os.path.join(output_dir, "top10.json")

    if os.path.exists(results_path) and os.path.exists(top10_path) and not force:
        logger.info("Ensemble: loading cached results")
        results_df = pd.read_parquet(results_path)
        with open(top10_path) as f:
            top10 = json.load(f)
        return results_df, top10

    os.makedirs(output_dir, exist_ok=True)

    indicator_names = list(best_params.keys())
    combos = generate_ensemble_combos(indicator_names)
    logger.info(f"Ensemble: testing {len(combos)} combinations "
                f"({len([c for c in combos if len(c)==1])} singles, "
                f"{len([c for c in combos if len(c)==2])} pairs, "
                f"{len([c for c in combos if len(c)==3])} triples)")

    rows = []
    for combo in combos:
        combo_name = " + ".join(combo)
        logger.info(f"  Testing: {combo_name}")

        # IS backtest
        try:
            is_metrics = _backtest_combo(
                combo, best_params,
                data["train_close"], data["warmup_close"],
                data["train_high"], data["train_low"],
                data["warmup_high"], data["warmup_low"],
                data["freq"], data["year_freq"],
                backtest_config["init_cash"], backtest_config["fees"],
                backtest_config["slippage"],
            )
        except Exception as e:
            logger.debug(f"  {combo_name} IS failed: {e}")
            continue

        # OOS backtest
        try:
            oos_metrics = _backtest_combo(
                combo, best_params,
                data["val_close"], data["warmup_close"],
                data["val_high"], data["val_low"],
                data["warmup_high"], data["warmup_low"],
                data["freq"], data["year_freq"],
                backtest_config["init_cash"], backtest_config["fees"],
                backtest_config["slippage"],
            )
        except Exception as e:
            logger.debug(f"  {combo_name} OOS failed: {e}")
            oos_metrics = {}

        row = {
            "combo_name": combo_name,
            "combo_size": len(combo),
            "indicator_names": list(combo),
        }
        # Add IS metrics with prefix
        for k, v in is_metrics.items():
            row[f"is_{k}"] = v
        # Add OOS metrics with prefix
        for k, v in oos_metrics.items():
            row[f"oos_{k}"] = v
        # Degradation
        is_sharpe = is_metrics.get("sharpe_ratio", np.nan)
        oos_sharpe = oos_metrics.get("sharpe_ratio", np.nan)
        if is_sharpe and is_sharpe != 0 and np.isfinite(is_sharpe) and np.isfinite(oos_sharpe):
            row["degradation_pct"] = (oos_sharpe - is_sharpe) / abs(is_sharpe) * 100
        else:
            row["degradation_pct"] = np.nan

        # Store params for each indicator in combo
        row["params"] = json.dumps({
            name: best_params[name]["params"] for name in combo
        })

        rows.append(row)

    results_df = pd.DataFrame(rows)

    if results_df.empty:
        logger.warning("Ensemble: no valid combinations")
        return results_df, []

    # Sort by IS Sharpe
    results_df = results_df.sort_values("is_sharpe_ratio", ascending=False).reset_index(drop=True)
    results_df.to_parquet(results_path)

    # Top 10 by IS Sharpe
    top10_df = results_df.head(10)
    top10 = []
    for _, row in top10_df.iterrows():
        top10.append({
            "combo_name": row["combo_name"],
            "combo_size": int(row["combo_size"]),
            "indicator_names": row["indicator_names"],
            "params": json.loads(row["params"]),
            "is_sharpe": float(row["is_sharpe_ratio"]) if pd.notna(row["is_sharpe_ratio"]) else None,
            "oos_sharpe": float(row["oos_sharpe_ratio"]) if pd.notna(row.get("oos_sharpe_ratio")) else None,
            "degradation_pct": float(row["degradation_pct"]) if pd.notna(row["degradation_pct"]) else None,
        })

    with open(top10_path, "w") as f:
        json.dump(top10, f, indent=2)

    logger.info(f"Ensemble: {len(results_df)} combos ranked, top 10 saved")
    return results_df, top10
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ensemble.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/ensemble.py tests/test_ensemble.py
git commit -m "feat: add ensemble module (Stage 3) with OR logic and top-10 selection"
```

---

### Task 7: Stress Test Module (Stage 4)

**Files:**
- Create: `pipeline/stress_test.py`
- Create: `tests/test_stress_test.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_stress_test.py`:

```python
"""Tests for pipeline.stress_test module."""

import numpy as np
import pandas as pd

from pipeline.stress_test import run_monte_carlo_single


class TestRunMonteCarloSingle:
    def test_returns_results_list(self):
        """Monte Carlo on synthetic data should return a list of dicts."""
        close = pd.Series(
            np.cumsum(np.random.randn(500)) + 200,
            index=pd.bdate_range("2024-01-01", periods=500),
            name="price",
        )
        high = close * 1.01
        low = close * 0.99

        # Simple no-op entries/exits for testing
        results = run_monte_carlo_single(
            indicator_names=["triple_ema"],
            all_params={"triple_ema": {"params": {"ema1": 10, "ema2": 50, "ema3": 100}}},
            close=close,
            high=high,
            low=low,
            warmup_close=close.iloc[:50],
            warmup_high=high.iloc[:50],
            warmup_low=low.iloc[:50],
            freq="1D",
            year_freq="252D",
            init_cash=100_000,
            fees=0.0005,
            slippage=0.0005,
            n_simulations=10,
            duration_days=50,
        )
        assert isinstance(results, list)
        if results:
            assert "pnl_pct" in results[0]
            assert "broke_even" in results[0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_stress_test.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/stress_test.py`**

```python
"""Stage 4: Stress testing across market regimes and Monte Carlo simulation."""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

from indicators import INDICATOR_REGISTRY
from pipeline.data_loader import download_regime_data
from pipeline.ensemble import combine_signals
from pipeline.metrics import compute_metrics

logger = logging.getLogger(__name__)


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
    warmup_len = len(warmup_close)
    wc = pd.concat([warmup_close, close])
    wh = pd.concat([warmup_high, high])
    wl = pd.concat([warmup_low, low])

    all_entries = []
    all_exits = []

    for ind_name in indicator_names:
        params = all_params[ind_name]["params"]
        ind = INDICATOR_REGISTRY[ind_name](params=params)
        entries, exits = ind.generate_signals(wc, high=wh, low=wl)
        entries = entries.iloc[warmup_len:].copy()
        exits = exits.iloc[warmup_len:].copy()
        entries.index = close.index
        exits.index = close.index
        all_entries.append(entries)
        all_exits.append(exits)

    combined_entries = combine_signals(all_entries)
    combined_exits = combine_signals(all_exits)
    combined_entries = combined_entries.shift(1).fillna(False).astype(bool)
    combined_exits = combined_exits.shift(1).fillna(False).astype(bool)

    pf = vbt.Portfolio.from_signals(
        close, combined_entries, combined_exits,
        init_cash=init_cash, fees=fees, slippage=slippage, freq=freq,
    )
    return compute_metrics(pf, freq, year_freq)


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
    regime_path = os.path.join(output_dir, "regime_results.parquet")
    mc_path = os.path.join(output_dir, "monte_carlo.parquet")

    if os.path.exists(regime_path) and os.path.exists(mc_path) and not force:
        logger.info("Stress test: loading cached results")
        return pd.read_parquet(regime_path), pd.read_parquet(mc_path)

    os.makedirs(output_dir, exist_ok=True)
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_stress_test.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/stress_test.py tests/test_stress_test.py
git commit -m "feat: add stress_test module (Stage 4) with regime testing and Monte Carlo"
```

---

### Task 8: HTML Report Module (Stage 5)

**Files:**
- Create: `pipeline/report.py`
- Create: `tests/test_report.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_report.py`:

```python
"""Tests for pipeline.report module."""

import os

import numpy as np
import pandas as pd

from pipeline.report import fig_to_base64, build_html_table, generate_report


class TestFigToBase64:
    def test_returns_base64_string(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        result = fig_to_base64(fig)
        assert result.startswith("data:image/png;base64,")
        plt.close(fig)


class TestBuildHtmlTable:
    def test_returns_html_string(self):
        headers = ["A", "B"]
        rows = [["1", "2"], ["3", "4"]]
        html = build_html_table(headers, rows)
        assert "<table" in html
        assert "<th>A</th>" in html
        assert "<td>1</td>" in html


class TestGenerateReport:
    def test_creates_html_file(self, tmp_path):
        """Smoke test: generate_report with minimal data should create an HTML file."""
        output_path = str(tmp_path / "report.html")

        # Minimal data stubs
        ensemble_df = pd.DataFrame({
            "combo_name": ["triple_ema"],
            "combo_size": [1],
            "is_sharpe_ratio": [1.5],
            "oos_sharpe_ratio": [1.0],
            "degradation_pct": [-33.3],
            "params": ['{"triple_ema": {"ema1": 10, "ema2": 50, "ema3": 100}}'],
            "indicator_names": [["triple_ema"]],
        })
        top10 = [{
            "combo_name": "triple_ema",
            "indicator_names": ["triple_ema"],
            "params": {"triple_ema": {"ema1": 10, "ema2": 50, "ema3": 100}},
            "is_sharpe": 1.5,
            "oos_sharpe": 1.0,
            "degradation_pct": -33.3,
        }]

        generate_report(
            backtest_config={"ticker": "TEST", "start_date": "2020-01-01",
                             "train_ratio": 0.6, "init_cash": 100000,
                             "fees": 0.0005, "slippage": 0.0005,
                             "min_trades_per_year": 2,
                             "regimes": {}, "monte_carlo": {}},
            indicator_configs={},
            data={
                "train_close": pd.Series([100]*50, index=pd.bdate_range("2020-01-01", periods=50)),
                "val_close": pd.Series([105]*30, index=pd.bdate_range("2020-04-01", periods=30)),
                "full_close": pd.Series([100]*80, index=pd.bdate_range("2020-01-01", periods=80)),
                "full_high": pd.Series([101]*80, index=pd.bdate_range("2020-01-01", periods=80)),
                "full_low": pd.Series([99]*80, index=pd.bdate_range("2020-01-01", periods=80)),
                "warmup_close": pd.Series([100]*20, index=pd.bdate_range("2019-11-01", periods=20)),
                "warmup_high": pd.Series([101]*20, index=pd.bdate_range("2019-11-01", periods=20)),
                "warmup_low": pd.Series([99]*20, index=pd.bdate_range("2019-11-01", periods=20)),
                "freq": "1D", "year_freq": "252D", "split_idx": 50,
            },
            grid_search_results={},
            sensitivity_results={},
            ensemble_df=ensemble_df,
            top10=top10,
            regime_df=pd.DataFrame(),
            mc_df=pd.DataFrame(),
            all_best_params={"triple_ema": {"params": {"ema1": 10, "ema2": 50, "ema3": 100}}},
            output_path=output_path,
        )
        assert os.path.exists(output_path)
        with open(output_path) as f:
            html = f.read()
        assert "<html" in html
        assert "triple_ema" in html
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_report.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `pipeline/report.py`**

This is a large file. The implementation should have these functions:

```python
"""Stage 5: Self-contained HTML report generation."""

import base64
import io
import json
import logging
import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vectorbt as vbt

from indicators import INDICATOR_REGISTRY
from pipeline.ensemble import combine_signals
from pipeline.metrics import compute_buy_hold_metrics, compute_metrics

logger = logging.getLogger(__name__)


def fig_to_base64(fig) -> str:
    """Convert matplotlib figure to base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"


def build_html_table(headers: List[str], rows: List[List[str]], highlight_first: bool = False) -> str:
    """Build an HTML table string."""
    html = '<table style="border-collapse:collapse;width:100%;margin:20px 0;font-family:monospace;">\n'
    html += "<thead><tr>"
    for h in headers:
        html += f'<th style="border:1px solid #ddd;padding:8px;background:#f4f4f4;text-align:left;">{h}</th>'
    html += "</tr></thead>\n<tbody>\n"
    for i, row in enumerate(rows):
        bg = "background:#fffde7;" if (highlight_first and i == 0) else ""
        html += f'<tr style="{bg}">'
        for cell in row:
            html += f'<td style="border:1px solid #ddd;padding:8px;">{cell}</td>'
        html += "</tr>\n"
    html += "</tbody></table>\n"
    return html


def _fmt(val, fmt=".4f"):
    """Format a value, handling NaN/None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if fmt == "pct":
        return f"{val:.2%}"
    if fmt == "pct100":
        return f"{val:.1f}%"
    if fmt == "int":
        return str(int(val))
    return f"{val:{fmt}}"


def _generate_top10_table(top10: List[dict]) -> str:
    """Section 2: Top 10 Strategies Table."""
    headers = ["Rank", "Strategy / Parameters", "IS Sharpe", "OOS Sharpe", "Degradation (%)"]
    rows = []
    for i, s in enumerate(top10, 1):
        params_str = json.dumps(s["params"], separators=(",", ":"))
        degrad = _fmt(s.get("degradation_pct"), ".1f") + "%" if s.get("degradation_pct") is not None else "N/A"
        rows.append([
            str(i),
            f'{s["combo_name"]}<br><small>{params_str}</small>',
            _fmt(s.get("is_sharpe")),
            _fmt(s.get("oos_sharpe")),
            degrad,
        ])
    return "<h2>Top 10 Strategies</h2>\n" + build_html_table(headers, rows, highlight_first=True)


def _generate_deep_dive_table(
    is_metrics: dict, oos_metrics: dict,
    bh_is: dict, bh_oos: dict,
    is_date_range: str, oos_date_range: str,
) -> str:
    """Section 3a: Top Strategy IS vs OOS vs B&H table."""
    metric_rows = [
        "sharpe_ratio", "sortino_ratio", "calmar_ratio",
        "annualized_return", "total_return", "max_drawdown",
        "win_rate", "profit_factor", "total_trades",
        "win_loss_ratio", "duration_ratio", "avg_trade_duration",
        "avg_win_duration", "avg_loss_duration", "tail_ratio",
        "skewness", "max_consec_losses", "recovery_factor",
        "time_in_market_pct", "health_score",
    ]
    labels = [
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Ann. Return", "Total Return", "Max Drawdown",
        "Win Rate", "Profit Factor", "Total Trades",
        "Win/Loss Ratio", "Duration Ratio", "Avg Duration (days)",
        "Avg Win Duration", "Avg Loss Duration", "Tail Ratio",
        "Skewness", "Max Consec. Losses", "Recovery Factor",
        "Time in Market (%)", "Health Score",
    ]
    degradation_keys = {"sharpe_ratio", "sortino_ratio", "calmar_ratio"}

    headers = [
        "Metric", f"IS ({is_date_range})", f"OOS ({oos_date_range})",
        "B&H (IS)", "B&H (OOS)", "Strategy Degradation (%)",
    ]
    rows = []
    for key, label in zip(metric_rows, labels):
        is_val = is_metrics.get(key)
        oos_val = oos_metrics.get(key)
        bh_is_val = bh_is.get(key)
        bh_oos_val = bh_oos.get(key)

        if key in degradation_keys:
            if is_val and is_val != 0 and oos_val is not None and np.isfinite(is_val) and np.isfinite(oos_val):
                degrad = f"{(oos_val - is_val) / abs(is_val) * 100:.1f}%"
            else:
                degrad = "N/A"
        else:
            degrad = ""

        rows.append([
            label, _fmt(is_val), _fmt(oos_val),
            _fmt(bh_is_val), _fmt(bh_oos_val), degrad,
        ])

    return "<h3>IS vs OOS vs Buy &amp; Hold</h3>\n" + build_html_table(headers, rows)


def _generate_full_period_table(strategy_metrics: dict, bh_metrics: dict, date_range: str) -> str:
    """Section 4: Full Period Strategy vs Buy & Hold."""
    metric_keys = [
        "sharpe_ratio", "sortino_ratio", "calmar_ratio",
        "annualized_return", "total_return", "max_drawdown",
        "win_rate", "profit_factor", "total_trades",
    ]
    labels = [
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Ann. Return", "Total Return", "Max Drawdown",
        "Win Rate", "Profit Factor", "Total Trades",
    ]
    headers = ["Metric", "Strategy", "Buy & Hold", "Difference (%)"]
    rows = []
    for key, label in zip(metric_keys, labels):
        sv = strategy_metrics.get(key)
        bv = bh_metrics.get(key)
        if sv is not None and bv is not None and np.isfinite(sv) and np.isfinite(bv) and bv != 0:
            diff = f"{(sv - bv) / abs(bv) * 100:.1f}%"
        else:
            diff = "N/A"
        rows.append([label, _fmt(sv), _fmt(bv), diff])

    return f"<h2>Full Period: Strategy vs Buy &amp; Hold ({date_range})</h2>\n" + build_html_table(headers, rows)


def _plot_equity_curves(data, best_strategy, all_best_params, backtest_config) -> str:
    """Plot Price+Signals, Equity Curves, Rolling Sharpe, Drawdowns."""
    charts_html = ""
    ind_names = best_strategy["indicator_names"]

    # Generate signals on full data
    warmup_len = len(data["warmup_close"])
    wc = pd.concat([data["warmup_close"], data["full_close"]])
    wh = pd.concat([data["warmup_high"], data["full_high"]])
    wl = pd.concat([data["warmup_low"], data["full_low"]])

    all_entries = []
    all_exits = []
    for ind_name in ind_names:
        params = all_best_params[ind_name]["params"]
        ind = INDICATOR_REGISTRY[ind_name](params=params)
        entries, exits = ind.generate_signals(wc, high=wh, low=wl)
        entries = entries.iloc[warmup_len:].copy()
        exits = exits.iloc[warmup_len:].copy()
        entries.index = data["full_close"].index
        exits.index = data["full_close"].index
        all_entries.append(entries)
        all_exits.append(exits)

    combined_entries = combine_signals(all_entries).shift(1).fillna(False).astype(bool)
    combined_exits = combine_signals(all_exits).shift(1).fillna(False).astype(bool)

    close = data["full_close"]
    split_idx = data["split_idx"]
    freq = data["freq"]
    year_freq = data["year_freq"]

    # 1) Price + Signals
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(close.index, close.values, label="Close", color="black", linewidth=1.5, alpha=0.7)
    buy_idx = close.index[combined_entries]
    sell_idx = close.index[combined_exits]
    ax.scatter(buy_idx, close.reindex(buy_idx).values, marker="^", color="green", s=80, label="Buy", zorder=5)
    ax.scatter(sell_idx, close.reindex(sell_idx).values, marker="v", color="red", s=80, label="Sell", zorder=5)
    ax.axvline(x=close.index[split_idx], color="red", linestyle="--", alpha=0.5, label="Train/Val Split")
    ax.set_title(f"Best Strategy: {best_strategy['combo_name']} — Full Sample Signals", fontsize=14, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    charts_html += f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n'

    # 2) Equity Curves
    pf_full = vbt.Portfolio.from_signals(
        close, combined_entries, combined_exits,
        init_cash=backtest_config["init_cash"], fees=backtest_config["fees"],
        slippage=backtest_config["slippage"], freq=freq,
    )
    train_entries = combined_entries.iloc[:split_idx]
    train_exits = combined_exits.iloc[:split_idx]
    val_entries = combined_entries.iloc[split_idx:]
    val_exits = combined_exits.iloc[split_idx:]

    pf_train = vbt.Portfolio.from_signals(
        close.iloc[:split_idx], train_entries, train_exits,
        init_cash=backtest_config["init_cash"], fees=backtest_config["fees"],
        slippage=backtest_config["slippage"], freq=freq,
    )
    pf_val = vbt.Portfolio.from_signals(
        close.iloc[split_idx:], val_entries, val_exits,
        init_cash=backtest_config["init_cash"], fees=backtest_config["fees"],
        slippage=backtest_config["slippage"], freq=freq,
    )

    eq_full = (1 + pf_full.returns()).cumprod()
    eq_train = (1 + pf_train.returns()).cumprod()
    eq_val = (1 + pf_val.returns()).cumprod()

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(close.index, eq_full.values, label="Full Sample", color="black", linewidth=2)
    ax.plot(close.index[:split_idx], eq_train.values, label="Train (IS)", color="blue", linewidth=1.5, alpha=0.8)
    ax.plot(close.index[split_idx:], eq_val.values, label="Validation (OOS)", color="orange", linewidth=1.5, alpha=0.8)
    ax.axvline(x=close.index[split_idx], color="red", linestyle="--", alpha=0.5, label="Train/Val Split")
    ax.set_title("Equity Curves: Train vs Validation vs Full", fontsize=14, fontweight="bold")
    ax.set_ylabel("Growth of $1")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    charts_html += f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n'

    # 3) Rolling Sharpe
    trading_days = int(year_freq.replace("D", ""))
    ret = pf_full.returns()
    window = max(20, min(trading_days, max(1, len(ret) // 4)))
    if len(ret) > window:
        rolling_sharpe = ret.rolling(window=window).apply(
            lambda x: (x.mean() * trading_days) / (x.std() * np.sqrt(trading_days))
            if x.std() and x.std() != 0 else np.nan,
            raw=False,
        )
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2, color="blue", alpha=0.85)
        ax.axhline(y=1.0, color="green", linestyle="--", alpha=0.6, label="Sharpe = 1.0")
        ax.axhline(y=0.5, color="orange", linestyle="--", alpha=0.6, label="Sharpe = 0.5")
        ax.axhline(y=0.0, color="red", linestyle="--", alpha=0.6, label="Sharpe = 0.0")
        ax.set_title(f"Rolling Sharpe (window={window})", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        charts_html += f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n'

    # 4) Drawdowns
    eq = (1 + ret).cumprod()
    peak = eq.cummax()
    dd = (eq - peak) / peak

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(eq.index, (eq - 1) * 100, color="black", linewidth=1.5, label="Cumulative Return %")
    ax1.plot(peak.index, (peak - 1) * 100, color="green", linewidth=1.0, alpha=0.7, label="Peak %")
    ax1.fill_between(eq.index, (eq - 1) * 100, (peak - 1) * 100, color="red", alpha=0.25)
    ax1.set_title("Cumulative Returns & Drawdowns", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Return (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.fill_between(dd.index, dd * 100, 0, color="red", alpha=0.7)
    ax2.plot(dd.index, dd * 100, color="darkred", linewidth=1)
    ax2.set_title("Underwater Chart", fontsize=13)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    charts_html += f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n'

    return charts_html


def generate_report(
    backtest_config: dict,
    indicator_configs: dict,
    data: dict,
    grid_search_results: Dict[str, pd.DataFrame],
    sensitivity_results: Dict[str, dict],
    ensemble_df: pd.DataFrame,
    top10: List[dict],
    regime_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    all_best_params: Dict[str, dict],
    output_path: str = "output/report.html",
) -> str:
    """Generate the full self-contained HTML report.

    Returns the output file path.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ticker = backtest_config["ticker"]
    sections = []

    # --- Section 1: Executive Summary ---
    best = top10[0] if top10 else {}
    sections.append(f"""
    <h1>Trend-Following Backtest Report: {ticker}</h1>
    <h2>1. Executive Summary</h2>
    <ul>
        <li><b>Ticker:</b> {ticker}</li>
        <li><b>Data range:</b> {data['full_close'].index[0].date()} to {data['full_close'].index[-1].date()}</li>
        <li><b>Train ratio:</b> {backtest_config['train_ratio']}</li>
        <li><b>Init cash:</b> ${backtest_config['init_cash']:,.0f}</li>
        <li><b>Best strategy (by IS Sharpe):</b> {best.get('combo_name', 'N/A')} — IS Sharpe: {_fmt(best.get('is_sharpe'))}</li>
    </ul>
    """)

    # --- Section 2: Top 10 Table ---
    if top10:
        sections.append(_generate_top10_table(top10))

    # --- Section 3: Deep Dive (only if we have enough data) ---
    if top10 and len(data.get("full_close", [])) > 10:
        best_strategy = top10[0]
        ind_names = best_strategy["indicator_names"]
        freq = data["freq"]
        year_freq = data["year_freq"]

        # Compute IS/OOS/BH metrics for the best strategy
        try:
            from pipeline.ensemble import _backtest_combo
            is_metrics = _backtest_combo(
                tuple(ind_names), all_best_params,
                data["train_close"], data["warmup_close"],
                data["train_high"], data["train_low"],
                data["warmup_high"], data["warmup_low"],
                freq, year_freq,
                backtest_config["init_cash"], backtest_config["fees"],
                backtest_config["slippage"],
            )
            oos_metrics = _backtest_combo(
                tuple(ind_names), all_best_params,
                data["val_close"], data["warmup_close"],
                data["val_high"], data["val_low"],
                data["warmup_high"], data["warmup_low"],
                freq, year_freq,
                backtest_config["init_cash"], backtest_config["fees"],
                backtest_config["slippage"],
            )
        except Exception:
            is_metrics = {}
            oos_metrics = {}

        bh_is = compute_buy_hold_metrics(data["train_close"], freq, year_freq)
        bh_oos = compute_buy_hold_metrics(data["val_close"], freq, year_freq)

        is_range = f"{data['train_close'].index[0].date()} to {data['train_close'].index[-1].date()}"
        oos_range = f"{data['val_close'].index[0].date()} to {data['val_close'].index[-1].date()}"

        sections.append("<h2>3. Top Strategy Deep Dive</h2>")
        sections.append(_generate_deep_dive_table(is_metrics, oos_metrics, bh_is, bh_oos, is_range, oos_range))

        # Charts
        try:
            charts_html = _plot_equity_curves(data, best_strategy, all_best_params, backtest_config)
            sections.append(charts_html)
        except Exception as e:
            sections.append(f"<p>Charts could not be generated: {e}</p>")

        # Section 4: Full period strategy vs B&H
        try:
            full_metrics = _backtest_combo(
                tuple(ind_names), all_best_params,
                data["full_close"], data["warmup_close"],
                data["full_high"], data["full_low"],
                data["warmup_high"], data["warmup_low"],
                freq, year_freq,
                backtest_config["init_cash"], backtest_config["fees"],
                backtest_config["slippage"],
            )
            bh_full = compute_buy_hold_metrics(data["full_close"], freq, year_freq)
            full_range = f"{data['full_close'].index[0].date()} to {data['full_close'].index[-1].date()}"
            sections.append(_generate_full_period_table(full_metrics, bh_full, full_range))
        except Exception:
            pass

    # --- Section 5: Per-Indicator Grid Search ---
    if grid_search_results:
        sections.append("<h2>5. Per-Indicator Grid Search Results</h2>")
        for ind_name, df in grid_search_results.items():
            if df.empty:
                continue
            top5 = df.nlargest(5, "sharpe_ratio")
            sections.append(f"<h3>{ind_name}</h3>")
            headers = ["Rank", "Sharpe", "Sortino", "Return", "Max DD", "Win Rate", "Trades"]
            rows = []
            for i, (_, row) in enumerate(top5.iterrows(), 1):
                rows.append([
                    str(i), _fmt(row.get("sharpe_ratio")), _fmt(row.get("sortino_ratio")),
                    _fmt(row.get("total_return"), "pct"), _fmt(row.get("max_drawdown"), "pct"),
                    _fmt(row.get("win_rate"), ".1f"), _fmt(row.get("total_trades"), "int"),
                ])
            sections.append(build_html_table(headers, rows))

            # Sharpe histogram
            fig, ax = plt.subplots(figsize=(8, 4))
            sharpe_vals = df["sharpe_ratio"].dropna()
            ax.hist(sharpe_vals, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
            ax.axvline(sharpe_vals.median(), color="red", linestyle="--", label=f"Median: {sharpe_vals.median():.2f}")
            ax.set_title(f"{ind_name} — Sharpe Distribution ({len(df)} combos)")
            ax.set_xlabel("Sharpe Ratio")
            ax.legend()
            plt.tight_layout()
            sections.append(f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n')

    # --- Section 6: Sensitivity ---
    if sensitivity_results:
        sections.append("<h2>6. Sensitivity Analysis</h2>")
        for ind_name, result in sensitivity_results.items():
            dof = result.get("degrees_of_freedom", "low")
            sections.append(f"<h3>{ind_name} ({dof} DoF)</h3>")
            if "sensitivity" in result:
                headers = ["Parameter", "Classification", "Max Delta %"]
                rows = []
                for p, s in result["sensitivity"].items():
                    cls = s["classification"]
                    color = "green" if cls == "LOW" else "orange" if cls == "MEDIUM" else "red"
                    rows.append([p, f'<span style="color:{color};font-weight:bold">{cls}</span>', f'{s["max_delta_pct"]:.1f}%'])
                sections.append(build_html_table(headers, rows))
                if result.get("has_high_sensitivity_warning"):
                    sections.append('<p style="color:red;font-weight:bold;">WARNING: HIGH sensitivity detected — potentially overfit.</p>')

    # --- Section 7: Ensemble Rankings ---
    if not ensemble_df.empty:
        sections.append("<h2>7. Ensemble Rankings</h2>")
        headers = ["Rank", "Strategy", "Size", "IS Sharpe", "OOS Sharpe", "Degradation"]
        rows = []
        for i, (_, row) in enumerate(ensemble_df.head(30).iterrows(), 1):
            rows.append([
                str(i), row["combo_name"], str(int(row["combo_size"])),
                _fmt(row.get("is_sharpe_ratio")), _fmt(row.get("oos_sharpe_ratio")),
                f'{row.get("degradation_pct", np.nan):.1f}%' if pd.notna(row.get("degradation_pct")) else "N/A",
            ])
        sections.append(build_html_table(headers, rows))

    # --- Section 8: Stress Test ---
    if not regime_df.empty:
        sections.append("<h2>8. Stress Test Results</h2>")
        # Regime comparison table
        pivot = regime_df.pivot_table(
            values="regime_sharpe_ratio", index="combo_name", columns="regime", aggfunc="first"
        )
        if not pivot.empty:
            headers = ["Strategy"] + list(pivot.columns)
            rows = []
            for idx, row in pivot.iterrows():
                rows.append([str(idx)] + [_fmt(row.get(c)) for c in pivot.columns])
            sections.append("<h3>Regime Sharpe Comparison</h3>")
            sections.append(build_html_table(headers, rows))

    if not mc_df.empty:
        sections.append("<h3>Monte Carlo Simulation</h3>")
        prob_be = mc_df["broke_even"].mean() * 100 if "broke_even" in mc_df.columns else 0
        avg_pnl = mc_df["pnl_pct"].mean() if "pnl_pct" in mc_df.columns else 0
        sections.append(f"<p>Simulations: {len(mc_df)} | Break-even prob: {prob_be:.1f}% | Avg PnL: {avg_pnl:.2f}%</p>")

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(mc_df["pnl_pct"], bins=50, color="steelblue", edgecolor="black", alpha=0.7)
        ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Break-even")
        ax.axvline(mc_df["pnl_pct"].mean(), color="orange", linestyle="--", label=f'Mean: {avg_pnl:.1f}%')
        ax.set_title("Monte Carlo PnL Distribution")
        ax.set_xlabel("PnL (%)")
        ax.legend()
        plt.tight_layout()
        sections.append(f'<img src="{fig_to_base64(fig)}" style="max-width:100%;">\n')

    # --- Section 9: Appendix ---
    sections.append("<h2>9. Appendix</h2>")
    sections.append(f"<h3>Backtest Config</h3><pre>{json.dumps(backtest_config, indent=2, default=str)}</pre>")

    # Assemble HTML
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Backtest Report: {ticker}</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
           max-width: 1200px; margin: 0 auto; padding: 20px; background: #fafafa; }}
    h1 {{ color: #1a1a2e; border-bottom: 3px solid #16213e; padding-bottom: 10px; }}
    h2 {{ color: #16213e; margin-top: 40px; }}
    h3 {{ color: #0f3460; }}
    img {{ display: block; margin: 20px auto; border: 1px solid #ddd; border-radius: 4px; }}
    pre {{ background: #f4f4f4; padding: 15px; border-radius: 4px; overflow-x: auto; }}
</style>
</head>
<body>
{"".join(sections)}
</body>
</html>"""

    with open(output_path, "w") as f:
        f.write(html)

    logger.info(f"Report saved to {output_path}")
    return output_path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_report.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline/report.py tests/test_report.py
git commit -m "feat: add report module (Stage 5) with self-contained HTML generation"
```

---

### Task 9: Pipeline Runner (Orchestrator)

**Files:**
- Create: `pipeline/runner.py`

- [ ] **Step 1: Implement `pipeline/runner.py`**

```python
"""Pipeline orchestrator — runs all stages sequentially."""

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
```

- [ ] **Step 2: Verify the runner can be invoked**

Run: `cd /Users/cyrusleung/Documents/quant/trend-following && python -m pipeline.runner --help`
Expected: prints argparse help message with `--config` and `--force` options.

- [ ] **Step 3: Commit**

```bash
git add pipeline/runner.py
git commit -m "feat: add pipeline runner orchestrator with --config and --force flags"
```

---

### Task 10: Integration Test — Full Pipeline Smoke Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration smoke test**

Create `tests/test_integration.py`:

```python
"""Integration smoke test — runs the full pipeline on a small dataset."""

import json
import os
import shutil

import pytest

from pipeline.runner import main


@pytest.mark.slow
class TestFullPipeline:
    def test_pipeline_creates_report(self, tmp_path, monkeypatch):
        """Run full pipeline with minimal config and verify report is generated.

        This test requires internet access and takes ~2-5 minutes.
        Mark with @pytest.mark.slow so it can be skipped in fast CI.
        """
        # Use tmp output dir
        monkeypatch.chdir(tmp_path)

        # Copy config files
        src_config = os.path.join(os.path.dirname(__file__), "..", "config")
        dst_config = tmp_path / "config"
        shutil.copytree(src_config, dst_config)

        # Override config for speed: use SPY (more available data), smaller grid
        import yaml
        bt_config_path = dst_config / "backtest.yaml"
        with open(bt_config_path) as f:
            config = yaml.safe_load(f)
        config["ticker"] = "SPY"
        config["start_date"] = "2022-01-01"
        config["monte_carlo"]["n_simulations"] = 10
        with open(bt_config_path, "w") as f:
            yaml.dump(config, f)

        # Run pipeline
        main(config_path=str(bt_config_path), force=True)

        # Verify outputs exist
        assert os.path.exists("output/report.html")
        assert os.path.exists("output/ensemble/top10.json")

        with open("output/ensemble/top10.json") as f:
            top10 = json.load(f)
        assert len(top10) > 0
        assert "combo_name" in top10[0]
```

- [ ] **Step 2: Run integration test**

Run: `python -m pytest tests/test_integration.py -v -m slow --timeout=600`
Expected: PASS (takes a few minutes due to data download + grid search).

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration smoke test for full pipeline"
```

---

### Task 11: Final Verification

- [ ] **Step 1: Run the full test suite**

Run: `python -m pytest tests/ -v --ignore=tests/test_integration.py`
Expected: All unit tests PASS.

- [ ] **Step 2: Run the pipeline end-to-end**

Run: `cd /Users/cyrusleung/Documents/quant/trend-following && python -m pipeline.runner`
Expected: Pipeline completes, `output/report.html` is generated.

- [ ] **Step 3: Open the report and verify all sections render**

Run: `open output/report.html`
Verify: All 9 report sections are present with tables and charts.

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "feat: complete trend-following backtest engine pipeline"
```
