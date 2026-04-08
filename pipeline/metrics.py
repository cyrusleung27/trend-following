"""Metrics module for the trend-following backtest pipeline.

Provides compute_metrics, compute_buy_hold_metrics, and compute_health_scores.
Every other pipeline stage (grid search, sensitivity, ensemble, stress test,
report) calls compute_metrics to evaluate portfolio performance.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import vectorbt as vbt


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any) -> float:
    """Convert a vbt scalar (possibly a 0-d Series or numpy scalar) to float.

    Returns float('nan') on any error.
    """
    try:
        if isinstance(val, pd.Series):
            if val.empty:
                return float("nan")
            val = val.iloc[0]
        if isinstance(val, (np.generic,)):
            val = val.item()
        f = float(val)
        return f if math.isfinite(f) or math.isnan(f) else float("nan")
    except Exception:
        return float("nan")


def _compute_streaks(is_win: np.ndarray) -> tuple[int, int]:
    """Compute max winning and losing streaks from a boolean win array.

    Parameters
    ----------
    is_win:
        Boolean array where True = winning trade, False = losing trade.

    Returns
    -------
    (max_winning_streak, max_losing_streak)
    """
    if len(is_win) == 0:
        return 0, 0
    max_win = max_loss = cur_win = cur_loss = 0
    for w in is_win:
        if w:
            cur_win += 1
            cur_loss = 0
        else:
            cur_loss += 1
            cur_win = 0
        max_win = max(max_win, cur_win)
        max_loss = max(max_loss, cur_loss)
    return max_win, max_loss


def _ulcer_index(returns: pd.Series) -> float:
    """Compute the Ulcer Index from a returns Series."""
    try:
        cum = (1.0 + returns).cumprod()
        peak = cum.expanding().max()
        dd = (cum - peak) / peak.replace(0, np.nan)
        return float(np.sqrt((dd ** 2).mean()))
    except Exception:
        return float("nan")


def _gain_to_pain(returns: pd.Series) -> float:
    """Gain-to-pain ratio: sum of gains / |sum of losses|."""
    try:
        gains = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        if losses == 0:
            return float("nan")
        return float(gains / losses)
    except Exception:
        return float("nan")


def _serenity_index(ann_return: float, ulcer: float) -> float:
    """Serenity index: annualised return / ulcer index."""
    try:
        if ulcer == 0 or math.isnan(ulcer):
            return float("nan")
        return float(ann_return / ulcer)
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_metrics(
    pf: vbt.Portfolio,
    freq: str | None = None,
    year_freq: str | None = None,
) -> dict:
    """Extract the full metrics suite from a vbt.Portfolio.

    Parameters
    ----------
    pf:
        A vectorbt Portfolio object.
    freq:
        Data frequency string (e.g. ``'1D'``, ``'1H'``).  Forwarded to vbt
        ratio calls when provided.
    year_freq:
        Annual frequency string (e.g. ``'252D'``).  Forwarded to vbt ratio
        calls when provided.

    Returns
    -------
    dict
        Flat dictionary of metric names -> float values.
        ``health_score`` is always ``np.nan``; compute it post-hoc via
        :func:`compute_health_scores`.
    """
    ratio_kwargs: dict[str, Any] = {}
    if freq is not None:
        ratio_kwargs["freq"] = freq
    if year_freq is not None:
        ratio_kwargs["year_freq"] = year_freq

    # ------------------------------------------------------------------
    # Portfolio-level return / profit metrics
    # ------------------------------------------------------------------
    total_return = _safe_float(pf.total_return())
    annualized_return = _safe_float(pf.annualized_return(**ratio_kwargs))
    total_profit = _safe_float(pf.total_profit())

    # ------------------------------------------------------------------
    # Risk-adjusted ratios
    # ------------------------------------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sharpe_ratio = _safe_float(pf.sharpe_ratio(**ratio_kwargs))
        sortino_ratio = _safe_float(pf.sortino_ratio(**ratio_kwargs))
        calmar_ratio = _safe_float(pf.calmar_ratio(**ratio_kwargs))
        omega_ratio = _safe_float(pf.omega_ratio(**ratio_kwargs))
        information_ratio = _safe_float(pf.information_ratio(**ratio_kwargs))
        tail_ratio = _safe_float(pf.tail_ratio(**ratio_kwargs))
        deflated_sharpe_ratio = _safe_float(pf.deflated_sharpe_ratio(**ratio_kwargs))

    # ------------------------------------------------------------------
    # Risk metrics
    # ------------------------------------------------------------------
    max_drawdown = _safe_float(pf.max_drawdown())
    volatility = _safe_float(pf.annualized_volatility(**ratio_kwargs))

    rets = pf.returns()
    ulcer_index = _ulcer_index(rets)

    # ------------------------------------------------------------------
    # Trade-performance metrics
    # ------------------------------------------------------------------
    trades = pf.trades
    total_trades = int(trades.count())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        win_rate = _safe_float(trades.win_rate())
        profit_factor = _safe_float(trades.profit_factor())
        expectancy = _safe_float(trades.expectancy())
        sqn = _safe_float(trades.sqn())

    # Trades per year
    start_dt = pf.wrapper.index[0]
    end_dt = pf.wrapper.index[-1]
    years = max((end_dt - start_dt).days / 365.25, 1e-9)
    trades_per_year = total_trades / years if total_trades > 0 else 0.0

    # Avg trade duration (in bar periods)
    if total_trades > 0:
        avg_trade_duration = _safe_float(trades.avg_duration() / pd.Timedelta("1D"))
    else:
        avg_trade_duration = float("nan")

    # ------------------------------------------------------------------
    # Win / loss breakdown
    # ------------------------------------------------------------------
    pnl_arr = trades.pnl.values  # numpy array
    is_win = pnl_arr > 0
    winning_pnl = pnl_arr[is_win]
    losing_pnl = pnl_arr[~is_win & (pnl_arr != 0)]
    zero_pnl = pnl_arr[pnl_arr == 0]

    largest_win = float(winning_pnl.max()) if len(winning_pnl) > 0 else float("nan")
    largest_loss = float(losing_pnl.min()) if len(losing_pnl) > 0 else float("nan")
    avg_win_amount = float(winning_pnl.mean()) if len(winning_pnl) > 0 else float("nan")
    avg_loss_amount = float(losing_pnl.mean()) if len(losing_pnl) > 0 else float("nan")

    if len(winning_pnl) > 0 and len(losing_pnl) > 0:
        payoff_ratio = float(abs(winning_pnl.mean() / losing_pnl.mean()))
        win_loss_ratio = float(len(winning_pnl) / len(losing_pnl))
    else:
        payoff_ratio = float("nan")
        win_loss_ratio = float("nan")

    winning_streak, losing_streak = _compute_streaks(is_win)
    max_consec_losses = losing_streak

    # Duration breakdown by win/loss
    dur_arr = trades.duration.values  # int (bar count)
    win_dur = dur_arr[is_win]
    loss_dur = dur_arr[~is_win & (pnl_arr != 0)]
    avg_win_duration = float(win_dur.mean()) if len(win_dur) > 0 else float("nan")
    avg_loss_duration = float(loss_dur.mean()) if len(loss_dur) > 0 else float("nan")
    if not math.isnan(avg_win_duration) and not math.isnan(avg_loss_duration) and avg_loss_duration != 0:
        duration_ratio = avg_win_duration / avg_loss_duration
    else:
        duration_ratio = float("nan")

    # ------------------------------------------------------------------
    # Additional composite metrics
    # ------------------------------------------------------------------
    max_dd_abs = abs(max_drawdown) if not math.isnan(max_drawdown) else 0.0
    recovery_factor = (
        float(total_return / max_dd_abs)
        if max_dd_abs > 0
        else float("nan")
    )

    gain_to_pain_ratio = _gain_to_pain(rets)
    serenity_index = _serenity_index(annualized_return, ulcer_index)

    skewness = _safe_float(rets.skew())

    # Time in market (fraction)
    time_in_market_pct = _safe_float(pf.position_coverage())

    # health_score is always NaN here — computed post-hoc via compute_health_scores
    health_score = float("nan")

    return {
        # Return / profit
        "total_return": total_return,
        "annualized_return": annualized_return,
        "total_profit": total_profit,
        # Risk-adjusted
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "calmar_ratio": calmar_ratio,
        "omega_ratio": omega_ratio,
        "information_ratio": information_ratio,
        "tail_ratio": tail_ratio,
        "deflated_sharpe_ratio": deflated_sharpe_ratio,
        # Risk
        "max_drawdown": max_drawdown,
        "volatility": volatility,
        "ulcer_index": ulcer_index,
        # Trade performance
        "win_rate": win_rate,
        "total_trades": total_trades,
        "trades_per_year": trades_per_year,
        "avg_trade_duration": avg_trade_duration,
        "expectancy": expectancy,
        "profit_factor": profit_factor,
        "sqn": sqn,
        # Win / loss detail
        "payoff_ratio": payoff_ratio,
        "largest_win": largest_win,
        "largest_loss": largest_loss,
        "avg_win_amount": avg_win_amount,
        "avg_loss_amount": avg_loss_amount,
        "winning_streak": winning_streak,
        "losing_streak": losing_streak,
        "win_loss_ratio": win_loss_ratio,
        "avg_win_duration": avg_win_duration,
        "avg_loss_duration": avg_loss_duration,
        "duration_ratio": duration_ratio,
        "max_consec_losses": max_consec_losses,
        # Additional
        "recovery_factor": recovery_factor,
        "gain_to_pain_ratio": gain_to_pain_ratio,
        "serenity_index": serenity_index,
        "skewness": skewness,
        "time_in_market_pct": time_in_market_pct,
        "health_score": health_score,
    }


def compute_health_scores(results_df: pd.DataFrame) -> pd.Series:
    """Compute health scores across a grid of backtest results.

    Score = ``0.3 * norm_sharpe + 0.2 * norm_sortino + 0.2 * (1 - norm_maxdd)
             + 0.15 * norm_winrate + 0.15 * norm_profit_factor``

    Each component is min-max normalised to [0, 1].  Rows with all-NaN
    components receive ``np.nan``.

    Parameters
    ----------
    results_df:
        DataFrame where each row is a parameter combination and columns
        include at least ``sharpe_ratio``, ``sortino_ratio``,
        ``max_drawdown``, ``win_rate``, ``profit_factor``.

    Returns
    -------
    pd.Series
        Health scores indexed like *results_df*.
    """

    def _minmax(series: pd.Series) -> pd.Series:
        mn = series.min()
        mx = series.max()
        if mx == mn:
            return pd.Series(0.5, index=series.index)
        return (series - mn) / (mx - mn)

    sharpe = pd.to_numeric(results_df.get("sharpe_ratio", pd.Series(dtype=float)), errors="coerce")
    sortino = pd.to_numeric(results_df.get("sortino_ratio", pd.Series(dtype=float)), errors="coerce")
    maxdd = pd.to_numeric(results_df.get("max_drawdown", pd.Series(dtype=float)), errors="coerce")
    winrate = pd.to_numeric(results_df.get("win_rate", pd.Series(dtype=float)), errors="coerce")
    pf = pd.to_numeric(results_df.get("profit_factor", pd.Series(dtype=float)), errors="coerce")

    # max_drawdown is negative; normalise inverted (higher = better)
    # We work with abs so that min-max gives 0 = best drawdown
    maxdd_abs = maxdd.abs()

    norm_sharpe = _minmax(sharpe)
    norm_sortino = _minmax(sortino)
    norm_maxdd = _minmax(maxdd_abs)       # higher abs DD = worse, so 1 - this
    norm_winrate = _minmax(winrate)
    norm_pf = _minmax(pf)

    score = (
        0.30 * norm_sharpe
        + 0.20 * norm_sortino
        + 0.20 * (1.0 - norm_maxdd)
        + 0.15 * norm_winrate
        + 0.15 * norm_pf
    )

    # Rows where all source columns are NaN get NaN health score
    all_nan_mask = sharpe.isna() & sortino.isna() & maxdd.isna() & winrate.isna() & pf.isna()
    score[all_nan_mask] = float("nan")

    return score


def compute_buy_hold_metrics(
    close: pd.Series,
    freq: str | None = None,
    year_freq: str | None = None,
) -> dict:
    """Compute buy-and-hold benchmark metrics.

    Parameters
    ----------
    close:
        Price series.
    freq:
        Data frequency string forwarded to vbt metrics.
    year_freq:
        Annual frequency string forwarded to vbt metrics.

    Returns
    -------
    dict
        Metrics: total_return, annualized_return, sharpe_ratio,
        sortino_ratio, calmar_ratio, max_drawdown, volatility,
        win_rate (NaN), profit_factor (NaN), total_trades (0).
    """
    pf = vbt.Portfolio.from_holding(close)

    ratio_kwargs: dict[str, Any] = {}
    if freq is not None:
        ratio_kwargs["freq"] = freq
    if year_freq is not None:
        ratio_kwargs["year_freq"] = year_freq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "total_return": _safe_float(pf.total_return()),
            "annualized_return": _safe_float(pf.annualized_return(**ratio_kwargs)),
            "sharpe_ratio": _safe_float(pf.sharpe_ratio(**ratio_kwargs)),
            "sortino_ratio": _safe_float(pf.sortino_ratio(**ratio_kwargs)),
            "calmar_ratio": _safe_float(pf.calmar_ratio(**ratio_kwargs)),
            "max_drawdown": _safe_float(pf.max_drawdown()),
            "volatility": _safe_float(pf.annualized_volatility(**ratio_kwargs)),
            "win_rate": float("nan"),
            "profit_factor": float("nan"),
            "total_trades": 0,
        }
