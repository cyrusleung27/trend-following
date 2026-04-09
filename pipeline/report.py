"""Stage 5: Self-contained HTML report generation."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vectorbt as vbt

from pipeline.ensemble import combine_signals
from pipeline.metrics import compute_buy_hold_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy indicator registry import
# ---------------------------------------------------------------------------

def _get_registry():
    from indicators import INDICATOR_REGISTRY  # noqa: PLC0415
    return INDICATOR_REGISTRY


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Report section generators
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------------

def _plot_equity_curves(data, best_strategy, all_best_params, backtest_config) -> str:
    """Plot Price+Signals, Equity Curves, Rolling Sharpe, Drawdowns."""
    registry = _get_registry()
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
        ind = registry[ind_name](params=params)
        entries, exits = ind.generate_signals(wc, high=wh, low=wl)
        entries = entries.iloc[warmup_len:].copy()
        exits = exits.iloc[warmup_len:].copy()
        entries.index = data["full_close"].index
        exits.index = data["full_close"].index
        all_entries.append(entries)
        all_exits.append(exits)

    combined_entries = combine_signals(all_entries).shift(1).infer_objects(copy=False).fillna(False).astype(bool)
    combined_exits = combine_signals(all_exits).shift(1).infer_objects(copy=False).fillna(False).astype(bool)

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


# ---------------------------------------------------------------------------
# Main report generator
# ---------------------------------------------------------------------------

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
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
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
            from pipeline.ensemble import _backtest_combo  # noqa: PLC0415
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
            logger.warning("Could not compute IS/OOS metrics for deep dive", exc_info=True)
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
            logger.warning("Could not compute full-period comparison", exc_info=True)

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

    out.write_text(html)

    logger.info(f"Report saved to {output_path}")
    return output_path
