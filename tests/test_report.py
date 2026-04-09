"""Tests for pipeline.report module."""

from __future__ import annotations

from pathlib import Path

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
        assert ">A</th>" in html
        assert ">1</td>" in html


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
                "train_close": pd.Series([100]*50, index=pd.date_range("2020-01-01", periods=50, freq="D")),
                "val_close": pd.Series([105]*30, index=pd.date_range("2020-04-01", periods=30, freq="D")),
                "full_close": pd.Series([100]*80, index=pd.date_range("2020-01-01", periods=80, freq="D")),
                "full_high": pd.Series([101]*80, index=pd.date_range("2020-01-01", periods=80, freq="D")),
                "full_low": pd.Series([99]*80, index=pd.date_range("2020-01-01", periods=80, freq="D")),
                "warmup_close": pd.Series([100]*20, index=pd.date_range("2019-11-01", periods=20, freq="D")),
                "warmup_high": pd.Series([101]*20, index=pd.date_range("2019-11-01", periods=20, freq="D")),
                "warmup_low": pd.Series([99]*20, index=pd.date_range("2019-11-01", periods=20, freq="D")),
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
        assert Path(output_path).exists()
        html = Path(output_path).read_text()
        assert "<html" in html
        assert "triple_ema" in html
