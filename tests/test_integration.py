"""Integration smoke test — runs the full pipeline on a small dataset."""

from __future__ import annotations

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
