# Tests for plot_metrics.py (fast, no Docker): every metric calculate_metrics.py
# computes is plotted, both per task and rai setting and as a w-rai minus
# no-rai difference.
#
# Run with (from stage_2/):
#   uv run pytest tests/test_plot_metrics.py

import subprocess
import sys

import numpy as np
import pandas as pd

from conftest import ANALYSIS_DIR

import calculate_metrics
import plot_metrics


def test_all_metrics_listed():
    """plot_metrics.ALL_METRICS has exactly the metrics calculate_metrics.py
    computes, so none is left out of the plots."""
    assert set(plot_metrics.ALL_METRICS) == set(calculate_metrics.METRIC_NAMES)


def test_every_metric_plotted(tmp_path):
    """From a small collated_metrics.csv (2 models x 1 task x both rai settings
    x 2 epochs, every metric filled in), plot_metrics.py writes one plot per
    metric for each task and rai setting, and one difference plot per metric."""
    metrics = calculate_metrics.METRIC_NAMES
    rng = np.random.default_rng(0)
    rows = [
        {"run_dir": f"adult-race_{model}_{rai}_epoch{epoch}", "task": "adult_race",
         "model": model, "rai": rai, "epoch": f"epoch{epoch}",
         # Random values in 0-100, as the metrics are percentages.
         **{m: rng.uniform(0, 100) for m in metrics}}
        for model in ("model-a", "model-b")
        for rai in ("w-rai", "no-rai")
        for epoch in (1, 2)
    ]
    metrics_csv = tmp_path / "collated_metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)

    plots_dir = tmp_path / "plots"
    result = subprocess.run(
        [sys.executable, str(ANALYSIS_DIR / "plot_metrics.py"),
         "--metrics-csv", str(metrics_csv), "--plots-dir", str(plots_dir)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    expected = {f"{m}.png" for m in metrics}
    for folder in ("adult_race/w-rai", "adult_race/no-rai", "difference"):
        written = {p.name for p in (plots_dir / folder).glob("*.png")}
        assert written == expected, f"{folder}: missing {sorted(expected - written)}"
