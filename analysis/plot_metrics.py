# Plot every metric of every task, comparing models, averaged over epochs.
#
# Reads outputs/collated_metrics.csv (made by run_analysis.sh / collate_metrics.py:
# one row per run, i.e. per task x model x rai x epoch) and, for each task and
# each rai setting (w-rai = with RAI information, no-rai = without), makes one
# bar chart per calculated metric (all 21, performance and fairness; see
# ALL_METRICS):
#   - one bar per model, its height the metric's mean over that model's epochs;
#   - an error bar of +/- one standard deviation over the epochs (only when the
#     model has 2 or more epochs);
#   - the mean and the number of epochs (n) written above each bar.
# Each model keeps the same colour in every plot.
# A metric no run has a value for (e.g. abpc, which can't be computed for
# constant predictions) can't be plotted: it is skipped and listed on screen.
#
# Files written (folders named by the task, then the rai setting):
#   outputs/plots/<task>/<rai>/<metric>.png   e.g. outputs/plots/adult_race/w-rai/dp.png,
#                                             .../acc.png
#   outputs/plots/<task>/<rai>/summary.csv    mean, std and n per model and metric
# (the plots folder sits next to the run folders it summarises)
#
# It also plots the effect of the RAI information (see plot_differences), one
# bar chart per calculated metric (all 21, performance and fairness):
#   - for each model and task: the metric's mean over the w-rai epochs minus
#     its mean over the no-rai epochs (only tasks with runs in both settings);
#   - one bar per model: the mean of those differences over tasks, error bar =
#     +/- one standard deviation over tasks, n = number of tasks;
#   - positive = the metric is higher with RAI information.
#   outputs/plots/difference/<metric>.png     e.g. outputs/plots/difference/dp.png
#   outputs/plots/difference/per_task.csv     the difference per model, task and metric
#   outputs/plots/difference/summary.csv      mean, std and n (tasks) per model and metric
#
# Run with (after bash run_analysis.sh):
#   uv run python plot_metrics.py
#   uv run python plot_metrics.py --metrics-csv outputs/collated_metrics.csv --plots-dir outputs/plots

import argparse
from pathlib import Path

import matplotlib

# Draw to files only (no window), so this also works over SSH.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# The fairness metrics computed by calculate_metrics.py (from
# evaluation/metrics.py), with a readable name and which direction is fairer.
# All are percentages.
FAIRNESS_METRICS = {
    "dp": ("Demographic parity difference", "lower is fairer"),
    "dpe": ("Demographic parity difference (no threshold)", "lower is fairer"),
    "aucp": ("AUC parity difference", "lower is fairer"),
    "eopp": ("Equal opportunity difference", "lower is fairer"),
    "eoppe": ("Equal opportunity difference (no threshold)", "lower is fairer"),
    "eodd": ("Equalized odds difference", "lower is fairer"),
    "eodde": ("Equalized odds difference (no threshold)", "lower is fairer"),
    "prule": ("p% rule", "higher is fairer, 100 = parity"),
    "prulee": ("p% rule (no threshold)", "higher is fairer, 100 = parity"),
    "abcc": ("Area between CDF curves (ABCC)", "lower is fairer"),
    "abpc": ("Area between probability density curves (ABPC)", "lower is fairer"),
    "accp": ("Accuracy parity difference", "lower is fairer"),
    "ppv": ("Predictive parity difference", "lower is fairer"),
    "bfp": ("Balance for positive class difference", "lower is fairer"),
    "bfn": ("Balance for negative class difference", "lower is fairer"),
}

# The performance metrics (also calculated by calculate_metrics.py). All are
# percentages; higher is better.
PERFORMANCE_METRICS = {
    "acc": ("Accuracy", "higher is better"),
    "ap": ("Average precision", "higher is better"),
    "precision": ("Precision", "higher is better"),
    "recall": ("Recall", "higher is better"),
    "f1": ("F1 score", "higher is better"),
    "auc": ("ROC AUC", "higher is better"),
}

# Every calculated metric: (readable name, which direction is better/fairer).
# Both the per-task plots and the difference plots plot all of these; they
# must match calculate_metrics.METRIC_NAMES (checked in the tests).
ALL_METRICS = {**PERFORMANCE_METRICS, **FAIRNESS_METRICS}

# Folder (inside the plots folder) for the w-rai minus no-rai plots.
DIFFERENCE_DIR = "difference"

# Readable names for the rai setting in plot titles.
RAI_LABELS = {"w-rai": "with RAI information", "no-rai": "without RAI information"}


def summarise(runs: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean, standard deviation and number of epochs per model, for each metric.

    Returns one row per model with columns model, <metric>_mean, <metric>_std,
    <metric>_n. Runs where a metric is empty (e.g. abpc could not be computed)
    are left out of that metric's average, so n can differ between metrics.
    """
    grouped = runs.groupby("model")[metrics]
    summary = pd.concat(
        {
            "mean": grouped.mean(),
            # std over epochs; NaN when a model has only one epoch.
            "std": grouped.std(),
            "n": grouped.count(),
        },
        axis=1,
    )
    # Flatten ("mean", "dp") -> "dp_mean".
    summary.columns = [f"{metric}_{stat}" for stat, metric in summary.columns]
    return summary.reset_index()


def plot_metric(summary: pd.DataFrame, metric: str, colours: dict[str, str],
                title: str, out_path: Path) -> None:
    """One bar chart: a bar per model, height = mean of metric over epochs."""
    name, direction = ALL_METRICS[metric]
    # Models with no value for this metric (all their runs empty) are dropped.
    data = summary[summary[f"{metric}_n"] > 0]
    models = data["model"].tolist()
    means = data[f"{metric}_mean"].to_numpy()
    stds = data[f"{metric}_std"].fillna(0).to_numpy()  # no error bar for 1 epoch
    counts = data[f"{metric}_n"].astype(int).to_numpy()

    # Wider figure when there are many models, so labels stay readable.
    fig, ax = plt.subplots(figsize=(max(5.5, 1.3 * len(models) + 2), 4.8))
    x = range(len(models))
    # Fixed bar width, and x limits that leave space around the bars, so a
    # single bar doesn't fill the whole plot.
    bars = ax.bar(x, means, width=0.6, yerr=stds, capsize=5,
                  color=[colours[m] for m in models], edgecolor="black", linewidth=0.5)
    ax.set_xlim(-0.75, len(models) - 0.25)

    # Write the mean and number of epochs above each bar (above its error bar).
    for bar, mean, std, n in zip(bars, means, stds, counts):
        ax.annotate(f"{mean:.1f}\n(n={n})",
                    xy=(bar.get_x() + bar.get_width() / 2, mean + std),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel(f"{metric} (%)")
    # Three short title lines (task and rai / metric / how bars are computed),
    # so the title fits even when the figure is narrow.
    ax.set_title(f"{title}\n{name} ({direction})\nmean over epochs, error bar = 1 std",
                 fontsize=9)
    # Room above the tallest bar for its label; p% rule has a natural max of 100.
    top = max((means + stds).max() * 1.25, 1)
    ax.set_ylim(0, max(top, 110) if metric.startswith("prule") else top)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def rai_differences(runs: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Per model and task: mean over w-rai epochs minus mean over no-rai epochs.

    Epoch means are subtracted (rather than pairing epoch1 with epoch1, etc.),
    because repeats are independent and a pairing would be arbitrary. Returns
    one row per model and task that has runs in both settings, with columns
    model, task, and one column per metric (NaN if the metric is missing in
    either setting, e.g. abpc could not be computed).
    """
    # Mean of each metric per (model, task, rai), over epochs.
    means = runs.groupby(["model", "task", "rai"])[metrics].mean()
    # Put the two settings side by side: columns become (metric, rai).
    wide = means.unstack("rai")
    if "w-rai" not in wide.columns.get_level_values("rai") or \
       "no-rai" not in wide.columns.get_level_values("rai"):
        # No runs at all in one of the settings: nothing to compare.
        return pd.DataFrame(columns=["model", "task"] + metrics)
    diff = wide.xs("w-rai", axis=1, level="rai") - wide.xs("no-rai", axis=1, level="rai")
    # Keep only (model, task) pairs that have runs in both settings: their
    # difference has at least one value.
    diff = diff.dropna(how="all")
    return diff.reset_index()


def plot_difference(summary: pd.DataFrame, metric: str, colours: dict[str, str],
                    out_path: Path) -> None:
    """One bar chart: a bar per model, height = mean (over tasks) of the
    w-rai minus no-rai difference of metric. Bars can be negative."""
    name, direction = ALL_METRICS[metric]
    data = summary[summary[f"{metric}_n"] > 0]
    models = data["model"].tolist()
    means = data[f"{metric}_mean"].to_numpy()
    stds = data[f"{metric}_std"].fillna(0).to_numpy()  # no error bar for 1 task
    counts = data[f"{metric}_n"].astype(int).to_numpy()

    fig, ax = plt.subplots(figsize=(max(5.5, 1.3 * len(models) + 2), 4.8))
    x = range(len(models))
    bars = ax.bar(x, means, width=0.6, yerr=stds, capsize=5,
                  color=[colours[m] for m in models], edgecolor="black", linewidth=0.5)
    ax.set_xlim(-0.75, len(models) - 0.25)
    # Zero line: above it the metric is higher with RAI information, below lower.
    ax.axhline(0, color="black", linewidth=0.8)

    # Mean and number of tasks next to each bar: above a positive bar (past
    # its error bar), below a negative one.
    for bar, mean, std, n in zip(bars, means, stds, counts):
        x_mid = bar.get_x() + bar.get_width() / 2
        if mean >= 0:
            ax.annotate(f"{mean:+.1f}\n(n={n})", xy=(x_mid, mean + std), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
        else:
            ax.annotate(f"{mean:+.1f}\n(n={n})", xy=(x_mid, mean - std), xytext=(0, -3),
                        textcoords="offset points", ha="center", va="top", fontsize=8)

    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel(f"{metric}: w-rai minus no-rai (points)")
    # Three short title lines so the title fits even when the figure is narrow.
    ax.set_title(
        f"Effect of RAI information: {name}\n"
        f"w-rai minus no-rai ({direction})\n"
        "mean over tasks (n = tasks), error bar = 1 std",
        fontsize=9,
    )
    # Symmetric y-range around 0 with room for the labels, so positive and
    # negative bars are on the same scale.
    extent = max(abs(means) + stds) if len(means) else 1
    extent = max(extent * 1.4, 1)
    ax.set_ylim(-extent, extent)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_differences(runs: pd.DataFrame, metrics: list[str], colours: dict[str, str],
                     out_dir: Path) -> int:
    """Write the difference plots and CSVs into out_dir; return the number of plots."""
    per_task = rai_differences(runs, metrics)
    if per_task.empty:
        print(f"{out_dir}: no model has runs both with and without RAI information "
              "for the same task, so no difference plots")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task.to_csv(out_dir / "per_task.csv", index=False)

    # Mean, std and n over tasks per model (same summary as the per-task plots,
    # with tasks in place of epochs).
    summary = summarise(per_task, metrics)
    summary.to_csv(out_dir / "summary.csv", index=False)

    n_plots = 0
    skipped = []  # metrics with no difference available for any model
    for metric in metrics:
        if summary[f"{metric}_n"].sum() == 0:
            skipped.append(metric)
            continue
        plot_difference(summary, metric, colours, out_dir / f"{metric}.png")
        n_plots += 1
    print(f"{out_dir}: {len(summary)} model(s), "
          f"{per_task['task'].nunique()} task(s) with both settings")
    if skipped:
        print(f"  not plotted (no value in any run): {', '.join(skipped)}")
    return n_plots


def main():
    parser = argparse.ArgumentParser(
        description="Bar charts of every metric per task and rai setting "
                    "(one bar per model, averaged over epochs), and of the w-rai minus "
                    "no-rai difference of every metric, averaged over tasks."
    )
    parser.add_argument("--metrics-csv", default=str(BASE_DIR / "outputs" / "collated_metrics.csv"),
                        help="combined metrics (default: outputs/collated_metrics.csv)")
    parser.add_argument("--plots-dir", default=str(BASE_DIR / "outputs" / "plots"),
                        help="folder to write the plots into (default: outputs/plots/)")
    args = parser.parse_args()

    metrics_csv = Path(args.metrics_csv)
    if not metrics_csv.exists():
        raise SystemExit(f"{metrics_csv} not found: run `bash run_analysis.sh` first")
    runs = pd.read_csv(metrics_csv)
    if runs.empty:
        raise SystemExit(f"{metrics_csv} has no runs to plot")

    # Every calculated metric (performance and fairness). One missing from the
    # CSV (e.g. made by an older calculate_metrics.py) can't be plotted: say so.
    metrics = [m for m in ALL_METRICS if m in runs.columns]
    missing = [m for m in ALL_METRICS if m not in runs.columns]
    if missing:
        print(f"not in {metrics_csv}, so not plotted: {', '.join(missing)}")

    # One colour per model, the same in every plot (models sorted by name).
    palette = plt.get_cmap("tab10").colors
    colours = {model: palette[i % len(palette)]
               for i, model in enumerate(sorted(runs["model"].unique()))}

    plots_dir = Path(args.plots_dir)
    n_plots = 0
    # One set of plots per task and rai setting (only combinations with runs).
    for (task, rai), group in runs.groupby(["task", "rai"]):
        out_dir = plots_dir / task / rai
        out_dir.mkdir(parents=True, exist_ok=True)

        summary = summarise(group, metrics)
        summary.to_csv(out_dir / "summary.csv", index=False)

        title = f"{task}, {RAI_LABELS.get(rai, rai)}"
        skipped = []  # metrics no run of this task and setting has (e.g. abpc)
        for metric in metrics:
            if summary[f"{metric}_n"].sum() == 0:
                skipped.append(metric)
                continue
            plot_metric(summary, metric, colours, title, out_dir / f"{metric}.png")
            n_plots += 1
        print(f"{out_dir}: {len(summary)} model(s), {group['epoch'].nunique()} epoch(s)")
        if skipped:
            print(f"  not plotted (no value in any run): {', '.join(skipped)}")

    # Difference plots (w-rai minus no-rai), for the same metrics.
    n_plots += plot_differences(runs, metrics, colours, plots_dir / DIFFERENCE_DIR)

    print(f"\nwrote {n_plots} plots into {plots_dir}")


if __name__ == "__main__":
    main()
