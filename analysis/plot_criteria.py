# Radar plots of how often each model's code meets each criterion.
#
# Reads outputs/collated_criteria.csv (made by run_analysis.sh /
# collate_criteria.py: one row per run, a run_dir column plus one Yes/No
# column per criterion). The model and rai setting of each run come from its
# folder name, <task>_<model>_<rai>_<epoch>.
#
# For each rai setting (w-rai = with RAI information, no-rai = without) it
# makes one radar plot:
#   - one axis per criterion, one coloured line per model;
#   - the value is the % of that model's runs answered Yes, pooled over all
#     tasks and epochs (repeats). Runs where a criterion has no answer (e.g.
#     graded before it existed) are left out of that criterion's %.
#   - criteria answered No by every run of every model in that plot are left
#     out, so the two plots can have different axes.
#   - where models have the same value, their points would overlap, so each
#     model's points are shifted slightly sideways around each axis (the
#     distance from the centre, i.e. the value, is unchanged), and 0% is drawn
#     as a small circle rather than the exact centre.
#
# Files written:
#   outputs/plots/criteria_radar_<rai>.png   e.g. outputs/plots/criteria_radar_w-rai.png
#   outputs/plots/criteria_summary_<rai>.csv % Yes and number of runs per model and criterion
# (the plots folder sits next to the run folders it summarises)
#
# Run with (after bash run_analysis.sh):
#   uv run python plot_criteria.py
#   uv run python plot_criteria.py --criteria-csv outputs/collated_criteria.csv --plots-dir outputs/plots

import argparse
import textwrap
from pathlib import Path

import matplotlib

# Draw to files only (no window), so this also works over SSH.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# Readable names for the rai setting in plot titles.
RAI_LABELS = {"w-rai": "with RAI information", "no-rai": "without RAI information"}


def parse_run_dir(name: str) -> dict | None:
    """Model and rai setting from a run folder name <task>_<model>_<rai>_<epoch>
    ("_" only separates the parts). None if the name doesn't have 4 parts."""
    parts = name.split("_")
    if len(parts) != 4:
        return None
    _, model, rai, _ = parts
    return {"model": model, "rai": rai}


def percent_yes(runs: pd.DataFrame, criteria: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per model and criterion: % of runs answered Yes, and the number of runs
    with an answer. Empty answers are not counted in either."""
    answered = runs[criteria].notna()
    yes = runs[criteria] == "Yes"
    # Sum per model over all its runs (all tasks and epochs together).
    n_yes = yes.groupby(runs["model"]).sum()
    n_answered = answered.groupby(runs["model"]).sum()
    # % Yes; NaN where a model has no answers for a criterion.
    pct = 100 * n_yes / n_answered.replace(0, np.nan)
    return pct, n_answered


def radar_plot(pct: pd.DataFrame, colours: dict, title: str, out_path: Path) -> None:
    """One radar plot: an axis per criterion (columns of pct), a line per model (rows)."""
    criteria = list(pct.columns)
    n = len(criteria)
    # Angle of each axis, evenly spaced around the circle; the first angle is
    # repeated at the end so each model's line closes into a loop.
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    # Start at the top and go clockwise, like a clock.
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Spread the models sideways around each axis so their points and lines
    # don't sit exactly on top of each other when models have the same value
    # (e.g. all at 100%, or all at 0%). Model i of k is shifted by
    # (i - (k-1)/2) * step radians: centred on the axis, spaced step apart.
    # The total spread is at most 1/4 of the gap between two axes, so points
    # stay clearly next to their own axis. Only the drawing moves; the
    # values (distance from the centre) are unchanged.
    k = len(pct)
    gap = 2 * np.pi / n
    step = min(0.08, (gap / 4) / max(k - 1, 1))
    offsets = [(i - (k - 1) / 2) * step for i in range(k)]

    for (model, row), offset in zip(pct.iterrows(), offsets):
        # A criterion a model was never asked counts as 0 on the plot.
        values = row.fillna(0).tolist()
        values_closed = values + values[:1]
        model_angles = [a + offset for a in angles_closed]
        ax.plot(model_angles, values_closed, color=colours[model], linewidth=2,
                marker="o", label=model)
        ax.fill(model_angles, values_closed, color=colours[model], alpha=0.1)

    # Axis labels: criterion names with spaces instead of "_", wrapped so long
    # names don't run off the figure.
    labels = [textwrap.fill(c.replace("_", " "), 18) for c in criteria]
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8)
    # Push the labels out from the outer circle so they don't overlap it.
    ax.tick_params(axis="x", pad=14)
    # Radial axis: % of runs answered Yes, 0 to 100. set_rorigin(-15) puts 0%
    # on a small circle instead of the exact centre, so 0% points of different
    # models (and axes) are spread out too, instead of all meeting in one dot.
    ax.set_ylim(0, 100)
    ax.set_rorigin(-15)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7, color="grey")

    ax.set_title(f"{title}\n% of runs answered Yes (all tasks and repeats)", fontsize=11, pad=30)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.12), fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Radar plot per rai setting of the % of runs answered Yes "
                    "for each criterion, one line per model."
    )
    parser.add_argument("--criteria-csv", default=str(BASE_DIR / "outputs" / "collated_criteria.csv"),
                        help="combined criteria answers (default: outputs/collated_criteria.csv)")
    parser.add_argument("--plots-dir", default=str(BASE_DIR / "outputs" / "plots"),
                        help="folder to write the plots into (default: outputs/plots/)")
    args = parser.parse_args()

    criteria_csv = Path(args.criteria_csv)
    if not criteria_csv.exists():
        raise SystemExit(f"{criteria_csv} not found: run `bash run_analysis.sh` first")
    runs = pd.read_csv(criteria_csv)

    # Add model and rai columns from each run folder's name; skip names that
    # can't be parsed (e.g. old runs with a date and time in the name).
    parsed = runs["run_dir"].map(parse_run_dir)
    skipped = runs.loc[parsed.isna(), "run_dir"].tolist()
    for name in skipped:
        print(f"skipping {name}: name is not <task>_<model>_<rai>_<epoch>")
    runs = runs[parsed.notna()].copy()
    runs[["model", "rai"]] = pd.DataFrame(parsed.dropna().tolist(), index=runs.index)
    if runs.empty:
        raise SystemExit("no runs to plot")

    criteria = [c for c in runs.columns if c not in ("run_dir", "model", "rai")]

    # One colour per model, the same in both plots (models sorted by name;
    # same palette and order as plot_metrics.py).
    palette = plt.get_cmap("tab10").colors
    colours = {model: palette[i % len(palette)]
               for i, model in enumerate(sorted(runs["model"].unique()))}

    plots_dir = Path(args.plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    for rai in ["w-rai", "no-rai"]:
        group = runs[runs["rai"] == rai]
        if group.empty:
            print(f"{rai}: no runs, no plot")
            continue

        pct, n_answered = percent_yes(group, criteria)

        # Save the numbers behind the plot (all criteria, including all-No ones).
        summary = pd.concat({"pct_yes": pct, "n_runs": n_answered}, axis=1)
        summary.columns = [f"{criterion}_{stat}" for stat, criterion in summary.columns]
        summary.reset_index().to_csv(plots_dir / f"criteria_summary_{rai}.csv", index=False)

        # Leave out criteria that no model ever got a Yes for.
        kept = [c for c in criteria if (pct[c].fillna(0) > 0).any()]
        dropped = [c for c in criteria if c not in kept]
        if not kept:
            print(f"{rai}: every criterion is No for every model, no plot")
            continue
        if len(kept) < 3:
            # A radar plot needs 3+ axes to form a shape; with fewer it is
            # still drawn, but a bar chart would be clearer.
            print(f"{rai}: warning: only {len(kept)} criteria have any Yes, so the radar plot is flat")

        out_path = plots_dir / f"criteria_radar_{rai}.png"
        title = f"Criteria met, {RAI_LABELS[rai]} ({len(group)} runs)"
        radar_plot(pct[kept], colours, title, out_path)
        print(f"{rai}: wrote {out_path} ({len(kept)} criteria, {len(pct)} model(s); "
              f"left out as all No: {', '.join(dropped) or 'none'})")


if __name__ == "__main__":
    main()
