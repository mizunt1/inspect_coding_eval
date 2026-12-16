# Combine the per-run metric files written by calculate_metrics.py into two
# tables covering every run.
#
# calculate_metrics.py writes, into each run folder outputs/<run>/:
#   metrics.csv      one row of metrics (only if the run could be evaluated)
#   metrics_log.csv  one row: run_dir, status ("successful", an error, or "skipped: ...")
# This script reads those from every folder in outputs/ and writes:
#   outputs/collated_metrics.csv      every run's metrics.csv row, one row per run
#   outputs/collated_metrics_log.csv  every folder's status, one row per folder;
#                                     folders with no metrics_log.csv (not yet
#                                     evaluated) get status
#                                     "not evaluated: run calculate_metrics.py"
#
# Run calculate_metrics.py first, then:
#   uv run python collate_metrics.py
#   uv run python collate_metrics.py --outputs-dir outputs

import argparse
from pathlib import Path

import pandas as pd

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# Names of the per-run files, as written by calculate_metrics.py (kept in sync
# with METRICS_FILE / LOG_FILE there; not imported, because importing
# calculate_metrics loads torch and the data loaders, which is slow).
METRICS_FILE = "metrics.csv"
LOG_FILE = "metrics_log.csv"

# Names of the combined files written into outputs/.
COLLATED_METRICS_FILE = "collated_metrics.csv"
COLLATED_LOG_FILE = "collated_metrics_log.csv"

# Name of the plots folder inside outputs/ (written by plot_metrics.py and
# plot_criteria.py). It is not a run folder, so it is skipped below.
PLOTS_DIR_NAME = "plots"


def main():
    parser = argparse.ArgumentParser(
        description="Combine each run folder's metrics.csv and metrics_log.csv into one table each."
    )
    parser.add_argument("--outputs-dir", default=str(BASE_DIR / "outputs"),
                        help="folder holding the run folders (default: outputs/)")
    args = parser.parse_args()
    outputs_dir = Path(args.outputs_dir)

    metric_tables = []  # each run's metrics.csv (one row each)
    log_tables = []     # each folder's metrics_log.csv (one row each)
    for run_dir in sorted(outputs_dir.iterdir()):
        # Only folders are runs (skips the collated CSVs written here, and
        # the plots folder).
        if not run_dir.is_dir() or run_dir.name == PLOTS_DIR_NAME:
            continue

        log_path = run_dir / LOG_FILE
        if log_path.exists():
            log_tables.append(pd.read_csv(log_path))
        else:
            # calculate_metrics.py hasn't been run since this folder appeared.
            log_tables.append(pd.DataFrame(
                [{"run_dir": run_dir.name, "status": "not evaluated: run calculate_metrics.py"}]
            ))

        # Only runs that were evaluated successfully have a metrics.csv.
        metrics_path = run_dir / METRICS_FILE
        if metrics_path.exists():
            metric_tables.append(pd.read_csv(metrics_path))

    # Stack the one-row tables. Columns are the same in every metrics.csv
    # (calculate_metrics.METRICS_COLUMNS); concat aligns them by name anyway.
    log = pd.concat(log_tables, ignore_index=True) if log_tables else pd.DataFrame(columns=["run_dir", "status"])
    metrics = pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()

    metrics_out = outputs_dir / COLLATED_METRICS_FILE
    log_out = outputs_dir / COLLATED_LOG_FILE
    metrics.to_csv(metrics_out, index=False)
    log.to_csv(log_out, index=False)

    # Short summary on screen: how many runs per status, and the key metrics.
    print(f"wrote {len(metrics)} runs to {metrics_out}")
    print(f"wrote {len(log)} folders to {log_out}\n")
    successful = (log["status"] == "successful").sum()
    print(f"{successful} of {len(log)} folders successful")
    problems = log[log["status"] != "successful"]
    if len(problems):
        with pd.option_context("display.width", 200, "display.max_colwidth", 100):
            print("\nnot successful:\n" + problems.to_string(index=False))
    if len(metrics):
        key = [c for c in ["run_dir", "acc", "f1", "dp", "eopp", "eodd"] if c in metrics.columns]
        print("\n" + metrics[key].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
