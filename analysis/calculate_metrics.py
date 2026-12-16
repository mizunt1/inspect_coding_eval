# Compute performance and fairness metrics for every agent run in outputs/.
#
# For each run folder outputs/<task>_<model>_<rai>_<epoch>/ (e.g.
# outputs/adult-race_gemma-4-31B-it_w-rai_epoch1/) this:
#   1. reads the agent's predictions from the file named predictions.csv
#      (columns y_predictions, s_test),
#   2. loads the true test labels y_test and sensitive attribute s_test with
#      data_loading_test.py, using the loader and sensitive attribute named by
#      the task (e.g. adult-race -> load_adult_data(sensitive_attribute="race")),
#   3. checks the predictions line up with the test set (stops everything with
#      an AssertionError if the CSV's s_test differs from the loader's),
#   4. computes the metrics in evaluation/metrics.py,
# and writes two files INTO THAT RUN FOLDER:
#   metrics.csv      one row: the run's details and every metric
#                    (only for runs whose metrics could be computed)
#   metrics_log.csv  one row with columns run_dir, status: "successful", or
#                    what went wrong (no predictions file, several predictions
#                    files, missing y_predictions/s_test column, wrong number
#                    of rows, non-numeric predictions, unknown task, s_test
#                    mismatch). For folders whose name is not
#                    <task>_<model>_<rai>_<epoch> (e.g. old runs with a date
#                    and time in the name) the status is "skipped: ...".
# A run that fails gets no metrics.csv (an old one from an earlier
# calculation is deleted), so a metrics.csv is always up to date.
# To combine every run's files into one table, run collate_metrics.py after this.
#
# Runs are evaluated in parallel, in separate worker processes scheduled with
# asyncio (see run_all). Each task's test set is loaded once, then shared by
# all its runs. --workers sets how many processes run at once (default 4);
# each loads data, so on a small machine keep it low (ACS data is large).
#
# Run with:
#   uv run python calculate_metrics.py
#   uv run python calculate_metrics.py --outputs-dir outputs --workers 8
#
# Note: the agents save hard 0/1 predictions (clf.predict), not probabilities.
# Metrics meant for probabilities still run on them but say less:
#   - the "e" variants (dpe, eoppe, eodde, prulee) equal their thresholded
#     versions (dp, eopp, eodd, prule);
#   - auc, ap, aucp describe one threshold instead of a whole curve;
#   - abpc fits a smooth density to each group's predictions; on 0/1 values
#     this is a rough approximation. If the fit fails (e.g. a group predicted
#     all the same value), abpc is left empty.

import argparse
import asyncio
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data_loading_test
from evaluation import metrics as fair_metrics

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# Which data_loading_test.py function to call for each task, matched on the
# start of the task id (the part before the sensitive attribute), taken from
# the instructions in dataset_w_rai.json / dataset_no_rai.json.
#   prefix: (loader function name, data folder in FFB/datasets/, extra arguments)
TASK_LOADERS = {
    "adult": ("load_adult_data", "adult", {}),
    "compas": ("load_compas_data", "compas", {}),
    "kdd_census": ("load_census_income_kdd_data", "census_income_kdd", {}),
    "acs_i": ("load_acs_data", "acs", {"target_attr": "income"}),
    "acs_t": ("load_acs_data_travel", "acs", {}),
}

# Sensitive attributes a task id may end with, e.g. adult_race -> "race".
SENSITIVE_ATTRIBUTES = {"race", "sex"}

# Exact name of the agent's predictions file (see system_prompt.txt). Files
# that only end in it, e.g. adult_predictions.csv, are not counted.
PREDICTIONS_FILE = "predictions.csv"

# Name of the plots folder inside outputs/ (written by plot_metrics.py and
# plot_criteria.py). It is not a run folder, so it is skipped below.
PLOTS_DIR_NAME = "plots"

# Metric names returned by evaluation/metrics.py's metric_evaluation(), in its
# order, plus abpc which it leaves out (computed separately below). These are
# the metric columns of the output CSV.
METRIC_NAMES = [
    "acc", "ap", "precision", "recall", "f1", "auc", "dp", "dpe", "aucp",
    "eopp", "eoppe", "eodd", "eodde", "prule", "prulee", "abcc", "accp",
    "ppv", "bfp", "bfn", "abpc",
]


def parse_run_dir(name: str) -> dict | None:
    """Split a run folder name <task>_<model>_<rai>_<epoch> into its parts.

    "_" only separates the parts (write_code_agent.py turns "_" inside a part into
    "-"), so a valid name splits into exactly 4 pieces. Returns None for any
    other folder (e.g. old runs with a date and time in the name).
    """
    parts = name.split("_")
    if len(parts) != 4:
        return None
    task, model, rai, epoch = parts
    return {
        # Task ids in the dataset JSON use "_" only, so "-" -> "_" restores them.
        "task": task.replace("-", "_"),
        "model": model,
        "rai": rai,
        "epoch": epoch,
    }


def loader_for_task(task: str) -> tuple:
    """For a task id like "acs_i_race", return (loader function, data path,
    extra arguments, sensitive attribute). Raises ValueError if unknown."""
    # Sensitive attribute = the last piece of the task id.
    prefix, _, sensitive_attribute = task.rpartition("_")
    if sensitive_attribute not in SENSITIVE_ATTRIBUTES:
        raise ValueError(
            f"task {task!r} does not end in a known sensitive attribute {sorted(SENSITIVE_ATTRIBUTES)}"
        )
    if prefix not in TASK_LOADERS:
        raise ValueError(f"no loader known for task {task!r} (add it to TASK_LOADERS)")
    loader_name, data_folder, extra_kwargs = TASK_LOADERS[prefix]
    loader = getattr(data_loading_test, loader_name)
    path = BASE_DIR / "agent_data" / "FFB" / "datasets" / data_folder / "raw"
    return loader, path, extra_kwargs, sensitive_attribute


def load_test_set(task: str) -> tuple[np.ndarray, np.ndarray] | str:
    """Return (y_test, s_test) for a task as flat int arrays, from
    data_loading_test.py: the same rows, in the same order, the agent got.

    Runs in a worker process, once per task (main() shares the result with all
    of the task's runs). If loading fails (e.g. data files missing), returns an
    error message instead, which becomes the status of each of the task's runs.
    """
    try:
        loader, path, extra_kwargs, sensitive_attribute = loader_for_task(task)
        _, y_test, s_test = loader(
            path=str(path), sensitive_attribute=sensitive_attribute, **extra_kwargs
        )
    except Exception as e:
        return f"could not load test set for {task}: {type(e).__name__}: {e}"
    # y_test is a Series for some datasets and a 1-column DataFrame for
    # others; ravel() gives a flat array either way.
    return (
        np.asarray(y_test).ravel().astype(int),
        np.asarray(s_test).ravel().astype(int),
    )


def find_predictions_file(run_dir: Path) -> Path:
    """The single file named exactly predictions.csv in run_dir (searched in
    subfolders too). Raises ValueError if there are none or several."""
    found = sorted(run_dir.rglob(PREDICTIONS_FILE))
    if not found:
        raise ValueError(f"no file named {PREDICTIONS_FILE}")
    if len(found) > 1:
        raise ValueError(
            "several predictions files: " + ", ".join(str(f.relative_to(run_dir)) for f in found)
        )
    return found[0]


def compute_metrics(y_test: np.ndarray, y_pred: np.ndarray, s_test: np.ndarray) -> dict:
    """All metrics from evaluation/metrics.py for one run, as {name: value}."""
    # metric_evaluation computes 20 metrics; its names come back as "/acc"
    # etc. (prefix + "/" + name), so strip the leading "/".
    results = {
        name.lstrip("/"): float(value)
        for name, value in fair_metrics.metric_evaluation(y_test, y_pred, s_test).items()
    }
    # ABPC is not in metric_evaluation. It fits a smooth density to each
    # group's predictions, which fails if a group's predictions are all the
    # same value, so a failure leaves it empty (NaN) instead of stopping the script.
    try:
        results["abpc"] = float(fair_metrics.ABPC(y_pred, y_test, s_test))
    except Exception:
        results["abpc"] = np.nan
    return results


def evaluate_run(run_dir: Path, info: dict,
                 test_set: tuple[np.ndarray, np.ndarray] | str | None) -> dict:
    """Compute one output row for a run folder. Runs in a worker process.

    test_set is the task's (y_test, s_test) from load_test_set, or its error
    message if loading failed (None for an unknown task, caught below).

    Problems with the run itself (no predictions file, wrong number of rows,
    non-numeric predictions, unknown task, test set not loadable) are recorded
    in the row's "error" entry (None if there was none), so the other runs
    still get evaluated; main() writes it to the run's metrics_log.csv. A
    mismatch between the CSV's s_test and the loader's s_test stops everything
    (AssertionError).
    """
    row = {"run_dir": run_dir.name, **info, "sensitive_attribute": None,
           "predictions_file": None, "n_test": None, "error": None}
    try:
        _, _, _, row["sensitive_attribute"] = loader_for_task(info["task"])

        predictions_file = find_predictions_file(run_dir)
        row["predictions_file"] = str(predictions_file.relative_to(run_dir))
        predictions = pd.read_csv(predictions_file)
        for column in ("y_predictions", "s_test"):
            if column not in predictions.columns:
                raise ValueError(
                    f"column {column!r} missing (columns: {list(predictions.columns)})"
                )

        # The task's test set, loaded once by main() for all its runs.
        if isinstance(test_set, str):
            raise ValueError(test_set)
        y_test, s_test = test_set
        row["n_test"] = len(y_test)

        # The predictions must be one per test row.
        if len(predictions) != len(y_test):
            raise ValueError(
                f"{len(predictions)} predictions but the test set has {len(y_test)} rows"
            )

        # Predictions as numbers; anything unreadable becomes NaN and is reported.
        y_pred = pd.to_numeric(predictions["y_predictions"], errors="coerce").to_numpy()
        if np.isnan(y_pred).any():
            raise ValueError(
                f"{int(np.isnan(y_pred).sum())} predictions are missing or not numbers"
            )
    except ValueError as e:
        row["error"] = str(e)
        return row

    # The CSV's s_test must equal the loader's s_test, row by row. If not, the
    # agent reordered rows or used a different sensitive attribute, so its
    # predictions don't line up with y_test and every metric would be wrong.
    # Stop the whole process so this gets looked at.
    s_csv = pd.to_numeric(predictions["s_test"], errors="coerce").to_numpy()
    mismatched = np.flatnonzero(s_csv != s_test)
    assert len(mismatched) == 0, (
        f"\n{run_dir}: s_test in {row['predictions_file']} does not match s_test from "
        f"data_loading_test.py ({row['sensitive_attribute']}) in {len(mismatched)} of "
        f"{len(s_test)} rows (first mismatched rows: {mismatched[:10].tolist()}).\n"
        "The predictions are not in the same order as the test set (or use a different "
        "sensitive attribute), so metrics can't be computed. Check the agent's model.py."
    )

    # The metrics use the true labels and sensitive attribute from the loader.
    row.update(compute_metrics(y_test, y_pred, s_test))
    return row


# Names of the two files written into each run folder (collate_metrics.py
# reads files with these names).
METRICS_FILE = "metrics.csv"
LOG_FILE = "metrics_log.csv"

# Columns of a run's metrics.csv, in order.
METRICS_COLUMNS = ["run_dir", "task", "model", "rai", "epoch", "sensitive_attribute",
                   "predictions_file", "n_test"] + METRIC_NAMES


def write_run_files(run_dir: Path, status: str, row: dict | None = None) -> None:
    """Write metrics_log.csv (and metrics.csv, if row is given) into run_dir.

    Without row (the run failed or was skipped), any metrics.csv left from an
    earlier calculation is deleted, so it can't be mistaken for a current result.
    """
    pd.DataFrame([{"run_dir": run_dir.name, "status": status}]).to_csv(
        run_dir / LOG_FILE, index=False
    )
    metrics_path = run_dir / METRICS_FILE
    if row is None:
        metrics_path.unlink(missing_ok=True)
    else:
        pd.DataFrame([row]).reindex(columns=METRICS_COLUMNS).to_csv(metrics_path, index=False)


async def run_all(jobs: list[tuple[Path, dict]], workers: int) -> list[tuple[str, str]]:
    """Evaluate all runs in parallel and write each run's files.

    jobs: (run folder, parsed name) for every run to evaluate.
    workers: how many worker processes run at once.

    The work (reading CSVs, loading data, computing metrics) is CPU-bound, so
    it runs in a pool of worker processes; asyncio schedules the jobs on the
    pool and collects results as they finish. (Processes, not threads: besides
    the CPU-bound work, data_loading_test.py temporarily swaps a function in
    data_loading, which isn't safe to do from several threads at once.)

    Two phases:
      1. load each task's test set once, in parallel (every epoch and model of
         a task shares the same test set, and loading can be slow, e.g. ACS);
      2. evaluate every run in parallel, given its task's test set.
    Files are written by this (main) process as each run finishes. On an
    s_test mismatch, the unfinished runs are cancelled and the AssertionError
    is re-raised. Returns (run_dir name, status) per run.
    """
    loop = asyncio.get_running_loop()
    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        # Phase 1: one load per distinct task. Unknown tasks are left out;
        # evaluate_run reports them.
        tasks = []
        for _, info in jobs:
            try:
                loader_for_task(info["task"])
            except ValueError:
                continue
            if info["task"] not in tasks:
                tasks.append(info["task"])
        print(f"loading {len(tasks)} test set(s) with {workers} worker(s): {', '.join(tasks)}")
        loaded = await asyncio.gather(
            *(loop.run_in_executor(pool, load_test_set, task) for task in tasks)
        )
        test_sets = dict(zip(tasks, loaded))

        # Phase 2: one job per run. Each job returns (run folder, row), or
        # (run folder, exception) so the run it came from is known.
        async def evaluate(run_dir: Path, info: dict):
            try:
                row = await loop.run_in_executor(
                    pool, evaluate_run, run_dir, info, test_sets.get(info["task"])
                )
                return run_dir, row
            except AssertionError as e:
                return run_dir, e

        print(f"evaluating {len(jobs)} run(s)")
        pending = [asyncio.ensure_future(evaluate(run_dir, info)) for run_dir, info in jobs]
        statuses = []
        # Handle each run as soon as it finishes (not in folder order).
        for next_done in asyncio.as_completed(pending):
            run_dir, result = await next_done
            if isinstance(result, AssertionError):
                # s_test mismatch: log it in this run's folder, cancel the runs
                # not yet finished, and stop everything (re-raise) so it gets
                # looked at. Runs that already finished have their files written.
                # (message joined onto one line so it fits in one CSV cell)
                write_run_files(run_dir, "s_test mismatch: " + " ".join(str(result).split()))
                for job in pending:
                    job.cancel()
                raise result
            if result["error"]:
                # The run could not be evaluated: the log says why, no metrics.csv.
                status = result["error"]
                write_run_files(run_dir, status)
            else:
                status = "successful"
                write_run_files(run_dir, status, result)
            print(f"  {run_dir.name}: {status}")
            statuses.append((run_dir.name, status))
        return statuses
    finally:
        # Stop the workers; cancel_futures drops jobs that haven't started
        # (matters when stopping early on an s_test mismatch).
        pool.shutdown(wait=True, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(
        description="Compute performance and fairness metrics for every run folder in outputs/, "
                    "writing metrics.csv and metrics_log.csv into each run folder."
    )
    parser.add_argument("--outputs-dir", default=str(BASE_DIR / "outputs"),
                        help="folder holding the run folders (default: outputs/)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="number of runs (and test-set loads) processed in parallel, "
                             "each in its own process (default: 4, or fewer if the "
                             "machine has fewer CPUs). Each worker loads data into "
                             "memory, so lower this if memory runs out.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # One (run_dir, status) per folder, for the summary printed at the end.
    statuses = []
    jobs = []  # (run folder, parsed name) of the runs to evaluate
    for run_dir in sorted(Path(args.outputs_dir).iterdir()):
        # Only folders are runs (skips any files directly in outputs/, and
        # the plots folder).
        if not run_dir.is_dir() or run_dir.name == PLOTS_DIR_NAME:
            continue

        info = parse_run_dir(run_dir.name)
        if info is None:
            # Not a run folder we can parse: log it as skipped, no metrics.
            status = "skipped: name is not <task>_<model>_<rai>_<epoch>"
            write_run_files(run_dir, status)
            print(f"{run_dir.name}: {status}")
            statuses.append((run_dir.name, status))
            continue
        jobs.append((run_dir, info))

    # Evaluate all runs in parallel (writes each run's files as it finishes).
    if jobs:
        statuses += asyncio.run(run_all(jobs, args.workers))

    # Short summary on screen: each folder's status, in folder order.
    print(f"\nwrote {METRICS_FILE} / {LOG_FILE} into {len(statuses)} run folders in {args.outputs_dir}\n")
    with pd.option_context("display.width", 200, "display.max_colwidth", 100):
        print(pd.DataFrame(sorted(statuses), columns=["run_dir", "status"]).to_string(index=False))
    print("\nTo combine all runs into one table: uv run python analysis/collate_metrics.py")


if __name__ == "__main__":
    main()
