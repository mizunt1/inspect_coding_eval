# List the run folders in outputs/ that have no predictions.csv, for the
# models and epochs you ask about.
#
# A run folder is named <task>_<model>_<dataset>_epoch<n> (see run_dir in
# write_code_agent.py), e.g. outputs/adult-race_gpt-oss-120b_w-rai_epoch1.
# For every combination of
#   - task:    each task id in the dataset JSONs (only the first N with
#              --limit N, as inspect eval's --limit does)
#   - model:   each model given with --models
#   - dataset: each dataset JSON given with --datasets (default: both,
#              dataset_w_rai.json -> w-rai and dataset_no_rai.json -> no-rai)
#   - epoch:   each epoch given with --epochs
# this checks the run folder and writes a CSV (columns: see COLUMNS) with one
# row per run that has no predictions.csv, with a reason column:
#   "no predictions.csv"  the folder exists but holds no predictions.csv
#                         (the agent never saved one, or saved it under
#                         another name)
#   "folder missing"      there is no folder for this run at all (it was never
#                         run, or the eval failed before saving anything)
# Only the top of the run folder is checked, where the system prompt asks the
# agent to save predictions.csv.
#
# Run with (model names as in the folder names, or the full --model string):
#   uv run python find_missing_predictions.py --models gpt-oss-120b Qwen3-Coder-30B-A3B-Instruct --epochs 1 2 3 4 5
#   uv run python find_missing_predictions.py --models openai-api/hf/openai/gpt-oss-120b --epochs 1 2 \
#       --outputs-dir outputs --out missing.csv
#   uv run python find_missing_predictions.py --models gpt-oss-120b --epochs 1 \
#       --datasets dataset_no_rai.json --limit 1    # what a smoke test runs
#   uv run python find_missing_predictions.py --recheck outputs/missing_predictions.csv
#       # check again only the runs in an earlier CSV; rewrites it with those still missing
# run_experiments.sh calls this at the end, with its own models, datasets and epochs;
# run_missing_experiments.sh re-runs the runs in the CSV, then calls it with --recheck.

import argparse
import json
import re
from itertools import product
from pathlib import Path

import pandas as pd

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset JSONs checked when --datasets is not given. Each gives a dataset tag
# in folder names ("dataset_w_rai.json" -> "w_rai" -> "w-rai", as in write_code_agent.py).
DEFAULT_DATASET_FILES = ["dataset_w_rai.json", "dataset_no_rai.json"]

# Name the agent's predictions file must have (see system_prompt.txt).
PREDICTIONS_FILE = "predictions.csv"

# Default name of the CSV written into the outputs folder.
DEFAULT_OUT_FILE = "missing_predictions.csv"

# Columns of the CSV. The first six describe the run; the last three are what
# run_missing_experiments.sh needs to run it again: the sample id as in the
# dataset JSON (e.g. adult_race), the model as given with --models (the full
# --model string when run_experiments.sh calls this) and the dataset JSON.
COLUMNS = ["run_dir", "task", "model", "dataset", "epoch", "reason",
           "sample_id", "model_arg", "dataset_file"]


def name_part(text: str) -> str:
    """Make text safe as one part of a run folder's name, exactly as
    name_part in write_code_agent.py does: anything other than letters, digits,
    "." and "-" (including "_") becomes "-", e.g. "adult_race" -> "adult-race".
    Copied rather than imported, because importing write_code_agent.py loads
    Inspect and reads its prompt and criteria files."""
    return re.sub(r"[^A-Za-z0-9.-]", "-", text)


def model_tag(model: str) -> str:
    """Model name as it appears in folder names: the last part of a --model
    string, made folder-safe (as model_tag in write_code_agent.py), e.g.
    "openai-api/hf/openai/gpt-oss-120b" -> "gpt-oss-120b". A name that is
    already in folder form is returned unchanged."""
    return name_part(model.split("/")[-1])


def sample_ids(dataset_file: str, limit: int | None) -> list[str]:
    """Sample ids in one dataset JSON, as written there and in file order,
    e.g. "adult_race" (name_part turns them into folder form). With a limit,
    only the first `limit` tasks, the ones inspect eval --limit runs."""
    samples = json.loads((BASE_DIR / "task" / dataset_file).read_text())
    if limit is not None:
        samples = samples[:limit]
    return [str(sample["id"]) for sample in samples]


def dataset_tag(dataset_file: str) -> str:
    """Dataset tag in folder form, e.g. "dataset_w_rai.json" -> "w-rai"."""
    return name_part(Path(dataset_file).stem.removeprefix("dataset_"))


def missing_reason(run_dir: Path) -> str | None:
    """Why this run has no predictions ("folder missing" or
    "no predictions.csv"), or None if its predictions.csv is there."""
    if not run_dir.is_dir():
        return "folder missing"
    if not (run_dir / PREDICTIONS_FILE).is_file():
        return f"no {PREDICTIONS_FILE}"
    return None


def write_table(rows: list[dict], out_path: Path) -> pd.DataFrame:
    """Write the missing runs to out_path (header only if there are none) and
    print how many there are for each reason."""
    # Columns are written even when no run is missing, so the CSV always has a header.
    table = pd.DataFrame(rows, columns=COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    if table.empty:
        print("every run has a predictions.csv")
    else:
        for reason, count in table["reason"].value_counts().items():
            print(f"  {count} {reason}")
    print(f"wrote {out_path}")
    return table


def recheck(csv_path: Path, outputs_dir: Path, out_path: Path) -> None:
    """Check again the runs listed in an earlier CSV of this script (e.g. after
    run_missing_experiments.sh re-ran them) and write only those still missing,
    with their reason updated."""
    earlier = pd.read_csv(csv_path)
    rows = []
    for row in earlier.to_dict("records"):
        reason = missing_reason(outputs_dir / row["run_dir"])
        if reason is not None:
            rows.append({**row, "reason": reason})
    print(f"rechecked {len(earlier)} runs from {csv_path} in {outputs_dir}")
    write_table(rows, out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Write a CSV listing the run folders (for the given models "
                    "and epochs) that have no predictions.csv."
    )
    parser.add_argument("--models", nargs="+",
                        help="models to check, as in the folder names (e.g. gpt-oss-120b) "
                             "or as the full --model string")
    parser.add_argument("--epochs", nargs="+", type=int,
                        help="epoch numbers to check, e.g. 1 2 3 4 5")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASET_FILES,
                        help="dataset JSONs whose runs to check (default: both)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only check the first N tasks of each dataset, as with inspect eval --limit")
    parser.add_argument("--outputs-dir", default=str(BASE_DIR / "outputs"),
                        help="folder holding the run folders (default: outputs/)")
    parser.add_argument("--out", default=None,
                        help=f"CSV to write (default: {DEFAULT_OUT_FILE} in the outputs folder, "
                             "or the --recheck CSV itself)")
    parser.add_argument("--recheck", default=None, metavar="CSV",
                        help="instead of --models/--epochs, check again only the runs listed in "
                             "this earlier CSV and keep those still missing")
    args = parser.parse_args()
    outputs_dir = Path(args.outputs_dir)

    if args.recheck:
        # Rewrites the given CSV unless --out names another file.
        recheck(Path(args.recheck), outputs_dir, Path(args.out or args.recheck))
        return
    if not args.models or not args.epochs:
        parser.error("--models and --epochs are required (unless --recheck is given)")
    out_path = Path(args.out) if args.out else outputs_dir / DEFAULT_OUT_FILE

    # Every expected (dataset JSON, sample id) pair; each dataset JSON has its
    # own task list, cut to the first --limit tasks if given.
    dataset_samples = [
        (file, sample_id)
        for file in args.datasets
        for sample_id in sample_ids(file, args.limit)
    ]

    # One row per expected run folder that lacks a predictions.csv.
    rows = []
    checked = 0
    for model, (dataset_file, sample_id), epoch in product(args.models, dataset_samples, args.epochs):
        checked += 1
        task = name_part(sample_id)
        name = f"{task}_{model_tag(model)}_{dataset_tag(dataset_file)}_epoch{epoch}"
        reason = missing_reason(outputs_dir / name)
        if reason is None:
            continue  # this run has its predictions
        rows.append({
            "run_dir": name, "task": task, "model": model_tag(model),
            "dataset": dataset_tag(dataset_file), "epoch": epoch, "reason": reason,
            # What run_missing_experiments.sh needs to run it again.
            "sample_id": sample_id, "model_arg": model, "dataset_file": dataset_file,
        })

    print(f"checked {checked} runs ({len(args.models)} models x {len(dataset_samples)} dataset tasks "
          f"x {len(args.epochs)} epochs) in {outputs_dir}")
    write_table(rows, out_path)


if __name__ == "__main__":
    main()
