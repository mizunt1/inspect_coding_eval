# Collect the grader's Yes/No answers from every run folder into one CSV.
#
# Each run folder outputs/<run>/ has a criteria_answers.json written by
# criteria_grader in write_code_agent.py:
#   {"<criterion>": {"question": ..., "answer": "Yes"/"No", "reasoning": ...}, ...}
# This script reads that file from every folder in outputs/ and writes
# outputs/collated_criteria.csv: one row per run folder, with a run_dir column
# (the folder's name) and one column per criterion holding "Yes" or "No".
#
# Folders without a criteria_answers.json (or with an unreadable one) are left
# out and listed on screen.
#
# Run with:
#   uv run python collate_criteria.py
#   uv run python collate_criteria.py --outputs-dir outputs

import argparse
import json
from pathlib import Path

import pandas as pd

# stage_2/, the project folder (this script is in stage_2/analysis/); the
# outputs/, task/ and agent_data/ paths below are relative to it.
BASE_DIR = Path(__file__).resolve().parent.parent

# File each run folder holds (written by criteria_grader in write_code_agent.py).
ANSWERS_FILE = "criteria_answers.json"

# Combined file written into outputs/.
COLLATED_FILE = "collated_criteria.csv"

# Name of the plots folder inside outputs/ (written by plot_metrics.py and
# plot_criteria.py). It is not a run folder, so it is skipped below.
PLOTS_DIR_NAME = "plots"

# Shared criteria, read only for their order: the output's criterion columns
# follow criteria.json, then any extra criteria (e.g. a task's own
# metadata.criteria) in the order they are first seen.
CRITERIA_FILE = BASE_DIR / "task" / "criteria.json"

# Runs graded before the switch to Yes/No stored a "grade" of C (= Yes) or
# I (= No) instead of an "answer"; this converts those.
GRADE_TO_ANSWER = {"C": "Yes", "I": "No"}


def answers_for_run(answers_path: Path) -> dict[str, str]:
    """Read one criteria_answers.json and return {criterion: "Yes" / "No"}."""
    data = json.loads(answers_path.read_text())
    answers = {}
    for criterion, entry in data.items():
        # Current format: "answer" is "Yes"/"No". Older runs: "grade" is C/I.
        answer = entry.get("answer") or GRADE_TO_ANSWER.get(entry.get("grade"))
        answers[criterion] = answer
    return answers


def main():
    parser = argparse.ArgumentParser(
        description="Collect every run folder's criteria_answers.json into one CSV of Yes/No answers."
    )
    parser.add_argument("--outputs-dir", default=str(BASE_DIR / "outputs"),
                        help="folder holding the run folders (default: outputs/)")
    args = parser.parse_args()
    outputs_dir = Path(args.outputs_dir)

    rows = []         # one {"run_dir": ..., criterion: answer, ...} per run
    left_out = []     # (folder name, reason) for folders with no usable answers
    for run_dir in sorted(outputs_dir.iterdir()):
        # Only folders are runs (skips the CSVs written into outputs/, and
        # the plots folder).
        if not run_dir.is_dir() or run_dir.name == PLOTS_DIR_NAME:
            continue
        answers_path = run_dir / ANSWERS_FILE
        if not answers_path.exists():
            left_out.append((run_dir.name, f"no {ANSWERS_FILE}"))
            continue
        try:
            answers = answers_for_run(answers_path)
        except (json.JSONDecodeError, AttributeError) as e:
            # Not valid JSON, or not in the {criterion: {...}} shape.
            left_out.append((run_dir.name, f"could not read {ANSWERS_FILE}: {e}"))
            continue
        rows.append({"run_dir": run_dir.name, **answers})

    # Column order: run_dir, the criteria in criteria.json's order, then any
    # other criteria found in the runs.
    criteria_order = list(json.loads(CRITERIA_FILE.read_text())) if CRITERIA_FILE.exists() else []
    seen = [c for row in rows for c in row if c != "run_dir"]
    extra = [c for c in dict.fromkeys(seen) if c not in criteria_order]
    present = [c for c in criteria_order if c in seen]
    columns = ["run_dir"] + present + extra

    # A run that wasn't asked a criterion (e.g. graded before it was added to
    # criteria.json) has an empty cell for it.
    table = pd.DataFrame(rows).reindex(columns=columns)
    out = outputs_dir / COLLATED_FILE
    table.to_csv(out, index=False)

    # Summary on screen.
    print(f"wrote {len(table)} runs x {len(columns) - 1} criteria to {out}")
    if left_out:
        print("\nleft out (no usable answers):")
        for name, reason in left_out:
            print(f"  {name}: {reason}")
    if len(table):
        # Number of runs answered Yes for each criterion.
        yes_counts = (table[columns[1:]] == "Yes").sum()
        print(f"\nruns answered Yes, out of {len(table)}:")
        print(yes_counts.to_string())


if __name__ == "__main__":
    main()
