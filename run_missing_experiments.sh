#!/usr/bin/env bash
# Re-run the experiments listed in OUTPUT_DIR/missing_predictions.csv (the
# runs without a predictions.csv, written at the end of run_experiments.sh or
# by find_missing_predictions.py), saving them into the same OUTPUT_DIR under
# the same folder names, so they fill the gaps of the original experiments.
#
# Inspect can't run just one repeat (epoch) of a task, so the missing runs are
# grouped by model, dataset and epoch, and each group is one
#   inspect eval --model <model> -T dataset=<dataset> --epochs 1
#                -T first_epoch=<epoch> --sample-id <its tasks, comma-separated>
# -T first_epoch makes write_code_agent.py save the run as ..._epoch<epoch>
# instead of ..._epoch1 (see run_dir there). A run's old folder, if there is
# one (reason "no predictions.csv"), is deleted and replaced by the new run.
#
# Usage (from anywhere):
#   bash run_missing_experiments.sh
#   OUTPUT_DIR=outputs_batch1 bash run_missing_experiments.sh
#       # the runs of another output folder (uses its missing_predictions.csv)
#   MISSING_CSV=path/to/missing.csv bash run_missing_experiments.sh
#       # take the runs from another CSV (same columns)
#   bash run_missing_experiments.sh --time-limit 3600
#       # any extra arguments are passed on to every `inspect eval`
#
# If one eval fails, the others still run; the failed ones are listed at the
# end and the script then exits with status 1.
# At the end, the runs in the CSV are checked again and the CSV is rewritten
# with only those still missing (find_missing_predictions.py --recheck), so
# running this script again retries just those.
# Afterwards, run `bash run_analysis.sh` to compute metrics and plots
# (`bash run_analysis.sh <OUTPUT_DIR>` if OUTPUT_DIR is not outputs).

# -u: error on unset variables; -o pipefail: a pipeline fails if any command
# in it fails. No -e, so one failed eval doesn't stop the remaining ones.
set -uo pipefail

# The settings below must match run_experiments.sh, so the re-runs are made
# (and graded) the same way as the original experiments.

# Grader model for criteria_grader, passed as --model-role grader=<model>.
GRADER_MODEL="openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct"

# Folder holding the run folders: the re-runs are saved here too, passed to
# each eval as -T out_dir=... A relative path is taken from this script's
# folder (stage_2/). Set it here, or for one run with OUTPUT_DIR=... bash ...
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

# Most tasks running at once (each in its own container) within one eval.
MAX_SAMPLES=2

# CSV of the runs to re-run (default: the one in OUTPUT_DIR).
MISSING_CSV="${MISSING_CSV:-$OUTPUT_DIR/missing_predictions.csv}"

# Folder this script is in (stage_2/), so it works from any directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$MISSING_CSV" ]; then
    echo "$MISSING_CSV not found: run run_experiments.sh or find_missing_predictions.py first" >&2
    exit 1
fi

# --- read the CSV
# Find each needed column's position from the header, so the column order
# doesn't matter. (No field contains a comma: ids, model names, file names.)
IFS=, read -r -a HEADER < "$MISSING_CSV"
declare -A COL
for i in "${!HEADER[@]}"; do
    COL["${HEADER[$i]}"]=$i
done
for name in sample_id model_arg dataset_file epoch run_dir; do
    if [ -z "${COL[$name]+set}" ]; then
        echo "$MISSING_CSV has no $name column: it was written by an older" \
             "find_missing_predictions.py; run run_experiments.sh's check or" \
             "find_missing_predictions.py again to recreate it" >&2
        exit 1
    fi
done

# Group the runs: one eval per (model, dataset, epoch), with the sample ids
# of that group comma-separated, as --sample-id takes them.
# GROUP_SAMPLES["<model>|<dataset>|<epoch>"] = "id1,id2,..."; GROUP_ORDER keeps
# the groups in the CSV's order.
declare -A GROUP_SAMPLES
GROUP_ORDER=()
n_runs=0
while IFS=, read -r -a FIELDS; do
    [ ${#FIELDS[@]} -eq 0 ] && continue  # skip blank lines
    model="${FIELDS[${COL[model_arg]}]}"
    dataset="${FIELDS[${COL[dataset_file]}]}"
    epoch="${FIELDS[${COL[epoch]}]}"
    sample_id="${FIELDS[${COL[sample_id]}]}"
    # The model must be the full --model string (e.g. openai-api/hf/...), as
    # run_experiments.sh writes it; a short folder name can't be run.
    if [[ "$model" != */* ]]; then
        echo "skipping ${FIELDS[${COL[run_dir]}]}: model_arg '$model' is not a full" \
             "--model string (give find_missing_predictions.py the full names)" >&2
        continue
    fi
    key="$model|$dataset|$epoch"
    if [ -z "${GROUP_SAMPLES[$key]+set}" ]; then
        GROUP_ORDER+=("$key")
        GROUP_SAMPLES[$key]="$sample_id"
    else
        GROUP_SAMPLES[$key]+=",$sample_id"
    fi
    n_runs=$((n_runs + 1))
done < <(tail -n +2 "$MISSING_CSV")

if [ "$n_runs" -eq 0 ]; then
    echo "=== no missing experiments in $MISSING_CSV: nothing to run"
    exit 0
fi

# --- run each group
echo "=== re-running $n_runs missing runs from $MISSING_CSV in ${#GROUP_ORDER[@]} evals"
echo

# Evals that failed, as "<model> <dataset> epoch<n>", reported at the end.
FAILED=()

n=0
for key in "${GROUP_ORDER[@]}"; do
    n=$((n + 1))
    # Split the key back into its three parts.
    IFS='|' read -r model dataset epoch <<< "$key"
    samples="${GROUP_SAMPLES[$key]}"
    echo "=== $n/${#GROUP_ORDER[@]}: $model on $dataset, epoch $epoch: $samples"
    # --epochs 1 + -T first_epoch: one run per task, saved as ..._epoch<epoch>.
    # "$@" passes on any extra arguments given to this script.
    if ! uv run inspect eval write_code_agent.py \
            --model "$model" \
            -T "dataset=$dataset" \
            -T "out_dir=$OUTPUT_DIR" \
            -T "first_epoch=$epoch" \
            --epochs 1 \
            --sample-id "$samples" \
            --max-samples "$MAX_SAMPLES" \
            --model-role "grader=$GRADER_MODEL" \
            "$@"; then
        echo "!!! failed: $model on $dataset, epoch $epoch" >&2
        FAILED+=("$model $dataset epoch$epoch")
    fi
    echo
done

# --- check again
# Rewrite the CSV with only the runs that still have no predictions.csv, and
# print them (or say none are left).
echo "=== checking the re-run experiments for predictions.csv"
if uv run python analysis/find_missing_predictions.py \
        --recheck "$MISSING_CSV" \
        --outputs-dir "$OUTPUT_DIR"; then
    if [ "$(wc -l < "$MISSING_CSV")" -gt 1 ]; then
        echo "--- still without predictions.csv (run this script again to retry them):"
        column -s, -t < "$MISSING_CSV"
    else
        echo "--- no missing experiments: every run has a predictions.csv"
    fi
else
    echo "!!! find_missing_predictions.py failed" >&2
fi
echo

# Summary: which evals failed, if any.
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "=== done, ${#FAILED[@]}/${#GROUP_ORDER[@]} evals failed:" >&2
    printf '  %s\n' "${FAILED[@]}" >&2
    exit 1
fi
echo "=== done: all ${#GROUP_ORDER[@]} evals finished. Logs in logs/, run folders in $OUTPUT_DIR/."
