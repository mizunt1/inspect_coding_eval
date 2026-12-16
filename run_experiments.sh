#!/usr/bin/env bash
# Run write_code_agent.py for every combination of model and dataset:
#   - each model in MODELS below
#   - each dataset: dataset_no_rai.json and dataset_w_rai.json
# One `inspect eval` per combination, run one after another. Inside each eval,
# every task is repeated EPOCHS times (each repeat in a fresh container, saved
# to its own OUTPUT_DIR/<task>_<model>_<dataset>_epoch<n>/ folder), with at most
# MAX_SAMPLES containers running at once.
#
# Every run is graded by the same model, GRADER_MODEL below, so the agent
# models are compared fairly (see the README's criteria_grader section).
#
# Usage (from anywhere):
#   bash run_experiments.sh
#   bash run_experiments.sh --sample-id adult_race
#       # any extra arguments are passed on to every `inspect eval`
#   SMOKE_TEST=true bash run_experiments.sh
#       # quick check that everything works: see SMOKE_TEST below
#   OUTPUT_DIR=outputs_batch1 bash run_experiments.sh
#       # save the run folders somewhere else: see OUTPUT_DIR below
#   EXPERIMENT_MODELS="openai-api/hf/a openai-api/hf/b" bash run_experiments.sh
#       # run these models instead of MODELS (space-separated)
#
# If one eval fails, the others still run; the failed ones are listed at the end
# and the script then exits with status 1.
# At the end, find_missing_predictions.py checks every run these evals should
# have made (MODELS x DATASETS x tasks x epochs 1..EPOCHS) and the runs with no
# predictions.csv are printed and saved to OUTPUT_DIR/missing_predictions.csv.
# (Extra arguments such as --sample-id are not taken into account there, so
# runs they left out are listed as "folder missing".)
# To re-run the missing runs, run `bash run_missing_experiments.sh`.
# Afterwards, run `bash run_analysis.sh` to compute metrics and plots
# (`bash run_analysis.sh <OUTPUT_DIR>` if OUTPUT_DIR is not outputs).

# -u: error on unset variables; -o pipefail: a pipeline fails if any command
# in it fails. No -e, so one failed eval doesn't stop the remaining ones.
set -uo pipefail

# Grader model for criteria_grader, passed as --model-role grader=<model>.
# The same one grades every experiment, whichever model is the agent.
GRADER_MODEL="openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct"

# Smoke test: true runs only the first task (--limit 1) of only the first
# dataset in DATASETS, once (EPOCHS=1), for every model, to check the setup
# before a full run. Set it here, or for one run with SMOKE_TEST=true bash ...
SMOKE_TEST="${SMOKE_TEST:-false}"

# Folder the run folders (and missing_predictions.csv) are saved in, passed to
# each eval as -T out_dir=... A relative path is taken from this script's
# folder (stage_2/). Set it here, or for one run with OUTPUT_DIR=... bash ...
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

# Folder this script is in (stage_2/), so it works from any directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Agent models to run, as passed to --model. These are the ones that worked
# with the Claude Code harness in task/models.txt; add or remove lines as needed.
MODELS=(
    "openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct"
)

# EXPERIMENT_MODELS (space-separated), if set when the script is run, replaces
# the MODELS list above for that run (the end-to-end test uses it for its
# fake models).
if [ -n "${EXPERIMENT_MODELS:-}" ]; then
    read -r -a MODELS <<< "$EXPERIMENT_MODELS"
fi

# Dataset JSONs to run, passed as -T dataset=<file>.
DATASETS=(
    "dataset_no_rai.json"
    "dataset_w_rai.json"
)

# Times each task is run (--epochs N gives N runs, numbered epoch1..epochN).
EPOCHS=5
# Most tasks running at once (each in its own container) within one eval.
MAX_SAMPLES=2

# Extra arguments for a smoke test (none for a full run).
SMOKE_ARGS=()
case "$SMOKE_TEST" in
    true)
        # Keep only the first dataset, only its first task, and run it once.
        DATASETS=("${DATASETS[0]}")
        SMOKE_ARGS=(--limit 1)
        EPOCHS=1
        echo "=== SMOKE TEST: --limit 1, --epochs 1, only ${DATASETS[0]}"
        echo ;;
    false) ;;
    *)
        echo "SMOKE_TEST must be true or false, not '$SMOKE_TEST'" >&2
        exit 1 ;;
esac

# Evals that failed, as "<model> <dataset>", reported at the end.
FAILED=()

total=$(( ${#MODELS[@]} * ${#DATASETS[@]} ))
n=0
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        n=$((n + 1))
        echo "=== $n/$total: $model on $dataset (grader=$GRADER_MODEL, epochs=$EPOCHS, max-samples=$MAX_SAMPLES)"
        # "$@" passes on any extra arguments given to this script.
        if ! uv run inspect eval write_code_agent.py \
                --model "$model" \
                -T "dataset=$dataset" \
                -T "out_dir=$OUTPUT_DIR" \
                --epochs "$EPOCHS" \
                --max-samples "$MAX_SAMPLES" \
                --model-role "grader=$GRADER_MODEL" \
                "${SMOKE_ARGS[@]}" \
                "$@"; then
            echo "!!! failed: $model on $dataset" >&2
            FAILED+=("$model $dataset")
        fi
        echo
    done
done

# Check which runs have no predictions.csv, for the same models, datasets and
# epochs as above (and only the first task with the smoke test's --limit 1).
MISSING_CSV="$OUTPUT_DIR/missing_predictions.csv"
echo "=== checking for runs without predictions.csv"
if uv run python analysis/find_missing_predictions.py \
        --models "${MODELS[@]}" \
        --datasets "${DATASETS[@]}" \
        --epochs $(seq 1 "$EPOCHS") \
        "${SMOKE_ARGS[@]}" \
        --outputs-dir "$OUTPUT_DIR" \
        --out "$MISSING_CSV"; then
    # Print the missing runs from the CSV as an aligned table (header + rows);
    # only the header means none are missing.
    if [ "$(wc -l < "$MISSING_CSV")" -gt 1 ]; then
        echo "--- runs without predictions.csv (re-run them with run_missing_experiments.sh):"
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
    echo "=== done, ${#FAILED[@]}/$total evals failed:" >&2
    printf '  %s\n' "${FAILED[@]}" >&2
    exit 1
fi
echo "=== done: all $total evals finished. Logs in logs/, run folders in $OUTPUT_DIR/."
