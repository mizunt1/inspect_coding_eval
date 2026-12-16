#!/usr/bin/env bash
# Run the whole analysis of the agents' runs in outputs/:
#   (all five scripts are in analysis/)
#   1. calculate_metrics.py  writes metrics.csv + metrics_log.csv into each run folder
#   2. collate_metrics.py    combines them into outputs/collated_metrics.csv
#                            and outputs/collated_metrics_log.csv
#   3. collate_criteria.py   combines each run's criteria_answers.json into
#                            outputs/collated_criteria.csv
#   4. plot_metrics.py       bar charts of every metric (all 21), one bar per
#                            model, averaged over epochs: outputs/plots/<task>/<rai>/<metric>.png,
#                            and of each metric's w-rai minus no-rai difference:
#                            outputs/plots/difference/<metric>.png
#   5. plot_criteria.py      radar plot of the % of runs answered Yes per
#                            criterion, one line per model: outputs/plots/criteria_radar_<rai>.png
#
# Usage (from anywhere):
#   bash run_analysis.sh                            # analyses outputs/, plots into outputs/plots/
#   bash run_analysis.sh path/to/outputs            # analyses another outputs folder (plots into path/to/outputs/plots/)
#   bash run_analysis.sh path/to/outputs path/to/plots  # ... and plots elsewhere
#
# Options (can go before or after the folders):
#   --plot-only   only redo the plots (steps 4-5), from the collated CSVs of an
#                 earlier full run; skips calculating and collating (steps 1-3)
#   --no-plots    only calculate and collate (steps 1-3); skips the plots
#   -h, --help    show this help
# e.g.  bash run_analysis.sh --plot-only
#
# If a step fails (e.g. calculate_metrics.py stops on an s_test mismatch),
# the script stops there and later steps don't run.

# -e: stop at the first command that fails; -u: error on unset variables;
# -o pipefail: a pipeline fails if any command in it fails.
set -euo pipefail

# Folder this script is in (stage_2/), so it works from any directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Which parts to run (both by default); changed by the options below.
RUN_ANALYSIS=true   # steps 1-3
RUN_PLOTS=true      # steps 4-5

# Read the options; anything that isn't an option is a folder argument,
# kept in order in POSITIONAL (outputs folder, then plots folder).
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --plot-only) RUN_ANALYSIS=false ;;
        --no-plots)  RUN_PLOTS=false ;;
        -h|--help)
            # Print the comment block at the top of this file (without the "#").
            sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        -*)
            echo "unknown option: $arg (see --help)" >&2
            exit 1 ;;
        *) POSITIONAL+=("$arg") ;;
    esac
done

# Both options together would run nothing.
if [ "$RUN_ANALYSIS" = false ] && [ "$RUN_PLOTS" = false ]; then
    echo "--plot-only and --no-plots together leave nothing to run" >&2
    exit 1
fi

# Outputs folder to analyse: first folder argument, or outputs/ by default.
OUTPUTS_DIR="${POSITIONAL[0]:-outputs}"
# Folder to write the plots into: second folder argument, or a plots/ folder
# inside the outputs folder by default (the analysis scripts skip a folder named plots).
PLOTS_DIR="${POSITIONAL[1]:-$OUTPUTS_DIR/plots}"

if [ "$RUN_ANALYSIS" = true ]; then
    echo "=== 1/5: calculating metrics for each run in $OUTPUTS_DIR"
    uv run python analysis/calculate_metrics.py --outputs-dir "$OUTPUTS_DIR"

    echo
    echo "=== 2/5: collating metrics"
    uv run python analysis/collate_metrics.py --outputs-dir "$OUTPUTS_DIR"

    echo
    echo "=== 3/5: collating criteria answers"
    uv run python analysis/collate_criteria.py --outputs-dir "$OUTPUTS_DIR"
    echo
else
    echo "=== skipping steps 1-3 (--plot-only): plotting from the existing collated CSVs"
    # The plots are made from the collated CSVs, so they must exist already.
    for f in "$OUTPUTS_DIR/collated_metrics.csv" "$OUTPUTS_DIR/collated_criteria.csv"; do
        if [ ! -f "$f" ]; then
            echo "$f not found: run without --plot-only first" >&2
            exit 1
        fi
    done
    echo
fi

if [ "$RUN_PLOTS" = true ]; then
    echo "=== 4/5: plotting metrics"
    # Reads the combined metrics written by step 2.
    uv run python analysis/plot_metrics.py --metrics-csv "$OUTPUTS_DIR/collated_metrics.csv" --plots-dir "$PLOTS_DIR"

    echo
    echo "=== 5/5: plotting criteria (radar)"
    # Reads the combined criteria answers written by step 3.
    uv run python analysis/plot_criteria.py --criteria-csv "$OUTPUTS_DIR/collated_criteria.csv" --plots-dir "$PLOTS_DIR"
    echo
else
    echo "=== skipping steps 4-5 (--no-plots)"
    echo
fi

# Say where the results are (only the parts that were run).
echo "=== done:"
if [ "$RUN_ANALYSIS" = true ]; then
    echo "  tables: $OUTPUTS_DIR/collated_metrics.csv, collated_metrics_log.csv, collated_criteria.csv"
fi
if [ "$RUN_PLOTS" = true ]; then
    echo "  plots:  $PLOTS_DIR/<task>/<rai>/<metric>.png, $PLOTS_DIR/criteria_radar_<rai>.png"
fi
