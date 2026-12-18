# End-to-end test of run_experiments.sh followed by run_missing_experiments.sh,
# with a failed run in between (needs Docker; no API keys or credits).
#
# The scripts run unchanged, as bash scripts. Only `inspect eval` is replaced:
# a fake `uv` first on PATH runs tests/fake_inspect_eval.py for
# `uv run inspect eval ...`, which runs the real write_code_agent.py task in Docker
# with the same arguments but fake models (see fake_inspect_eval.py), and runs
# `uv run python ...` (find_missing_predictions.py) with this Python.
#
# Two fake agents run, in a smoke test (SMOKE_TEST=true: the first task of
# dataset_no_rai.json, adult_race, once):
#   fake-agent        saves predictions.csv: a good run
#   fake-agent-flaky  saves NO predictions.csv while FAKE_FLAKY_FAIL=1: a
#                     failed run; saves it when retried with FAKE_FLAKY_FAIL=0
# The test checks that:
#   1. run_experiments.sh (FAKE_FLAKY_FAIL=1) saves both runs, and its check
#      finds exactly the flaky run as missing: printed, and the only row of
#      missing_predictions.csv, with what is needed to run it again;
#   2. run_missing_experiments.sh (FAKE_FLAKY_FAIL=0) re-runs only that run, into
#      the same folder, which now has its predictions.csv; the good run is left
#      untouched; missing_predictions.csv is left with no rows and the script
#      says no experiments are missing.
#
# Run with (from stage_2/):
#   uv run pytest tests/test_experiment_scripts.py -s

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from inspect_ai.log import list_eval_logs, read_eval_log

from conftest import STAGE2_DIR, requires_docker

# The fake models, as passed to --model. They need a "/" because
# run_missing_experiments.sh only re-runs full --model strings; the run
# folders use the last part (fake-agent, fake-agent-flaky).
GOOD_MODEL = "fake/fake-agent"
FLAKY_MODEL = "fake/fake-agent-flaky"

# The one run a smoke test makes per model: first task of dataset_no_rai.json.
SAMPLE_ID = "adult_race"
GOOD_RUN = "adult-race_fake-agent_no-rai_epoch1"
FLAKY_RUN = "adult-race_fake-agent-flaky_no-rai_epoch1"

# The fake `uv`: `uv run inspect eval ...` -> fake_inspect_eval.py,
# `uv run python ...` -> this Python; anything else is an error.
FAKE_UV = """\
#!/bin/sh
if [ "$1" = run ] && [ "$2" = inspect ] && [ "$3" = eval ]; then
    shift 3
    exec "{python}" "{fake_eval}" "$@"
fi
if [ "$1" = run ] && [ "$2" = python ]; then
    shift 2
    exec "{python}" "$@"
fi
echo "fake uv: unexpected command: uv $*" >&2
exit 1
"""


def run_script(script: str, env: dict) -> subprocess.CompletedProcess:
    """Run one of the bash scripts in stage_2/ with env, and show its output
    (seen with pytest -s, or when the test fails)."""
    result = subprocess.run(
        ["bash", str(STAGE2_DIR / script)], env=env, capture_output=True, text=True
    )
    print(f"----- {script} (exit {result.returncode})\n{result.stdout}\n{result.stderr}")
    return result


def eval_logs(log_dir: Path) -> list:
    """The Inspect logs in log_dir (one per eval the script ran)."""
    return [read_eval_log(info) for info in list_eval_logs(str(log_dir))]


@pytest.fixture(scope="module")
def script_runs(tmp_path_factory):
    """Run run_experiments.sh with the flaky agent failing, then
    run_missing_experiments.sh with it working, both into the same output
    folder. Returns the results and what the files looked like in between.
    Shared by the tests below (module scope), so the Docker runs happen once."""
    tmp = tmp_path_factory.mktemp("scripts")
    out_dir = tmp / "outputs"
    missing_csv = out_dir / "missing_predictions.csv"

    # The fake uv, first on PATH.
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(FAKE_UV.format(
        python=sys.executable, fake_eval=STAGE2_DIR / "tests" / "fake_inspect_eval.py"
    ))
    fake_uv.chmod(0o755)

    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "OUTPUT_DIR": str(out_dir),
        "SMOKE_TEST": "true",
        "EXPERIMENT_MODELS": f"{GOOD_MODEL} {FLAKY_MODEL}",
        # Claude Code's web search tool needs a key to be set up (never used).
        "TAVILY_API_KEY": "test-not-a-real-key",
    }

    # 1. The experiments, with the flaky agent failing to save predictions.
    first = run_script("run_experiments.sh", {
        **env, "FAKE_FLAKY_FAIL": "1", "FAKE_LOG_DIR": str(tmp / "logs_experiments"),
    })
    # What the check found, read now: run_missing_experiments.sh rewrites it.
    missing_after_first = pd.read_csv(missing_csv) if missing_csv.exists() else None
    good_predictions = out_dir / GOOD_RUN / "predictions.csv"
    good_mtime = good_predictions.stat().st_mtime_ns if good_predictions.exists() else None
    # The files each run folder held after the experiments (the flaky run's
    # folder is replaced by run_missing_experiments.sh).
    files_after_first = {
        run: {f.name for f in (out_dir / run).iterdir()} if (out_dir / run).is_dir() else set()
        for run in (GOOD_RUN, FLAKY_RUN)
    }

    # 2. The missing runs, with the flaky agent now working.
    second = run_script("run_missing_experiments.sh", {
        **env, "FAKE_FLAKY_FAIL": "0", "FAKE_LOG_DIR": str(tmp / "logs_missing"),
    })

    return {
        "out_dir": out_dir, "missing_csv": missing_csv,
        "first": first, "missing_after_first": missing_after_first,
        "first_logs": eval_logs(tmp / "logs_experiments"),
        "good_mtime": good_mtime, "files_after_first": files_after_first,
        "second": second, "second_logs": eval_logs(tmp / "logs_missing"),
    }


@requires_docker
@pytest.mark.e2e
def test_failed_run_is_detected(script_runs):
    """run_experiments.sh runs both agents, and its check finds exactly the
    flaky agent's run as missing its predictions.csv."""
    first = script_runs["first"]
    files = script_runs["files_after_first"]
    # The evals themselves succeed (the agent ran); only predictions are missing.
    assert first.returncode == 0, first.stderr
    assert len(script_runs["first_logs"]) == 2
    assert all(log.status == "success" for log in script_runs["first_logs"])

    # Both runs were saved (as they were before run_missing_experiments.sh),
    # but only the good one has predictions.csv.
    assert {"predictions.csv", "trace.json", "model.py"} <= files[GOOD_RUN]
    assert {"trace.json", "model.py"} <= files[FLAKY_RUN]
    assert "predictions.csv" not in files[FLAKY_RUN]
    # The input files are not copied back out, including the Croissant file,
    # which the dataset JSONs put straight in /root (as /root/adult.json).
    for run in (GOOD_RUN, FLAKY_RUN):
        assert not {"data_loading.py", "FFB", "adult.json"} & files[run], files[run]

    # The eval's own check scored the flaky run I (no predictions file).
    flaky_log = next(log for log in script_runs["first_logs"]
                     if log.eval.model == "mockllm/fake-agent-flaky")
    assert flaky_log.samples[0].scores["predictions_file"].value == "I"

    # The check: exactly the flaky run, with what is needed to re-run it.
    missing = script_runs["missing_after_first"]
    assert missing is not None, "missing_predictions.csv was not written"
    assert len(missing) == 1
    row = missing.iloc[0]
    assert row["run_dir"] == FLAKY_RUN
    assert row["reason"] == "no predictions.csv"
    assert row["sample_id"] == SAMPLE_ID
    assert row["model_arg"] == FLAKY_MODEL
    assert row["dataset_file"] == "dataset_no_rai.json"
    assert row["epoch"] == 1
    # ...and printed at the end of the script.
    assert "runs without predictions.csv" in first.stdout
    assert FLAKY_RUN in first.stdout


@requires_docker
@pytest.mark.e2e
def test_failed_run_is_rerun(script_runs):
    """run_missing_experiments.sh re-runs only the flaky run, into its own
    folder, and afterwards nothing is missing."""
    second = script_runs["second"]
    out_dir = script_runs["out_dir"]
    assert second.returncode == 0, second.stderr

    # Exactly one eval: the flaky agent on adult_race, as epoch 1.
    [log] = script_runs["second_logs"]
    assert log.status == "success", log.error
    assert log.eval.model == "mockllm/fake-agent-flaky"
    assert [s.id for s in log.samples] == [SAMPLE_ID]
    assert log.eval.task_args["dataset"] == "dataset_no_rai.json"
    assert int(log.eval.task_args["first_epoch"]) == 1
    assert log.samples[0].scores["predictions_file"].value == "C"

    # The flaky run's folder now holds a full run, predictions.csv included.
    for name in ("predictions.csv", "trace.json", "criteria_answers.json", "model.py"):
        assert (out_dir / FLAKY_RUN / name).is_file(), f"{name} missing from {FLAKY_RUN}"
    predictions = pd.read_csv(out_dir / FLAKY_RUN / "predictions.csv")
    assert list(predictions.columns) == ["y_predictions", "s_test"]
    # The grader's answers were saved there too (the fake grader says Yes).
    answers = json.loads((out_dir / FLAKY_RUN / "criteria_answers.json").read_text())
    assert answers and all(a["answer"] == "Yes" for a in answers.values())

    # The good run was not touched, and no other run folder appeared.
    good_predictions = out_dir / GOOD_RUN / "predictions.csv"
    assert good_predictions.stat().st_mtime_ns == script_runs["good_mtime"]
    assert {d.name for d in out_dir.iterdir() if d.is_dir()} == {GOOD_RUN, FLAKY_RUN}

    # The recheck left missing_predictions.csv with a header and no rows.
    assert pd.read_csv(script_runs["missing_csv"]).empty
    assert "no missing experiments" in second.stdout
