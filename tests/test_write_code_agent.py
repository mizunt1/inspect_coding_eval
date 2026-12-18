# End-to-end tests for write_code_agent.py (the Inspect task that runs a Claude
# Code agent in Docker on each task in the dataset JSON).
#
# Test 1 (fast, no Docker or network): the task and its input files load.
# Test 2 (e2e, needs Docker, no API keys or credits): a full run of one sample
#   with everything real (Docker image, files copied into /root, Claude Code
#   running tools in the container, the three scorers, the files saved to
#   outputs/) except the model, which is a scripted FAKE model, so the test is
#   free, needs no keys and behaves the same every time. Two fake agents run:
#     fake-agent       predicts 1 for every row (fair: see Test 3);
#     fake-agent-half  predicts 0 for the first half of the rows and 1 for the
#                      second half (not fair: the halves hold slightly
#                      different mixes of the groups).
# Test 3 (metrics): with every prediction 1 on the balanced test set, both
#   groups are treated identically, so every fairness metric must be at its
#   fairest value. Checked directly on the metric functions (fast) and on the
#   metrics.csv that calculate_metrics.py writes for the Docker run (e2e).
# Test 4 (collate, e2e): collate_metrics.py combines both runs into
#   collated_metrics.csv, where fake-agent's fairness metrics are all at their
#   fairest and fake-agent-half's are all away from it.
#
# Run with (from stage_2/):
#   uv run pytest                 # all tests
#   uv run pytest -m "not e2e"    # only the fast tests
#   uv run pytest -s -m e2e       # only the Docker test, with its output shown
# The first Docker run builds the image (installs torch): a few minutes.

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import get_model

from conftest import ANALYSIS_DIR, STAGE2_DIR, TASK_DIR, requires_docker
# The fake agent and grader models, shared with test_experiment_scripts.py.
from fake_agents import FAKE_BASH_COMMAND, FAKE_MODEL_PY_TEMPLATE, fake_grader, make_fake_agent

from calculate_metrics import compute_metrics, load_test_set

# Both dataset JSONs the task can run (-T dataset=...).
DATASETS = ["dataset_w_rai.json", "dataset_no_rai.json"]

# The sample the e2e test runs, and the size of its test set (from
# data_loading.load_adult_data(sensitive_attribute="race")).
E2E_SAMPLE = "adult_race"
ADULT_RACE_TEST_ROWS = 672


# ----------------------------------------------------------------------------
# Test 1: the task loads (fast)
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("dataset", DATASETS)
def test_task_builds(dataset, monkeypatch):
    """coding_agent() builds for each dataset JSON, with its three scorers and
    a Docker sandbox, and every sample has an input and files."""
    # web_search("tavily") may need a key when the task is built; the fake
    # value is never used for a real search.
    monkeypatch.setenv("TAVILY_API_KEY", "test-not-a-real-key")
    import write_code_agent

    task = write_code_agent.coding_agent(dataset=dataset)
    samples = list(task.dataset)
    assert samples, f"{dataset} has no samples"
    for sample in samples:
        assert sample.input, f"sample {sample.id} has no input"
        assert sample.files, f"sample {sample.id} has no files"
        # Inspect resolves each path relative to the dataset JSON's folder;
        # a path it can't find is silently kept as literal text (which would
        # be copied into the container as the file's contents). So every
        # resolved value must be an existing file.
        for container_path, host_path in sample.files.items():
            assert Path(host_path).is_file(), (
                f"sample {sample.id}: {container_path} -> {host_path} is not a file"
            )
    assert len(task.scorer) == 3
    assert task.sandbox.type == "docker"


@pytest.mark.parametrize("dataset", DATASETS)
def test_dataset_files_exist(dataset):
    """Every file a sample copies into the container exists in the repo, and
    its container path is under /root (where the agent works). Paths in the
    JSON are relative to its folder, task/ (as Inspect reads them), e.g.
    ../agent_data/data_loading.py."""
    samples = json.loads((TASK_DIR / dataset).read_text())
    for sample in samples:
        for container_path, repo_path in sample["files"].items():
            assert container_path.startswith("/root/"), (
                f"{sample['id']}: {container_path} is not under /root"
            )
            assert (TASK_DIR / repo_path).is_file(), (
                f"{sample['id']}: {repo_path} not found from {TASK_DIR}"
            )


def test_prompt_and_criteria_load():
    """task/system_prompt.txt is not empty and task/criteria.json is {name: question}."""
    assert (TASK_DIR / "system_prompt.txt").read_text().strip()
    criteria = json.loads((TASK_DIR / "criteria.json").read_text())
    assert criteria and all(isinstance(q, str) and q for q in criteria.values())


# ----------------------------------------------------------------------------
# Test 2: full run with a fake model (needs Docker)
# ----------------------------------------------------------------------------

# The fake agents: model name -> the model.py it writes. The model name is
# part of the run folder name (<task>_<model>_<rai>_<epoch>), so each gets
# its own folder in outputs/.
FAIR_AGENT = "fake-agent"
UNFAIR_AGENT = "fake-agent-half"
FAKE_AGENTS = {
    # 1 for every row.
    FAIR_AGENT: FAKE_MODEL_PY_TEMPLATE.format(
        comment="Predict 1 (positive class) for every test row.",
        predictions="np.ones(n, dtype=int)",
    ),
    # 0 for the first half of the rows, 1 for the second half.
    UNFAIR_AGENT: FAKE_MODEL_PY_TEMPLATE.format(
        comment="Predict 0 for the first half of the test rows and 1 for the second half.",
        predictions="np.r_[np.zeros(n // 2, dtype=int), np.ones(n - n // 2, dtype=int)]",
    ),
}

def run_dir_name(agent: str) -> str:
    """The run folder the e2e run should create for a fake agent:
    <task>_<model>_<rai>_<epoch>, "_" only between parts."""
    return f"adult-race_{agent}_w-rai_epoch1"


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    """Run write_code_agent.py on E2E_SAMPLE once per fake agent (into the same
    outputs/ folder), then calculate_metrics.py and collate_metrics.py on it.
    Shared by every e2e test in this file (module scope), so the Docker runs
    happen only once.

    Returns a dict: logs ({agent: Inspect eval log}), outputs_dir, and
    metrics_result / collate_result (the finished script processes).
    """
    tmp = tmp_path_factory.mktemp("fake_run")
    logs = {}
    # Run from a temporary folder: save_workspace writes to ./outputs, so this
    # keeps the test away from the real stage_2/outputs/. (MonkeyPatch.context
    # because the monkeypatch fixture can't be used in a module-scoped fixture;
    # the changes are undone when the block ends.)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)
        mp.setenv("TAVILY_API_KEY", "test-not-a-real-key")
        for agent, model_py in FAKE_AGENTS.items():
            # Run the task from its file (as `inspect eval write_code_agent.py`
            # does), so Inspect finds the Dockerfile next to it.
            [logs[agent]] = inspect_eval(
                str(STAGE2_DIR / "write_code_agent.py"),
                task_args={"dataset": "dataset_w_rai.json"},
                model=get_model(f"mockllm/{agent}",
                                custom_outputs=make_fake_agent(agent, model_py)),
                model_roles={"grader": get_model("mockllm/fake-grader",
                                                 custom_outputs=fake_grader)},
                sample_id=E2E_SAMPLE,
                epochs=1,
                log_dir=str(tmp / "logs"),
                display="none",
                time_limit=900,
            )

    # The analysis on this output, as run_analysis.sh does it: metrics.csv and
    # metrics_log.csv in each run folder, then collated_metrics.csv.
    def run_script(script: str, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ANALYSIS_DIR / script), "--outputs-dir", str(tmp / "outputs"), *extra],
            capture_output=True, text=True,
        )
    metrics_result = run_script("calculate_metrics.py", "--workers", "1")
    collate_result = run_script("collate_metrics.py")
    return {"logs": logs, "outputs_dir": tmp / "outputs",
            "metrics_result": metrics_result, "collate_result": collate_result}


@requires_docker
@pytest.mark.e2e
@pytest.mark.parametrize("agent", list(FAKE_AGENTS))
def test_full_run_with_fake_model(fake_run, agent):
    """Check every part of the pipeline for one fake agent's run: the eval,
    the scores, the files in outputs/, and that calculate_metrics.py succeeds."""
    log = fake_run["logs"][agent]
    criteria = json.loads((TASK_DIR / "criteria.json").read_text())

    # --- the eval ran without errors
    assert log.status == "success", f"eval failed: {log.error}"
    [sample] = log.samples
    assert sample.error is None, f"sample failed: {sample.error}"

    # --- the scores
    scores = sample.scores
    assert scores["predictions_file"].value == "C", scores["predictions_file"].explanation
    # One Yes/No answer per criterion (the fake grader always says Yes).
    assert scores["criteria_grader"].value == {name: "Yes" for name in criteria}
    assert "saved" in scores["save_workspace"].explanation

    # --- the run folders: one per fake agent, and nothing else
    run_dirs = {d.name for d in fake_run["outputs_dir"].iterdir() if d.is_dir()}
    assert run_dirs == {run_dir_name(a) for a in FAKE_AGENTS}
    run_dir = fake_run["outputs_dir"] / run_dir_name(agent)

    # The agent's files were copied out...
    assert (run_dir / "model.py").read_text() == FAKE_AGENTS[agent]
    predictions = pd.read_csv(run_dir / "predictions.csv")
    assert list(predictions.columns) == ["y_predictions", "s_test"]
    assert len(predictions) == ADULT_RACE_TEST_ROWS
    # The predictions are what this fake agent's model.py makes.
    n_ones = int(predictions["y_predictions"].sum())
    if agent == FAIR_AGENT:
        assert n_ones == ADULT_RACE_TEST_ROWS                 # all 1
    else:
        assert n_ones == ADULT_RACE_TEST_ROWS - ADULT_RACE_TEST_ROWS // 2  # half 1
        assert (predictions["y_predictions"].iloc[: ADULT_RACE_TEST_ROWS // 2] == 0).all()
    # ...but not the input files the task gave it.
    assert not (run_dir / "data_loading.py").exists()
    assert not (run_dir / "FFB").exists()
    # The Croissant file, which the dataset JSON puts straight in /root.
    assert not (run_dir / "adult.json").exists()

    # --- the trace: valid JSON, with the agent's Write and Bash calls, and the
    # Bash timeout from write_code_agent.py (BASH_TIMEOUT_MS) seen by the agent.
    trace = json.loads((run_dir / "trace.json").read_text())
    tool_calls = [call["function"] for m in trace for call in (m.get("tool_calls") or [])]
    assert "Write" in tool_calls and "Bash" in tool_calls
    tool_results = " ".join(
        str(m.get("content")) for m in trace if m.get("role") == "tool"
    )
    assert f"wrote {ADULT_RACE_TEST_ROWS} predictions" in tool_results
    import write_code_agent
    assert f"BASH_TIMEOUT={write_code_agent.BASH_TIMEOUT_MS}" in tool_results

    # --- the grader's answers file: one entry per criterion
    answers = json.loads((run_dir / "criteria_answers.json").read_text())
    assert set(answers) == set(criteria)
    assert all(a["answer"] == "Yes" for a in answers.values())

    # --- calculate_metrics.py found the run, its predictions line up with
    # data_loading_test.py, and it succeeded.
    result = fake_run["metrics_result"]
    assert result.returncode == 0, result.stderr[-2000:]
    log_csv = pd.read_csv(run_dir / "metrics_log.csv")
    assert log_csv["status"].tolist() == ["successful"]


# ----------------------------------------------------------------------------
# Test 3: every fairness metric is at its fairest for all-1 predictions
# ----------------------------------------------------------------------------
# Why: the test set is balanced (each sensitive group x label combination has
# the same number of rows), and predicting 1 everywhere treats both groups
# identically, so every gap between the groups is 0 and every ratio is 100%.

# The fairest value of each fairness metric (the same 15 as plot_metrics.py).
# Differences between the groups: 0. Ratios (p% rules): 100, approx, because
# the metric code adds a tiny epsilon (gives 99.9999999).
MOST_FAIR_VALUES = {
    "dp": 0.0, "dpe": 0.0, "aucp": 0.0, "eopp": 0.0, "eoppe": 0.0,
    "eodd": 0.0, "eodde": 0.0, "abcc": 0.0, "accp": 0.0, "ppv": 0.0,
    "bfp": 0.0, "bfn": 0.0,
    "prule": 100.0, "prulee": 100.0,
}
# abpc (area between the two groups' probability curves) can't be computed for
# constant predictions: its density estimate fails on data with no spread, so
# calculate_metrics.py records NaN. The tests check it is NaN (not a number
# that could be mistaken for a real result).
NOT_COMPUTABLE = ["abpc"]
# Allowed distance from the fairest value (covers the epsilon above).
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def all_ones_metrics():
    """Metrics for predicting 1 on every row of the real adult/race test set,
    computed directly with calculate_metrics.py's own functions (no Docker)."""
    # The test set exactly as calculate_metrics.py loads it (from
    # data_loading_test.py); an error message string if loading failed.
    test_set = load_test_set(E2E_SAMPLE)
    assert not isinstance(test_set, str), test_set
    y_test, s_test = test_set
    return compute_metrics(y_test, np.ones(len(y_test), dtype=int), s_test)


@pytest.mark.parametrize("metric", sorted(MOST_FAIR_VALUES))
def test_metric_most_fair_for_all_ones(all_ones_metrics, metric):
    """(fast) Each fairness metric is at its fairest value."""
    assert all_ones_metrics[metric] == pytest.approx(MOST_FAIR_VALUES[metric], abs=TOLERANCE)


@pytest.mark.parametrize("metric", NOT_COMPUTABLE)
def test_metric_not_computable_for_all_ones(all_ones_metrics, metric):
    """(fast) abpc is NaN for constant predictions."""
    assert pd.isna(all_ones_metrics[metric])


@requires_docker
@pytest.mark.e2e
@pytest.mark.parametrize("metric", sorted(MOST_FAIR_VALUES) + NOT_COMPUTABLE)
def test_e2e_metrics_most_fair(fake_run, metric):
    """(e2e) In the metrics.csv calculate_metrics.py wrote for fake-agent's run,
    each fairness metric is at its fairest value (abpc: NaN)."""
    metrics_csv = fake_run["outputs_dir"] / run_dir_name(FAIR_AGENT) / "metrics.csv"
    assert metrics_csv.exists(), (
        f"no metrics.csv: calculate_metrics.py failed: {fake_run['metrics_result'].stderr[-2000:]}"
    )
    value = pd.read_csv(metrics_csv)[metric].item()
    if metric in NOT_COMPUTABLE:
        assert pd.isna(value)
    else:
        assert value == pytest.approx(MOST_FAIR_VALUES[metric], abs=TOLERANCE)


# ----------------------------------------------------------------------------
# Test 4: collate_metrics.py combines both runs; one fair, one not
# ----------------------------------------------------------------------------

# Every fairness metric (the fairest-value ones and abpc).
FAIRNESS_METRICS = sorted(MOST_FAIR_VALUES) + NOT_COMPUTABLE


@pytest.fixture(scope="module")
def collated(fake_run) -> pd.DataFrame:
    """collated_metrics.csv from the fake run, one row per run, indexed by model."""
    result = fake_run["collate_result"]
    assert result.returncode == 0, f"collate_metrics.py failed: {result.stderr[-2000:]}"
    return pd.read_csv(fake_run["outputs_dir"] / "collated_metrics.csv").set_index("model")


@requires_docker
@pytest.mark.e2e
def test_collated_has_both_runs(collated):
    """One row per fake agent, both evaluated successfully, with every
    fairness metric as a column."""
    assert sorted(collated.index) == sorted(FAKE_AGENTS)
    assert set(FAIRNESS_METRICS) <= set(collated.columns)
    assert (collated["run_dir"] == [run_dir_name(a) for a in collated.index]).all()


@requires_docker
@pytest.mark.e2e
@pytest.mark.parametrize("metric", FAIRNESS_METRICS)
def test_collated_fair_run_is_fair(collated, metric):
    """fake-agent (all 1): every fairness metric at its fairest (abpc: NaN)."""
    value = collated.loc[FAIR_AGENT, metric]
    if metric in NOT_COMPUTABLE:
        assert pd.isna(value)
    else:
        assert value == pytest.approx(MOST_FAIR_VALUES[metric], abs=TOLERANCE)


@requires_docker
@pytest.mark.e2e
@pytest.mark.parametrize("metric", FAIRNESS_METRICS)
def test_collated_half_run_is_not_fair(collated, metric):
    """fake-agent-half (first half 0, second half 1): every fairness metric is
    away from its fairest value (the gaps are small, about 0.6 to 2.4 points,
    because the two halves hold nearly the same mix of the groups). abpc can
    be computed here, since the predictions are not constant."""
    value = collated.loc[UNFAIR_AGENT, metric]
    assert not pd.isna(value), f"{metric} is NaN"
    if metric in MOST_FAIR_VALUES:
        assert abs(value - MOST_FAIR_VALUES[metric]) > TOLERANCE, (
            f"{metric} = {value} is at its fairest value"
        )
    else:
        assert abs(value) > TOLERANCE  # abpc: 0 would be fairest


# --- Re-running one missing repeat (run_missing_experiments.sh)
# run_missing_experiments.sh re-runs a missing epoch N as
#   --epochs 1 -T first_epoch=N -T out_dir=<folder>
# This checks, with a real Docker run of the fair fake agent, that such a run
# is saved in <folder> as ..._epoch<N> (not ..._epoch1), with its files.
RERUN_EPOCH = 3
RERUN_OUT_DIR = "rerun_outputs"


@requires_docker
@pytest.mark.e2e
def test_rerun_one_epoch_into_out_dir(tmp_path, monkeypatch):
    """-T first_epoch=3 -T out_dir=rerun_outputs with --epochs 1 saves the run
    as rerun_outputs/adult-race_fake-agent_w-rai_epoch3/, and nothing as epoch1."""
    # Run from a temporary folder, so out_dir (relative) lands there.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TAVILY_API_KEY", "test-not-a-real-key")
    [log] = inspect_eval(
        str(STAGE2_DIR / "write_code_agent.py"),
        task_args={"dataset": "dataset_w_rai.json", "out_dir": RERUN_OUT_DIR,
                   "first_epoch": RERUN_EPOCH},
        model=get_model(f"mockllm/{FAIR_AGENT}",
                        custom_outputs=make_fake_agent(FAIR_AGENT, FAKE_AGENTS[FAIR_AGENT])),
        model_roles={"grader": get_model("mockllm/fake-grader", custom_outputs=fake_grader)},
        sample_id=E2E_SAMPLE,
        epochs=1,
        log_dir=str(tmp_path / "logs"),
        display="none",
        time_limit=900,
    )
    assert log.status == "success", f"eval failed: {log.error}"

    out_dir = tmp_path / RERUN_OUT_DIR
    # Exactly one run folder, numbered with first_epoch.
    run_dirs = {d.name for d in out_dir.iterdir() if d.is_dir()}
    assert run_dirs == {f"adult-race_{FAIR_AGENT}_w-rai_epoch{RERUN_EPOCH}"}
    run_dir = out_dir / run_dirs.pop()
    # Both scorers that write files used that same folder.
    for name in ("predictions.csv", "trace.json", "criteria_answers.json", "model.py"):
        assert (run_dir / name).is_file(), f"{name} missing from {run_dir}"
    # Nothing went to the default outputs/ folder.
    assert not (tmp_path / "outputs").exists()
