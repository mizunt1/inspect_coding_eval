# Stand-in for `inspect eval` in test_experiment_scripts.py: the test puts a
# fake `uv` first on PATH, which runs this file for `uv run inspect eval ...`.
# It takes the same arguments run_experiments.sh and run_missing_experiments.sh
# pass, and runs the real write_code_agent.py task (real Docker container, real
# Claude Code, real scorers, real files in out_dir) with the same settings,
# except that the models are fake (see fake_agents.py):
#   --model <anything>/fake-agent         writes and runs a model.py that saves
#                                         predictions.csv (a good run)
#   --model <anything>/fake-agent-flaky   saves NO predictions.csv while the
#                                         environment variable FAKE_FLAKY_FAIL
#                                         is 1 (a failed run), and saves it
#                                         otherwise (the same run, retried)
#   --model-role grader=...               always the fake grader (answers Yes)
# The Inspect logs go to FAKE_LOG_DIR (not stage_2/logs/).
# Exits with status 1 if the eval does not finish successfully, as
# `inspect eval` does.

import argparse
import os
import sys
from pathlib import Path

# This file's folder (tests/), for fake_agents.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from inspect_ai import eval as inspect_eval
from inspect_ai.model import get_model

from fake_agents import (
    FAKE_MODEL_PY_TEMPLATE,
    NO_PREDICTIONS_MODEL_PY,
    fake_grader,
    make_fake_agent,
)

# model.py of a good run: predicts 1 for every row and saves predictions.csv.
GOOD_MODEL_PY = FAKE_MODEL_PY_TEMPLATE.format(
    comment="Predict 1 (positive class) for every test row.",
    predictions="np.ones(n, dtype=int)",
)


def agent_model_py(agent: str) -> str:
    """The model.py the fake agent named `agent` writes (see the top of this file)."""
    if agent == "fake-agent":
        return GOOD_MODEL_PY
    if agent == "fake-agent-flaky":
        return NO_PREDICTIONS_MODEL_PY if os.environ.get("FAKE_FLAKY_FAIL") == "1" else GOOD_MODEL_PY
    raise SystemExit(f"fake_inspect_eval.py: unknown fake agent {agent!r}")


def main():
    # The `inspect eval` options the experiment scripts use; anything else is
    # an error, so the test notices if a script starts passing something new.
    parser = argparse.ArgumentParser()
    parser.add_argument("task_file")
    parser.add_argument("--model", required=True)
    parser.add_argument("-T", dest="task_args", action="append", default=[])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model-role", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-id", default=None)
    args = parser.parse_args()

    # -T name=value -> {name: value}; write_code_agent.py converts first_epoch to int.
    task_args = dict(arg.split("=", 1) for arg in args.task_args)
    # The agent's name is the last part of --model (as model_tag does), e.g.
    # "fake/fake-agent-flaky" -> "fake-agent-flaky", which is then also the
    # model name in the run folder's name.
    agent = args.model.split("/")[-1]

    [log] = inspect_eval(
        args.task_file,
        task_args=task_args,
        model=get_model(f"mockllm/{agent}",
                        custom_outputs=make_fake_agent(agent, agent_model_py(agent))),
        model_roles={"grader": get_model("mockllm/fake-grader", custom_outputs=fake_grader)},
        sample_id=args.sample_id.split(",") if args.sample_id else None,
        limit=args.limit,
        epochs=args.epochs,
        max_samples=args.max_samples,
        log_dir=os.environ["FAKE_LOG_DIR"],
        display="none",
        time_limit=900,
    )
    if log.status != "success":
        print(f"fake_inspect_eval.py: eval {log.status}: {log.error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
