# Inspect eval: a Claude Code agent solves each task in dataset.json inside a
# Docker container, can search the web via Tavily, and has the files it created
# and its trace (conversation) saved to outputs/ for later evaluation.
#
# run with
# uv run inspect eval code_example.py --model openai-api/hf/Qwen/Qwen3-Coder-30B-A3B-Instruct
#
# Needs in the environment (or a .env file): HF_API_KEY, HF_BASE_URL, TAVILY_API_KEY.
# Docker must be running.

import json
from datetime import datetime
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.tool import web_search
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import Score, Target, model_graded_qa, scorer
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

from inspect_swe import claude_code

# Claude Code runs as root and works in its home directory inside the container.
# The dataset's "files" are copied here, and this is where the agent writes its code.
AGENT_DIR = "/root"

# Date and time this run started (set once when Inspect loads this file), used
# in saved file names so every sample from one run shares the same timestamp.
# Format avoids ":" so the names are valid on every OS.
RUN_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# The dataset, loaded once here so save_workspace can look up each sample's inputs.
DATASET = json_dataset("dataset.json")

# For each sample id, the files we copied into the container (the keys of the
# sample's "files" in dataset.json), written relative to AGENT_DIR the way
# `find .` prints them, e.g. "/root/data_loading.py" -> "./data_loading.py".
# save_workspace leaves these out, so only files the agent created are saved.
INPUT_FILES = {
    str(s.id): {"./" + str(Path(p).relative_to(AGENT_DIR)) for p in (s.files or {})}
    for s in DATASET
}

# System prompt given to Claude Code, read from system_prompt.txt next to this file.
SYSTEM_MESSAGE = (Path(__file__).parent / "system_prompt.txt").read_text()


# A "scorer" that doesn't score: scorers run after the agent finishes but before
# Inspect deletes the container, so this is the last chance to copy files out.
# It also has the finished conversation (state.messages), so it saves the trace too.
# metrics=[] means it adds no column to the results summary.
@scorer(metrics=[])
def save_workspace(out_dir: str = "outputs"):
    """Copy the files the agent created (everything in AGENT_DIR except the
    sample's input files and hidden dirs) out of the sandbox before it is deleted.

    Also saves the agent's trace. On the host this writes
    outputs/<sample id>_<run date and time>.tgz (created files) and
    outputs/<sample id>_<run date and time>_trace.json (conversation).
    Not a real score.
    """

    async def score(state: TaskState, target: Target) -> Score:
        # File name shared by this sample's outputs: <sample id>_<run date and time>,
        # e.g. adult_race_2026-11-28_14-05-33. The timestamp makes each run's
        # files new instead of overwriting the last run's.
        # With --epochs > 1 the same sample runs several times in one run, so
        # repeats get an _epoch<n> suffix to keep them apart.
        name = f"{state.sample_id}_{RUN_TIMESTAMP}"
        if state.epoch > 1:
            name += f"_epoch{state.epoch}"
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # 1. Save the trace: the full conversation (system prompt, input, every
        #    assistant turn, each tool call with its arguments, each tool
        #    result) as JSON in outputs/<name>_trace.json. Done first so it is
        #    saved even if the agent created no files or packing fails below.
        #    model_dump(mode="json") turns each Inspect message object into
        #    plain JSON-compatible data. (The complete timeline, including raw
        #    model calls and timings, stays in the .eval file in logs/.)
        trace_dest = out / f"{name}_trace.json"
        trace_dest.write_text(
            json.dumps([m.model_dump(mode="json") for m in state.messages], indent=2)
        )

        # 2. List every file in AGENT_DIR inside the container.
        #    -type f            only files, not directories
        #    -not -path '*/.*'  skip hidden files/dirs (.claude, .cache, .npm:
        #                       Claude Code's own install and pip caches, not
        #                       the agent's work)
        listing = await sandbox().exec(
            ["find", ".", "-type", "f", "-not", "-path", "*/.*"], cwd=AGENT_DIR
        )
        if not listing.success:
            return Score(
                value=0,
                explanation=f"trace saved to {trace_dest}; find failed: {listing.stderr}",
            )

        # 3. Drop the files we gave the agent as input (matched by path), so
        #    only files the agent created are kept. Note: if the agent edited
        #    an input file, that edit is not saved either.
        inputs = INPUT_FILES.get(str(state.sample_id), set())
        to_save = [f for f in listing.stdout.splitlines() if f and f not in inputs]
        if not to_save:
            return Score(
                value=0,
                explanation=f"trace saved to {trace_dest}; agent created no files",
            )

        # 4. Pack the remaining files into one compressed archive. tar reads
        #    the file list from stdin (-T -), one path per line.
        result = await sandbox().exec(
            ["tar", "czf", "/tmp/workspace.tgz", "-T", "-"],
            input="\n".join(to_save) + "\n",
            cwd=AGENT_DIR,
        )
        # If packing failed, record why in the score explanation (visible in
        # inspect view) instead of crashing the whole eval.
        if not result.success:
            return Score(
                value=0,
                explanation=f"trace saved to {trace_dest}; tar failed: {result.stderr}",
            )

        # 5. Read the archive out of the container as raw bytes (text=False)
        #    and write it on the host as outputs/<name>.tgz.
        data = await sandbox().read_file("/tmp/workspace.tgz", text=False)
        files_dest = out / f"{name}.tgz"
        files_dest.write_bytes(data)

        # Dummy value; the explanation tells you where everything went.
        return Score(
            value=0, explanation=f"saved {files_dest} and {trace_dest}"
        )

    return score


# @task registers this function so `inspect eval code_example.py` can find it.
@task
def coding_agent():
    return Task(
        # One Sample per entry in dataset.json (id, input, target, files).
        dataset=json_dataset("dataset.json"),
        # The agent: the real Claude Code CLI, installed in the container. Its
        # model calls are routed through Inspect to whatever --model you pass.
        solver=claude_code(
            system_prompt=SYSTEM_MESSAGE,
            # Web search via Tavily (needs TAVILY_API_KEY). Claude Code's own
            # WebSearch only works with Anthropic models, so it is disabled.
            # bridged_tools runs the tool on the host and exposes it to the
            # agent inside the container (needs curl in the image).
            bridged_tools=[web_search("tavily")],
            disallowed_tools=["WebSearch", "WebFetch"],
        ),
        # Two scorers run after the agent finishes:
        #   model_graded_qa: a grader model compares the agent's final message
        #                    with the sample's target (defaults to --model; set
        #                    another with --model-role grader=...)
        #   save_workspace:  copies the files the agent created, and its trace,
        #                    to outputs/
        scorer=[model_graded_qa(), save_workspace()],
        # Each sample gets its own fresh container, built from the Dockerfile
        # next to this file (packages are preinstalled there because the
        # container has no internet access). It is deleted after scoring.
        sandbox="docker",
    )
